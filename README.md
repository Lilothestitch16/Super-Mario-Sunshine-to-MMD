# SMS J3D → MMD conversion (Delfino Plaza stage + objects)

## Contents
```
map/  map.pmx                     65,225 verts · 53,696 tris · 58 materials · 10 bones
      map_materials_disasm.txt    readable GX/TEV disassembly of every material
      tex/*.dds                   textures as DDS with full mip chains (see "Textures" below)
      fx/map_all.fx               ONE effect for the whole model (MME Subset routing)
      fx/NN_<material>.fx         per-material effects (for manual subset assignment)
      fx/map_billboard.fxsub      per-bone billboard settings (see "Bone billboard settings")
      fx/sub/SMS_Common.fxsub     shared GX/TEV emulation (lighting, texgen, TEV compare ops, output)
      fx/sub/NN_<material>.fxsub  decompiled TEV program + render state for that material
sky/  same layout (4 materials). Built with sky.bmt applied: its MAT3/TEX1 replace the
      .bmd's placeholder "dammy" 8x8 textures with the real cloud/contrail textures
      and the in-game material settings. sky.btk is baked into the shaders: the
      contrail and both cloud layers scroll with the game's own keyframes.
sea/  ocean/beach/waterfall ring around the plaza (4 materials, all translucent).
      sea.btk is baked in: waves, beach foam and waterfall scroll (1,200-frame loop).
seaindirect/  the refracting water surface (indirect texturing, see below); seaindirect.btk baked in
kibako/  wooden crate, built with kibako.bmt (real J_kibako texture instead of the 8x8 dummy)
basket, belldolpic, dptmontefence, dptweathercock, manhole, monumentshine, super_rock/  plaza props
palmleaf, palmnormal/  palm trees; each frond is its own bone (13 bones) so they can be posed
back_nozzle_item, batu_sign, billboardsun, bottle_large, bottle_short, chip_shine_model1,
coin, coin_blue, coin_red, shine, shine_empty, super_rock_down/  items and props
      (shine and shine_empty: the star-glow card is a J3D billboard and faces the camera;
      super_rock_down has 17 PMX materials, one per piece bone, so each piece can be billboarded)
      (coins have no textures: their colour comes entirely from TEV constants and lighting;
      super_rock_down keeps its 10-bone break-apart rig; back_nozzle_item's toon shading
      uses GX SRTG, the lit colour as UVs into the H_toon ramp. Its 8x8
      H_watergun_main_dummy texture is a placeholder the game swaps at runtime.)
scene/  scene.pmx: every object placement from scene.bin as a bone (see "Scene placements")
sun/  the SunModel as a camera-facing billboard (see "Sun")
effects/  JParticle effects (.jpa) as GPU particle PMX + .fx (see "Particle effects")
democannon/  the cutscene bunker cannon (2 materials, 5 bones incl. nullA/B/C locators).
      The lid (_FUTA, bone "Cannon_FUTA") is scaled to 0.00001 in the game's rest pose
      (it only appears via an animation). It is exported at full size on its own bone,
      which sits ~1,685 game units (~210 MMD units) below the bunker, as stored.
      Move that bone to place the lid.
bti/  wave.dds, flagmonte.dds, flagredsun.dds, flagwhite.dds from the standalone .bti files
bti_pmx/  the same .bti files as ready-to-load PMX models (see "BTI → PMX" below)
tools/ bmd2mmd.py, j3d.py, gxtex.py  - converter source; re-run on other SMS .bmd/.bdl files
```

## PMX vertex layout (every PMX: additional UV count = 4)
| PMX channel | HLSL semantic | Contents |
|---|---|---|
| UV        | TEXCOORD0 | GX UV layer TEX0 |
| AddUV1    | TEXCOORD1 | xy = **UV layer TEX1** · zw = Light Channel 0 baked (COLOR0.r, COLOR0.g) |
| **AddUV2**| TEXCOORD2 | **CLR0 vertex color, RGBA 0–1** (unchanged) |
| AddUV3    | TEXCOORD3 | **Light Channel 1** baked (COLOR1.rgb, ALPHA1) |
| AddUV4    | TEXCOORD4 | xy = **UV layer TEX2** · zw = Light Channel 0 baked (COLOR0.b, ALPHA0) |

PMX allows at most 4 additional UVs. Each UV layer now has its own slot, and Light Channel 0's four values use the free zw halves of the two UV-layer slots. Models without TEX1/TEX2 get their TEX0 UVs there, and unused channels are white, so every PMX (stage models, props, flags, the scene rig and particle carriers) has the same layout. Particle carriers reuse AddUV1/AddUV3 for particle data. No file here has a CLR1 vertex color stream. If one does, it feeds Light Channel 1's vertex source in the bake.

Coordinates: Z mirrored to MMD's left-handed space, scale 0.125 (1 game cm = 1/8 MMD unit, so Mario ≈ Miku height).
Triangle winding was checked against the authored normals (99.9 % agreement).

## Vertex normals (exact from the BMD)
Every PMX vertex normal is the model's own VTX1 normal, decoded the way the GameCube GPU decodes it:
- s16 normals use 14 fraction bits and s8 use 6. The hardware ignores the file's "frac" field for normals.
- The normal is transformed by the J3D normal matrix: the inverse-transpose of the vertex's joint matrix, or of the weighted envelope matrix for skinned vertices. It is then mirrored into MMD space.
- Its length is kept. GX does not renormalise normals, and the shaders don't either. `SMS_NormalizeNormals` in MMEffect switches renormalising on.

Checked against the raw VTX1 bytes for all 23 models that have normals: the largest difference is 3e-8, which is float32 rounding.

Two cases are worth knowing about:
- **basket and shine_empty:** these have non-uniformly scaled joints (basket 0.90/0.96/0.90, shine_empty's glow z 0.686). Earlier builds rotated their normals by the plain joint matrix, which skewed them by up to 19°. They now use the inverse-transpose, as J3D does.
- **bottle_large:** its normals are stored as s16 with frac field 15. The GPU reads them with 14 fraction bits, so in the game they have length 2 and the lit part is twice as bright before clamping. The PMX keeps length 2. Use `--normalize-normals` if you need unit normals for other tools.

Some geometry has **no normals in the .bmd**: most of the map (49 of its 58 shapes), sky, sea, seaindirect, the palm trees and dptmontefence, plus some parts of bottle_large and bottle_short. The game never lights it; its shading is the vertex colours. For it, every .bmd → .pmx conversion builds smooth normals:
- **Welding:** vertices are welded by position across the whole model, so UV, vertex-colour and shape seams don't split the smoothing.
- **Smoothing clusters:** the faces around each point are grouped into smoothing clusters. Faces join when they meet at less than `--smooth-angle` (default 60°), and every vertex in a cluster gets the same angle-weighted normal. Terrain and curved walls come out smooth while box corners stay crisp; `--smooth-angle 180` blends everything.
- **Vertices on a crease** are split, one copy per side. The map gains 8,440 vertices from this (65,225 → 73,665).
- **Meeting game normals:** where generated geometry touches vertices that have BMD normals, it takes those normals, so the two meet without a seam.

Checked on all 27 models: no generated-normal seams remain. Vertices with BMD normals are never changed. The few hard edges left (map 220, back_nozzle_item 12, dptweathercock 7, super_rock_down 7, manhole 2) are in the game's own normals, so they're kept exactly as stored.

### Sky, sea and other unlit models in MMD's own shading
The sky's normals point into the dome, which is correct for a sky seen from inside, and its triangles face inward with back-face culling, as in the game. The game never lights the sky, sea, seaindirect, palm trees or dptmontefence: these models have no normals in the .bmd, and every material is unlit. MMD's default shading (and any effect that uses the PMX toon and light) still lights them, though. With a sky dome's inward normals, the top faces away from the light, so it went grey.

For such models, each material is now set up so MMD can't darken it:
- **No light term:** diffuse is set to 0, so MMD's lighting adds nothing.
- **Emissive colour:** "ambient" (MMD's emissive) holds the game colour. Untextured, vertex-coloured materials like the sky's base layer `_03_sky` get the average of their vertex colours (sky blue), because MMD's own shading can't display vertex colours.
- **White toon:** a white toon texture, `tex/toon_unlit.bmp`.

Sky domes are detected automatically (inward-facing, tall and unlit) and don't cast or receive self-shadow, so the dome can't shadow the stage.

The package's `.emd` / `.fx` render the real GX colour channels, vertex colours and TEV, so they're unaffected. Use them for the true look. Options: `--mmd-unlit auto|all|none` (`all` also applies this to unlit materials of lit models such as the map) and `--sky` / `--no-sky`.

## Bone billboard settings
Every bone has a billboard setting, applied in the vertex shader. A bone's setting also carries its child bones, as in BrawlCrate. Each model has one editable file, `fx/<model>_billboard.fxsub`, listing every bone in hierarchy order:
```
#define SMS_BB_shine      SMS_BB_OFF        // shine  (game: Off, no geometry)
#define SMS_BB_starglow   SMS_BB_STANDARD   //   starglow  (game: Standard)
#define SMS_BB_body       SMS_BB_OFF        //   body  (game: Off)
```
Change a value and reload the effect in MMEffect. The modes are:

| Setting | Behaviour |
|---|---|
| `SMS_BB_OFF` | Normal bone |
| `SMS_BB_STANDARD` | Bone XY plane parallel to the screen, bone Y = screen up. Ignores the bone's rotation (J3D SHP1 type 1) |
| `SMS_BB_STANDARD_PERSPECTIVE` | Like Standard, but faces the camera position rather than the view plane |
| `SMS_BB_ROTATION` | Parallel to the screen, but keeps the bone's roll (its Y axis projected on screen) |
| `SMS_BB_ROTATION_PERSPECTIVE` | Rotation, facing the camera position |
| `SMS_BB_Y` | Turns only about the bone's own Y axis, toward the view direction (J3D SHP1 type 2) |
| `SMS_BB_Y_PERSPECTIVE` | Y, turning toward the camera position |

- **Defaults:** these come from the BMD. J3D stores billboarding per shape (SHP1 matrix type), and only `shine` and `shine_empty` use it: their star-glow card is a Standard billboard. A game billboard becomes the bone's default only when that is exact, meaning all the bone's geometry is billboarded and no child bone has geometry. Otherwise it gets its own `..._Shape` line. The JNT1 flag value 2 seen on many joints only marks joints without geometry and is not a billboard.
- **Command line:** you can also set modes at conversion time with `--billboard JOINT=MODE` (repeatable; `JOINT` may be `all`). MODE is one of `Off, Standard, StandardPerspective, Rotation, RotationPerspective, Y, YPerspective`.
- **How it works:** the vertex is taken into its bone's space using the live bone matrix (CONTROLOBJECT) and the joint's rest axes. It is then rebuilt on camera-facing axes, so posing and moving bones still works and the joint's scale is kept, as `J3DCalcBBoardMtx` does. Normals turn with it. Each material also has a zplot technique, so self-shadows follow the billboard.
- **Checks:** Standard and Y reproduce `J3DCalcBBoardMtx` and `J3DCalcYBBoardMtx` to 5e-13, going through the Z mirror into MMD and back to game view space (200 random joints and cameras). All shaders compile in all 7 modes.
- **Material split:** to let every bone carry its own setting, a J3D material whose shapes sit on several bones becomes one PMX material per bone, named `material@bone`. Only super_rock_down is affected (2 → 17 materials).

## Light channels 0 and 1
Each GX material has two color channels (COLOR0/ALPHA0 and COLOR1/ALPHA1). For each channel it chooses a material source (register or vertex color), whether lighting is enabled, which light slots light it (`litmask`), an ambient source, a diffuse function and an attenuation function.
- **Baked (AddUVs):** each vertex is lit with its own material's channel setup and the game's object light rig from scene.bin:
  - **Slot 0:** `太陽（オブジェクト）`, the white sun at (200000, 500000, 200000).
  - **Slot 1:** the sub-sun, which is black.
  - **Slot 2:** `太陽スペキュラ`, the specular sun.
  - **Ambient:** the material ambient register, 128 gray, the same value as `太陽アンビエント（オブジェクト）`.

  Vertices are now per shape, so a vertex shared by two materials carries each material's own lighting.
- **Channel 1 is a specular channel** in every model that uses it (cannon, coins, bottles, basket, weathercock, FLUDD item, the map's metal/pipe/roof materials). It's lit only by slot 2 with GX SPEC attenuation and no ambient. Specular depends on the camera, so the bake uses the half-vector for a view from the sun (the brightest case), with shininess 16 (`GXInitLightShininess`; the game's value isn't stored in the files).
- **Checked:** the cannon's diffuse channel 0 and specular channel 1 match an independent recomputation of the GX formulas (errors 5e-8 and 3e-7).

**MMEffect controls (per model):**
| control | effect |
|---|---|
| `Ch0 mode` / `Ch1 mode` | 0 = baked (default), 1 = live (MMD light; specular uses the real camera half-vector), 2 = unlit (material/vertex color only) |
| `Ch0 material tint` / `Ch1 material tint` | color multiplier on the channel's material color (all modes) |
| `Ch0 ambient (live)` / `Ch1 ambient (live)` | scales the ambient term in live mode |
| `Specular shininess (live)` | GX shininess for SPEC channels in live mode |

## Using it in MMD + MME
1. Load any model's `.pmx`. Its effects are applied automatically: each model folder has a **`<model>.emd`** next to the .pmx, and MME (or nanoem) reads it when the model is loaded. It assigns `fx/<model>_all.fx`, a single effect whose techniques cover every material through MME's `Subset` annotation.
2. Alternative: **`<model>_per_material.emd`** assigns each material its own `fx/NN_<material>.fx` (`Obj[n]` = PMX material n). Load it from MMEffect's Effect Assignment window, or rename it to `<model>.emd` to make it the default.
3. Manual assignment still works: MMEffect → Effect Assignment → select the model → choose `fx/<model>_all.fx`, or expand the model into subsets and assign the per-material .fx files.
4. bti_pmx models each have `<name>.emd` pointing at their `<name>.fx`.

.emd format (INI, CRLF, paths relative to the model folder):
```
[Info]
Version = 3

[Effect]
Obj = fx\map_all.fx        ; whole-model effect, or "none"
Obj[0] = fx\00__51_kage.fx ; optional per-material overrides
```
3. Tunables in the effect: the light-channel controls below, `Vertex color` (0–1 strength of AddUV2 in live/unlit modes), `Brightness`, `Anim speed`, and a `scrollN` float2 per texture matrix for extra UV scroll (added on top of any BTK animation).

Without MME the PMX still renders with its first TEV texture, but vertex colors (AddUV2) only show with the effect.

## K0 alpha morph (belldolpic, monumentshine)
Both bodies have a 7-stage TEV program. Stage 0 compares the `H_shinemonument_polmask1` alpha against **TEV constant color 0's alpha** (K0.a = 100/255) with a GR16 > test, and the result masks where the gold/shine layer goes.
- Each PMX has a **material morph `K0_Alpha_0`** in the facial-panel "Other" group, targeting only the body material. It is a no-op multiply, so plain MMD shows no change.
- The effect reads that morph's weight with MME `CONTROLOBJECT` (`item = "K0_Alpha_0"`) and sets `K0.a = lerp(K0.a, 0, weight)`. At 1.0 the mask threshold is 0, so every texel with any mask alpha passes. Values in between fade the threshold, and the morph can be keyframed.
- Converter option: `--kalpha-morph N` adds a `KN_Alpha_0` morph for any model. Only materials whose TEV really consumes KN's alpha get it.

## Scene placements (`tools/scene2pmx.py`)
scene.bin is the stage's JDrama object tree: nested groups of actors, each with a type, a Japanese description, position, rotation (degrees), scale, and character/model names. The reader detects group nodes from the file structure, so every group class is handled.
- **scene/scene.pmx** is a bone-only rig: 403 objects become 423 bones, counting the group bones.
  - **Position:** each object is a bone at its position, converted the same way as the models (Z mirrored, scale 0.125), so it lines up with map.pmx.
  - **Rotation:** stored as the bone's **local axes**, and the bone tail points along the object's up axis.
  - **Hierarchy:** groups become parent bones, so moving a group bone moves everything in it.
  - **Bone names:** each bone uses the game's description, e.g. `palm 3`, `マンホール`, `マリオ`. The English name field holds the object type.
  - **Display frames:** one per game group (objects, NPCs, enemies, items, managers ...).
  - **Also included:** Mario's 16 spawn/return points and the 15 lights.
  - **Geometry:** one invisible triangle, so MMD loads the rig.
- **scene/scene_objects.csv / .json** list every object: bone, type, description, character, model name, group path, game position, rotation and scale, the converted MMD position, and **`converted_model`**, the path of the matching PMX in this package. 97 placements are linked: palms, manholes, crates, weathercocks, flags, cannon, monument, bell, fence, coins, blue coins, Shine Sprites, sun billboards and the Shine chip.
- Placing a prop: load its PMX and copy the bone's position, or the `mmd_x/y/z` and `rot_*` columns from the CSV. The scale column gives non-uniform object scales (flags use 1×8×2 and similar), which PMX bones can't hold.
- Checked against map.pmx: Mario, the cannon and all NPCs sit exactly on the ground surface beneath them.

```
python tools/scene2pmx.py scene.bin outdir [--scale 0.125] [--name scene] [--models <folder of converted models>]
```

## Texture animation as UV morphs + VMD (`--btk-mode uvmorph`)
By default a `.btk` is baked into the effects (see above). With `--btk-mode uvmorph` (the default in `batch_bmd2mmd.py`; `--btk-shader` there goes back to baking) it becomes **PMX UV morphs plus `<name>_btk.vmd`** instead, so the animation lives on the MMD timeline: 30 fps, the same as J3D, frame N of the BTK is frame N in MMD.
- A BTK drives a texture matrix `uv' = M*uv + t` (scale/rotate about a centre, then translate). Every term is linear in its own weight, so six morphs per animated matrix are exact: `a` = m00-1, `b` = m01, `c` = m10, `d` = m11-1 (scale and rotation), `u`, `v` = translation. The morph offsets are fixed per vertex ((u-cu), (v-cv), or 1); the VMD carries the weights.
- Names: `UV<material>_<texmtx><uv channel><term><sign>`, e.g. `UV02_00u+`. UV channel 0 = TEX0 (the PMX UV, morph type 3), 1 = TEX1 (AddUV1, type 4), 2 = TEX2 (AddUV4, type 7). Weights are always 0..1: a larger value is folded into the morph's offsets, a negative one goes to the `-` morph. Constant parts (e.g. the sky's fixed 4x tiling) are a single key at frame 0.
- The Hermite curves are sampled at every frame and thinned to the keys that keep the result within `--btk-tol` UV units (default 1e-4). The sky's scrolls ease in and out (zero tangents), so they need 100-200 keys per morph. `--btk-loops N` repeats the animation N times in the VMD.
- The shader applies the identity for those matrices (the morphs move the UVs instead), so **load `<name>_btk.vmd`**; without it the textures are at the neutral, untransformed UVs. Matrices that are not plain UV transforms (env/projection mapping) stay baked in the shader, and `--btk-adduv-shader` keeps TEX1/TEX2 (additional UV) animations there too, in case your MMD ignores additional-UV morphs (types 4-7). Only the main UV morph is certain to be applied by MMD itself.
- Every conversion reads the written PMX and VMD back, applies the weights the way MMD does (linear between keys) and compares with J3D's texture matrix at sampled frames; the result is printed (`read-back max UV error`). sky: 9 morphs, 1288 keys, 1.4e-05.

## Scene morphs and VMD (`tools/scene2morph.py`)
The same scene.bin placements as morphs instead of bones. **scene/scene_morph_01.pmx … scene_morph_08.pmx** (the scene, 50 objects per file; see below) each have one bone at the origin per placed object, a small arrow marker on it (the long tip is the object's +Y), and up to three morphs per object (only the ones that change something; empty or identity morphs are never written):
- **`T###_<description>`** (Translation): a bone morph that moves the bone to the object's position.
- **`R###_<description>`** (Rotation): a bone morph that rotates it by the object's rotation.
- **`S###_<description>`** (Scale): a vertex morph on the marker that stretches it by the object's scale. PMX bone morphs can't scale, so the marker carries it.

Weight 1.0 is the game value, 0 is neutral, and values in between blend. Same conversion as the rig (Z mirrored, x0.125, rotation S*R*S). Each **scene/scene_morph_NN.vmd** keys every morph that differs from neutral to 1.0 at frame 0, so loading a pair puts its objects where the game does. Load every PMX with its own VMD. **scene_morph_map.csv** maps each morph name to its object (MMD and VMD address names by their first 15 Shift-JIS bytes, so bones and morphs are named an index plus a truncated description, unique within those bytes).
- 398 objects -> 556 morphs, all keyed. The 5 conductor manager nodes (`FruitsBoatManager`, `MonteMAManager`, `MonteMDManager`, `MonteWManager`, `EffectColumWaterManager`) have no transform; their payload is text. `scene2pmx.py` lets them through as ~0-scale objects, so `scene2morph.py` skips them.
- Every run reads the PMX and VMD back, applies the morph weights the way MMD does and compares each marker vertex with the game transform (local vertex, scale, rotate, translate, then convert): max error 3.9e-07 (float32).
- **Chunked by default.** One file with all 398 objects (399 bones, 556 morphs) makes MikuMikuDance hang on load, so the scene is written as PMX/VMD pairs of 50 objects (`--chunk 50`, the default: 8 pairs, `scene_morph_01` to `scene_morph_08`). `--chunk N` changes the size and `--chunk 0` writes one big file. `scene_morph_map.csv` lists which file each object is in. Load all the PMX files in one MMD project, each with its own VMD.
- **Merging.** `--merge` also joins the chunk files just written into one `scene_morph.pmx` + `scene_morph.vmd` (plus `scene_morph_merged_map.csv`, the map with the model column pointing at the merged file). `--merge-only DIR` does the same for chunk files already in `DIR` (it only needs the `scene_morph_NN.pmx`/`.vmd` files, not `scene.bin`; add `--name` if the files aren't called `scene_...`). Bones, vertices, morphs and display-frame entries are renumbered, and the result is byte-for-byte what `--chunk 0` writes. The chunk files stay where they are. Only merge if you need one file: the merged scene is the one that hangs MMD.
- `scene/scene_split/` holds the same 8 pieces as first split by hand from the single file: PMX only (no VMDs), with no additional UV channels (the scene markers use none), so they are smaller. Use the pairs in `scene/` unless you need the stripped files.

```
python tools/scene2morph.py scene.bin outdir [--scale 0.125] [--name scene] [--marker 0.5] [--chunk 50] [--merge] [--models <converted models>]
python tools/scene2morph.py --merge-only DIR [--name scene]
```
It also writes the bone rig (`scene.pmx`, CSV, JSON), so pass `--models` to keep the model links. `build_all.sh` runs it, and `batch_bmd2mmd.py` converts a `scene.bin` found in its input folder (`--no-scene` skips it).

## MMD project (`delfino_plaza.pmm`, `tools/scene2pmm.py`)
`delfino_plaza.pmm` is a MikuMikuDance project ("Polygon Movie maker 0002") that loads the stage, the sun billboard and every scene object with a converted model, **105 models** in total:
- **Stage:** sky (at the scene's Sky position), sun billboard, map, sea, seaindirect.
- **Placed objects (100):** 18 + 5 palms, 13 manholes, 12 crates, 12 Shine Sprites, 7 coins, 7 blue coins, 4 sun billboards, 4 weathercocks, 9 flags, 3 Pinna fountain effects, 2 bells, the cannon, the monument, the fence and the Shine chip.

**Placement:** each model is placed with an initial keyframe on its root bone, using the scene.bin translation and rotation (Z mirrored, ×0.125). It's corrected for models whose root bone isn't at the origin. Checked against the scene placements: the maximum vertex error is 5e-4 units.

**Camera and light:** the camera looks at Mario's spawn point. The light uses the game's object sun direction at MMD's default intensity. Ground shadow is off; self-shadow is on.

**Model paths:** MMD stores model paths exactly as written. This file uses paths **relative to the .pmm** (`map\map.pmx`, ...). If your MMD asks you to locate the models, regenerate it with your folder:
```
python tools/scene2pmm.py scene.bin <package folder> delfino_plaza.pmm --root "C:\MMD\UserFile\SMS"
```
or `PMM_ROOT="C:\MMD\UserFile\SMS" sh tools/build_all.sh ...`. Options: `--no-stage`, `--with-rig` (also loads scene.pmx), `--max-models` (a PMM holds at most 255 models).

**Limitations:**
- 12 objects have non-uniform scale, which bones can't hold: flags at 1×8×2 to 1×4.3×7, and the decoy crates at ×2. They load at their model's own size.
- The layout follows the PMM v2 format as implemented by nanoem, and `tools/check_pmm.py` walks every field of the file. It hasn't been opened in MikuMikuDance itself.

## Sun (`sun/`, `tools/sun2pmx.py`)
The game draws the sun as a **billboard sprite** at scene.bin's `SunModel` (`太陽モデル`): game position (200000, 500800, 197800), scale 30. `SunMgr` adds a lens flare. (`billboard_sun` / `太陽の看板` are different objects, the rotating sun signboards.)
- **The PMX:** `sun.pmx` has one quad and a **`sun` bone** resting at the SunModel position (25000, 62600, -24725 in MMD units). That's 60.7° up, the same direction as the PMM light and the sun used for the baked channels.
- **The effect:** `sun.fx` keeps the quad facing the camera and places it along the camera-to-sun direction at a fixed distance inside the sky dome, with a constant angular size. MMD's far clip never cuts it off, and buildings still hide it.
- **In the PMM:** it's loaded right after the sky. Move the `sun` bone to move the sun.
- **Controls:** distance, disc radius (degrees), glow size, sun and glow colors, intensity.
- **No game texture yet:** the sprite is a generated disc and glow, because none of the uploads contain the sun texture. To use the real one: `python tools/sun2pmx.py scene.bin <package> --texture sun.bti` (or set `SUN_TEXTURE` for build_all.sh).
- The lens flare (`SunMgr`) isn't reproduced.

## Particle effects (`tools/jpa2pmx.py`)
Each .jpa (JEFFjpa1) becomes a **particle carrier PMX**: N quads (the most particles the emitter can have alive), all skinned to an **`emitter`** bone. Each quad carries its particle index and random seeds in AddUV1/AddUV3. The matching `.fx`, applied automatically by the `.emd`, runs the emitter on the GPU from the decoded JPA blocks:
- **BEM1 (emitter):** volume (cube, sphere, cylinder, torus, point, circle, line) with size, sweep and min radius. Rate, or fixed-interval division counts, per frame. Burst vs. continuous emission, start frame and lifetime ± random. Omni/axis/direction/random initial velocity with spread. Per-frame air resistance, integrated in closed form.
- **FLD1 (fields):** gravity and air as acceleration or constant velocity, random as per-particle drift. Other field types are listed as notes in the .fx header.
- **BSP1 (shape):** billboard, Y-billboard or velocity-aligned quads (Direction/Stripe/Line) using the JPA 50-unit base quad × base size. Prm/env colors, with their color-animation tables baked into a small `*_colorramp.dds`. The TEV color combine for `colorInSelect`, blend factors, Z mode and the alpha test.
- **ESP1:** alpha and scale in/out timing, and rotation (angle, speed, random).
- **ETX1:** the second texture as a mask. Indirect distortion is noted, not emulated.
- **KFA1:** InitialVelDir keys are averaged; other key types are noted.

| effect | what it is | particles |
|---|---|---|
| democannon_a | smoke ring burst, 30 puffs at fixed intervals on a circle | 30 |
| democannon_b | spark streaks (DirectionCross) with a color ramp | 40 |
| democannon_c | muzzle glow flash (DirBillboard) with a color ramp | 12 |
| democannon_d | lingering smoke, 0.1/frame for 240 frames | 25 |
| democannon_e | single directional glow with a color ramp | 1 |
| ms_pinna_funsui | Pinna fountain water jet (continuous; StripeCross drawn as velocity streaks) | 21 |

**Using them:** load the PMX and move or rotate the `emitter` bone. The demo-cannon effects are offset from their attach point the same way as in game. To follow the cannon, set `emitter`'s **outside parent** to democannon's `nullA`/`nullB`/`nullC`. Effect parameters (MMEffect): `Start frame`, `Loop length` (bursts replay every N frames; 0 = once), `Speed`, `Size`. Time follows the MMD timeline at 30 game frames per second.

`scene.pmx` links the three Pinna fountain placements to `effects/ms_pinna_funsui`.

## Joint animation (`tools/bck2vmd.py`)
Converts a .bck to a .vmd for the PMX that bmd2mmd made from the same .bmd. Every frame is evaluated with J3D's Hermite curves, the animated joint matrices are composed as J3D does, and each bone gets the VMD translation/rotation that reproduces them in MMD. This was checked against MMD's skinning formula with a synthetic animation: maximum error 6e-14 units. VMD bones can't scale, so scale tracks become keys for per-axis vertex morphs `<joint>_sx/_sy/_sz`, which bmd2mmd adds with `--scale-morphs <joint>|all`.

**democannon_dom.bck isn't converted:** it animates **3 joints**, a dome that rises 205 units while scaling Z from 0 to 1 and then wobbles in X/Y. democannon.bmd has 5 joints, so the animation belongs to another model, presumably `democannon_dom.bmd`. With that file:
```
python tools/bmd2mmd.py democannon_dom.bmd out/democannon_dom --scale-morphs all
python tools/bck2vmd.py democannon_dom.bmd democannon_dom.bck out/democannon_dom/democannon_dom.vmd
```
`build_all.sh` does this automatically when the model is present.

## Textures (DDS)
- CMPR textures (the game's S3TC variant) are converted block-for-block to **DXT1**, with no re-compression. The game's own mip levels are kept bit-exact, and any missing levels down to 1×1 are generated and DXT1-encoded.
- Every other format (I4, I8, IA4, IA8, RGB565, RGB5A3, RGBA8, paletted) becomes **A8R8G8B8**. The game's mip levels are kept and the rest are generated.
- PMX texture paths and every .fx `ResourceName` point at the .dds files. `--tex png` brings back PNG output.

## Indirect texturing (seaindirect)
The MAT3 indirect block is fully parsed: indirect orders, the 3 offset matrices with exponents, coordinate scales, and per-stage format, bias, matrix, wrap and add-prev. In the shader:
- The indirect texture (B_indYURAYURA) is sampled as `.abg × 255`, biased by -128 as the material specifies, multiplied by the matrix × 2^exp, and added to the stage's texture coordinate in texels. Its scroll comes from seaindirect.btk.
- The stage texture `indirectdummy` is a placeholder that the game fills with a copy of the framebuffer at runtime. Here it is an MME **offscreen render target `SMS_SceneRT`**: the scene behind the water, drawn with this model hidden. You can change what's drawn into it on the SMS_SceneRT tab of MMEffect.
- The `Refraction` slider scales the distortion. 1.0 matches the game's offsets relative to a 640×480 framebuffer.
- A projection texture is treated as a screen copy only when it is a tiny placeholder. Real projected textures, such as the underpass hole shadow, stay ordinary projected decals.

## What is translated from MAT3
- **TEV stages** (1–3 per material): every color/alpha combiner (`d ± lerp(a,b,c)`, bias, scale, clamp/11-bit signed), all 4 registers, konst selectors, texture/rasterizer swap tables, and the 8 compare ops.
- **SRTG texgens** (toon ramps): UVs taken from the lit color channel, as on GX.
- **Color channels**: material/vertex source, ambient, GX lighting (driven by MMD's light) for the 7 map materials that enable it (the env-mapped metal and pipes, and the roofs).
- **TexGens**: TEX0–2, NRM, POS sources; SRT texture matrices baked as constants; env-map and projection modes.
- **Alpha compare** → `clip()`, **blend mode** → `SrcBlend/DestBlend/BlendOp`, **Z mode** → `ZEnable/ZFunc/ZWriteEnable`, **cull mode**.
- **Draw order**: opaque → edge → translucent, following INF1 order within each group, matching how J3D sorts.

## Known approximations
- Texture animation is baked where a .btk was supplied (sky, sea, seaindirect). Map and sea texture matrices are static; use the scroll sliders there. Animations loop over the BTK length (14,999 frames ≈ 8.3 min for the sky), and `Anim speed` scales them. TIME is synced to the MMD timeline, so scrubbing and rendering are deterministic.
- Color animation (BRK/BPK), texture swaps (BTP) and joint animation (BCK) aren't included.
- Projection-mapped texgens (1 material) use screen-space UVs.
- Alpha-side TEV compare ops in R8/GR16/BGR24 mode compare alpha rather than the color channels. Neither file uses compare ops, so this doesn't affect these models.
- Indirect dynamic (S/T) matrices and indirect wrap modes aren't used by these files. If a material uses them, the shader approximates them and notes it in the material's header comment.
- No material here enables fog. Fog is still emitted if one does.
- Edge outlines and MMD ground shadow are turned off for stage use. Ground shadow is off in two places: the material flag in every PMX, so it stays off without MME, and the effects' shadow pass. Self-shadow casting (zplot) still works.

## BTI → PMX (`tools/bti2pmx.py`)
Turns any .bti into a textured PMX plus a matching `.fx` (open the .pmx, then assign the .fx next to it).
- `--mode flag` (default): an upright plane hung from a pole on its left edge. It is subdivided (`--segments`, default 16) and rigged with a bone chain `flag_1..N` (`--bones`, default 6) using BDEF2 weights, so you can pose it in MMD. The .fx adds an animated wave on the timeline (Wave amplitude/frequency/speed sliders). The wave is zero at the pole and grows toward the free end.
- `--mode plane`: a flat ground quad (decals, water/wave overlays). `--mode board`: an upright quad with no bones (signs, posters).
- Size: `--width` in MMD units. The default is 16 texture pixels per unit, and the height follows the texture's aspect ratio.
- Transparency is picked from the texture's alpha (`--blend auto`): cut-out flags get an alpha test, soft alpha gets alpha blending, and solid textures render opaque. You can override with `--blend opaque|alphatest|alpha|add`.
- Vertex layout matches the stage models: UV = texcoord, AddUV1 = (u, v), AddUV2 = vertex color (white).

Included in bti_pmx/: flagmonte, flagredsun and flagwhite (flags with wave), and wave (a 200×400 ground plane with alpha blending).

## Rebuilding everything
`sh tools/build_all.sh <folder with the game files> <outdir>` regenerates every model, texture, shader, .emd and the scene rig in one go. Files are matched by name (map.bmd, sky.bmt, sea.btk, scene.bin ...).

## Re-running
To convert a whole folder of `.bmd` files (recursively), keeping the BMD normals and checking each written PMX against its source:
```
python tools/batch_bmd2mmd.py <input folder> <outdir> [--scale 0.125] [--tex dds|png] [-v]
```
A same-named `.bmt` / `.btk` next to a model is applied automatically. A `scene.bin` is converted too: it is looked for in the input folder, then up to 4 folders above it (in the game's layout it sits above the model folders), or give it with `--scene path/to/scene.bin`; `--no-scene` skips it. Failures don't stop the batch; see `batch_log.txt`.

One model at a time:
```
python tools/bmd2mmd.py some_model.bmd outdir --name name [--scale 0.125] [--bmt some_model.bmt] [--btk anim.btk ...] [--btk-mode shader|uvmorph] [--tex dds|png]
       [--billboard JOINT=MODE ...] [--normalize-normals] [--smooth-angle DEG] [--mmd-unlit auto|all|none] [--sky|--no-sky]
python tools/bti2png.py *.bti -o outdir [--format dds|png]   (DDS by default)
python tools/sun2pmx.py scene.bin package_dir [--texture sun.bti]
python tools/scene2pmm.py scene.bin package_dir out.pmm [--root WINPATH]
python tools/jpa2pmx.py effect.jpa -o outdir
python tools/bck2vmd.py model.bmd anim.bck out.vmd
python tools/bti2pmx.py flag.bti -o outdir [--mode flag|plane|board] [--width W] [--segments N] [--bones N] [--no-wave] [--blend ...]
```
Requires Python 3, numpy and Pillow.
