# SMS J3D → MMD conversion (Delfino Plaza stage + objects)

## Contents
```
map/  map.pmx                     65,225 verts · 53,696 tris · 58 materials · 10 bones
      material morph Hide_Interiors: hides the boathouse (01house) and cafe interiors (see "Hide morphs")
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

Coordinates: Z mirrored to MMD's left-handed space, scale 0.05 by default (1 game unit = 0.05 MMD units, so the whole plaza is 20× smaller than in the game). Every tool takes `--scale`, and the batch passes its `--scale` to every step, scene.bin included; `--scale 0.125` gives the old size (Mario ≈ Miku height). To change the units of files that are already converted without the game files, use `tools/rescale_mmd.py` (below).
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
- **Channel 1 is a specular channel** in every model that uses it (cannon, coins, bottles, basket, weathercock, FLUDD item, the map's metal/pipe/roof materials). It's lit only by slot 2 with GX SPEC attenuation and no ambient. It is drawn as **specular**: the game sets GX_LIGHT2 with `GXInitSpecularDir(sun)` and `GXInitLightShininess(50)` (`TLightCommon::setLight`, `src/MarioUtil/LightUtil.cpp`), so the highlight is x² / (25 − 24x²) of N·H, with N·L, light colour × channel-1 material colour. In the .fx, **Ch1 mode defaults to live**: the half-vector of the scene.bin sun and the real MMD camera, so the highlight is a small spot that moves with the view. Before, the channel was baked with a half-vector for a view from the sun and an assumed shininess of 16. That lit a broad area, and the TEV's ×3 (`(RASC + ½RASC) × 2`) washed it out to white (the cannon's white blob). The bake (Ch1 mode 0) now uses shininess 50 too. *Specular from the game sun* = off uses the MMD light instead. **Plain MMD (no MME):** materials with this channel get PMX specular = channel-1 material colour, power 25 (the MMD power closest to the shininess-50 lobe near its peak).
- **Checked:** the cannon's diffuse channel 0 and specular channel 1 match an independent recomputation of the GX formulas (errors 5e-8 and 3e-7).

**MMEffect controls (per model):**
| control | effect |
|---|---|
| `Ch0 mode` / `Ch1 mode` | 0 = baked (Ch0 default), 1 = live (Ch1 default; channel 0 uses the MMD light, specular uses the game sun and the real camera's half-vector), 2 = unlit (material/vertex color only) |
| `Ch0 material tint` / `Ch1 material tint` | color multiplier on the channel's material color (all modes) |
| `Ch0 ambient (live)` / `Ch1 ambient (live)` | scales the ambient term in live mode |
| `Specular shininess (live)` | GX shininess for SPEC channels in live mode (default 50, the game's) |
| `Specular from the game sun` | on (default): the scene.bin sun direction/colour, off: the MMD light |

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

## Hide morphs (map: `Hide_Interiors`)
map.pmx has a **material morph `Hide_Interiors`** (facial panel "Other") that makes the boathouse and cafe interiors disappear:
- **What it hides:** every material on the joint `01house` (the boathouse interior, its child joint `maniya`: `_51_objA(2)`, `_51_objB(2)`, `_51_objC(2)`, `_m52_white_wall(2)`, `_mani_notex(2)`, `_mani_objD`, `_mani_yane`, and the Shine Sprite inside, `_m_shine_body_env` / `_m_shine_eyes_env`) and on the joint `cafe` (`_51_objA`, `_51_objB`, `_51_objC`, `_cafeten_1`, `_cafeyuka_1`, `_m52_white_wall`, `_mani_notex`): 16 of the 58 materials.
- **Weight:** 0 = shown, 1 = gone. It can be keyframed.
- **Plain MMD (no MME):** the morph multiplies those materials' diffuse and edge alpha by 0, so MMD hides them itself.
- **With the package effects:** the effects ignore PMX material colours, so each target material's effect reads the morph weight with `CONTROLOBJECT` (like the K0 morph). At 1.0 the vertices are moved outside the clip volume (nothing drawn, no self-shadow). Between 0 and 1 a 4×4 screen-door dither fades them out, which works for opaque materials too. Self-shadow casting stops from 0.5 up.
- **Tools:** `bmd2mmd.py` adds it by default when the model is called `map` (`DEFAULT_HIDE_MORPHS`), so `build_all.sh` and `batch_bmd2mmd.py` rebuild it. `--hide-morph NAME=JOINT[,JOINT...]` (repeatable) adds a hide morph for any joints of any model (child joints included) and replaces the defaults; `--no-hide-morphs` turns them off.

## Scene placements (`tools/scene2pmx.py`)
scene.bin is the stage's JDrama object tree: nested groups of actors, each with a type, a Japanese description, position, rotation (degrees), scale, and character/model names. The reader detects group nodes from the file structure, so every group class is handled.
- **Left out by default: coins, water-hit coins, lights, Shine Sprites and the Ambient Group.** 159 of scene.bin's 403 objects (106 `Coin` incl. the invisible ones, 7 `CoinBlue`, 19 `WaterHitHideObj` 水ヒットコイン water-hit coins, 15 `Light`, 12 `Shine`) are not written to scene.pmx, its CSV/JSON or the scene2morph files; a group left empty by this (the Light Group) is dropped too. The `Ambient Group` (`AmbAry`, with its 6 `AmbColor` ambient colours, which have no position) is dropped as a whole, so it no longer appears as an empty bone. `--exclude` picks the categories (`coins`, `watercoins`, `lights`, `shines`, `ambient`, comma-separated, or `none` / `all`); `--exclude none` gives the full rig as before. `scene2pmm.py` is not affected: the PMM still places the coin and Shine models.
- **scene/scene.pmx** is a bone-only rig: 244 objects become 262 bones, counting the group bones.
  - **Position:** each object is a bone at its position, converted the same way as the models (Z mirrored, scale 0.05), so it lines up with map.pmx.
  - **Rotation:** stored as the bone's **local axes**, and the bone tail points along the object's up axis.
  - **Hierarchy:** groups become parent bones, so moving a group bone moves everything in it.
  - **Bone names:** each bone uses the game's description, e.g. `palm 3`, `マンホール`, `マリオ`. The English name field holds the object type.
  - **Display frames:** one per game group (objects, NPCs, enemies, items, managers ...).
  - **Also included:** Mario's spawn/return points. (The 15 lights are left out by default; `--exclude none` brings them back.)
  - **Geometry:** one invisible triangle, so MMD loads the rig.
- **scene/scene_objects.csv / .json** list every object: bone, type, description, character, model name, group path, game position, rotation and scale, the converted MMD position, and **`converted_model`**, the path of the matching PMX in this package. 97 placements are linked: palms, manholes, crates, weathercocks, flags, cannon, monument, bell, fence, coins, blue coins, Shine Sprites, sun billboards and the Shine chip.
- Placing a prop: load its PMX and copy the bone's position, or the `mmd_x/y/z` and `rot_*` columns from the CSV. The scale column gives non-uniform object scales, which PMX bones can't hold. Flags (1×8×2 and similar) are the exception: their scale is built into their own PMX (see "Flags at their scene size"), and they link to that.
- Checked against map.pmx: Mario, the cannon and all NPCs sit exactly on the ground surface beneath them.

```
python tools/scene2pmx.py scene.bin outdir [--scale 0.05] [--name scene] [--models <folder of converted models>] [--exclude coins,lights,shines,ambient,watercoins|none]
```

## Texture animation as UV morphs + VMD (`--btk-mode uvmorph`)
By default a `.btk` is baked into the effects (see above). With `--btk-mode uvmorph` (the default in `batch_bmd2mmd.py`; `--btk-shader` there goes back to baking) it becomes **PMX UV morphs plus `<name>_btk.vmd`** instead, so the animation lives on the MMD timeline: 30 fps, the same as J3D, frame N of the BTK is frame N in MMD.
- A BTK drives a texture matrix `uv' = M*uv + t` (scale/rotate about a centre, then translate). Every term is linear in its own weight, so six morphs per animated matrix are exact: `a` = m00-1, `b` = m01, `c` = m10, `d` = m11-1 (scale and rotation), `u`, `v` = translation. The morph offsets are fixed per vertex ((u-cu), (v-cv), or 1); the VMD carries the weights.
- Names: `UV<material>_<texmtx><uv channel><term><sign>`, e.g. `UV02_00u+`. UV channel 0 = TEX0 (the PMX UV, morph type 3), 1 = TEX1 (AddUV1, type 4), 2 = TEX2 (AddUV4, type 7). Weights are always 0..1: a larger value is folded into the morph's offsets, a negative one goes to the `-` morph. Constant parts (e.g. the sky's fixed 4x tiling) are a single key at frame 0.
- The Hermite curves are sampled at every frame and thinned to the keys that keep the result within `--btk-tol` UV units (default 1e-4). The sky's scrolls ease in and out (zero tangents), so they need 100-200 keys per morph. `--btk-loops N` repeats the animation N times in the VMD.
- The shader applies the identity for those matrices (the morphs move the UVs instead), so **load `<name>_btk.vmd`**; without it the textures are at the neutral, untransformed UVs. Matrices that are not plain UV transforms (env/projection mapping) stay baked in the shader, and `--btk-adduv-shader` keeps TEX1/TEX2 (additional UV) animations there too, in case your MMD ignores additional-UV morphs (types 4-7). Only the main UV morph is certain to be applied by MMD itself.
- Every conversion reads the written PMX and VMD back, applies the weights the way MMD does (linear between keys) and compares with J3D's texture matrix at sampled frames; the result is printed (`read-back max UV error`). sky: 9 morphs, 1288 keys, 1.4e-05.

## Scene morphs and VMD (`tools/scene2morph.py`)
The same scene.bin placements as morphs instead of bones. **scene/scene_morph_01.pmx … scene_morph_05.pmx** (the scene, 50 objects per file; see below) each have one bone at the origin per placed object, a small arrow marker on it (the long tip is the object's +Y), and up to three morphs per object (only the ones that change something; empty or identity morphs are never written):
- **`T###_<description>`** (Translation): a bone morph that moves the bone to the object's position.
- **`R###_<description>`** (Rotation): a bone morph that rotates it by the object's rotation.
- **`S###_<description>`** (Scale): a vertex morph on the marker that stretches it by the object's scale. PMX bone morphs can't scale, so the marker carries it.

Weight 1.0 is the game value, 0 is neutral, and values in between blend. Same conversion as the rig (Z mirrored, ×scale (0.05), rotation S*R*S). Each **scene/scene_morph_NN.vmd** keys every morph that differs from neutral to 1.0 at frame 0, so loading a pair puts its objects where the game does. Load every PMX with its own VMD. **scene_morph_map.csv** maps each morph name to its object (MMD and VMD address names by their first 15 Shift-JIS bytes, so bones and morphs are named an index plus a truncated description, unique within those bytes).
- 239 objects -> 368 morphs, all keyed (coins, water-hit coins, lights and Shine Sprites left out, as in scene2pmx; `--exclude none` gives 398 objects -> 556 morphs). The 5 conductor manager nodes (`FruitsBoatManager`, `MonteMAManager`, `MonteMDManager`, `MonteWManager`, `EffectColumWaterManager`) have no transform; their payload is text. `scene2pmx.py` lets them through as ~0-scale objects, so `scene2morph.py` skips them.
- Every run reads the PMX and VMD back, applies the morph weights the way MMD does and compares each marker vertex with the game transform (local vertex, scale, rotate, translate, then convert): max error 3.9e-07 (float32).
- **Chunked by default.** One file with all 398 objects (399 bones, 556 morphs) makes MikuMikuDance hang on load, so the scene is written as PMX/VMD pairs of 50 objects (`--chunk 50`, the default: 5 pairs, `scene_morph_01` to `scene_morph_05`). `--chunk N` changes the size and `--chunk 0` writes one big file. `scene_morph_map.csv` lists which file each object is in. Load all the PMX files in one MMD project, each with its own VMD.
- **No additional UVs, and why the merged file crashed MMD.** A merged `scene_morph.pmx` hung MikuMikuDance on load ("Not Responding", no model listed). The merge itself is exact (byte-for-byte what `--chunk 0` writes; indices and values are valid); see "MMD morph limit" below for the likely cause. The one structural difference between the files that are known to load, the hand-split `scene_split/` pieces, and everything the tool wrote was the **4 additional UV channels** that every PMX in this package carries for the shaders. The scene markers and the placement rig never use them, so `scene_morph*.pmx` and `scene.pmx` are now written with **0 additional UVs** (`scene2morph.audit()` and `batch_bmd2mmd.py` check this after every conversion), and `scene2pmx.strip_additional_uv(path)` removes them from an existing PMX. The only other change that is in the files is the display layout: bones in display frames of 50, and morphs spread over the four facial panels in blocks of 100 objects. If the full merged file still fails, `scene_linked_morph.pmx` (below) shows whether size matters.
- **`--linked-only` / `scene_linked_morph.pmx`.** 74 of the 239 objects have a converted model (palms, crates, cannon, flags ...; 100 with `--exclude none`, which adds the coins and Shine Sprites). The rest (NPCs, enemies, cameras, managers) place nothing in MMD. `--linked-only` writes just those 74 as one small file (75 bones, 117 morphs, 444 vertices) with its VMD; `batch_bmd2mmd.py` writes it by default (`--no-scene-linked` skips it) and joins the chunks into `scene_morph.pmx` with `--scene-merge`.
- **Merging.** `--merge` also joins the chunk files just written into one `scene_morph.pmx` + `scene_morph.vmd` (plus `scene_morph_merged_map.csv`, the map with the model column pointing at the merged file). `--merge-only DIR` does the same for chunk files already in `DIR` (it only needs the `scene_morph_NN.pmx`/`.vmd` files, not `scene.bin`; add `--name` if the files aren't called `scene_...`). Bones, vertices, morphs and display-frame entries are renumbered, and the result is byte-for-byte what `--chunk 0` writes. The chunk files stay where they are. Only merge if you need one file; the chunk pairs are the safe route if the merged file misbehaves on your machine.
- **MMD morph limit and the compact merged file.** MikuMikuDance keeps PMD's limits, and the facial ("表情") display frame can list at most **255 morphs** (its count is one byte in PMD). This is the most likely reason the merged file crashed MMD: every file that loaded listed at most 117 morphs there, while the merged files that crashed listed 556 and 368. So a merged (or `--chunk 0`) file that would have more than 255 morphs is now written in **compact form**:
  - each object's Translation and Rotation become **one `P###_<description>` placement bone morph** (both on the same bone, so weight 1 gives exactly the same placement; in between, translation still blends linearly and rotation by slerp);
  - the object's **scale is built into its marker** (the marker shows the scale at rest) instead of an `S###` morph;
  - `scene_morph.pmx` then has **236 morphs** for 239 objects, `scene_morph.vmd` keys all 236, and `scene_morph_merged_map.csv` has `placement_morph` / `scale_in_marker` columns instead of the T/R/S ones;
  - every merge checks the result against the chunk files with their own VMDs (max error 0 here).
  `--compact` forces this form, `--no-compact` keeps T/R/S morphs (the file will not load in MMD above 255). The chunk files and `scene_linked_morph` are under the limit and keep separate T/R/S morphs. This hasn't been tried in MikuMikuDance itself; if the merged file still fails, the chunk pairs remain the safe route.
- `scene/scene_split/` (the older hand-split pieces) has been removed: it still held the coins, lights and Shine Sprites. Use the pairs in `scene/`.

```
python tools/scene2morph.py scene.bin outdir [--scale 0.05] [--name scene] [--marker 0.5] [--chunk 50] [--merge] [--compact|--no-compact] [--models <converted models>] [--exclude coins,lights,shines,ambient,watercoins|none]
python tools/scene2morph.py --merge-only DIR [--name scene]
```
It also writes the bone rig (`scene.pmx`, CSV, JSON), so pass `--models` to keep the model links. `build_all.sh` runs it, and `batch_bmd2mmd.py` converts a `scene.bin` found in its input folder (`--no-scene` skips it).

**`batch_bmd2mmd.py` runs every tool of the package** on a game folder (recursively), each step with its own line in the console and in `batch_log.txt`, and a `--no-…` switch:

| step | inputs | tools | output |
|---|---|---|---|
| `[n/N]` | `.bmd` (+ `.bmt`, `.btk`, `.brk` with the same name) | bmd2mmd | `<outdir>/<folder>/<model>/` PMX, effects, `_btk.vmd` |
| `[anim]` | `.bck`; `.btk` that isn't a model's own | batch_anim2vmd, bck2vmd, btk_morph | VMD next to the model folders; a UV-morph PMX + VMD per extra `.btk` |
| `[bti]` | `.bti` | bti2png, bti2pmx, wave2pmx | `bti/*.dds`; `flag*.bti` → `bti_pmx/<flag>/` (flag); `wave.bti` → `bti_pmx/wave/` (the game's sea-sparkle grid and shader) |
| `[jpa]` | `.jpa` | jpa2pmx, jpa_bake | `effects/<name>/` particle PMX + .fx, `_baked.pmx` + `_baked.vmd` + `_baked_morph.vmd` (`--no-jpa-bake`: carrier only) |
| `[bmd2dds]` | `.bmd` `.bdl` `.bmt` `.bti` | bmd2dds | `textures/<model>/*.dds`, `textures/<name>.dds` with the game's mip levels (`--bmd2dds-bti`, `--bmd2dds-png`, `--tex-full-mips`, `--no-bmd2dds`) |
| `[tex]` | `.tex0` (+`.plt0`) `.brres` | tex2dds | `textures/<name>.dds`, `textures/<archive>/*.dds` | `textures/<model>/*.dds` (every TEX1 texture), `textures/<name>.dds` (TEX0), `textures/<archive>/*.dds` (`--no-tex`) |
| `[jpaplace]` | scene.bin + `.jpa` | jpaplace | `effects/<name>/<name>_<k>.*`: one copy per scene.bin placement with position/rotation/scale built in (`--no-jpa-place`, `--jpa-place-no-scale`) |
| `[ddsmips]` | DDS in `<outdir>` | ddsmips | old-filter mip levels rebuilt |
| `[flags]`, `[sun]`, `[scene]` | scene.bin | flags2pmx, sun2pmx, scene2morph, scene2pmx | see below |
| `[pmm]` | scene.bin | scene2pmm, check_pmm | `scene.pmm` (`--pmm-name`, `--pmm-root`), read back to the last byte |
| `[validate]` | (with `--validate`) | validate_fx, validate_simple_fx | every generated shader compiled with glslangValidator |

Tested on a game-style folder (scene.bin, map.bmd, the sun folder with `glow.brk`, a flag `.bti`, `ms_pinna_funsui.jpa`, an extra `.btk`): every step ran, 0 failures, all shaders compiled, and the PMM read back exactly. (`.bck` goes through the same code as `batch_anim2vmd.py`; there was no `.bck` in the test inputs.)

**`batch_bmd2mmd.py` and old textures:** after the models, a **`[ddsmips]`** pass checks every DDS in `<outdir>`. Textures left there by an earlier version get their generated mip levels rebuilt alpha-weighted (see "Textures"); textures converted in this run, and ones already fixed, are reported as already right. It runs before the scene steps, so `flags2pmx` copies repaired flag textures. `--no-ddsmips` skips it.

**`batch_bmd2mmd.py` and scene.bin:** after the models, it runs three steps for each scene.bin, each with its own line in the console and in `batch_log.txt`:
1. **`[flags]` flags2pmx:** the scene's flags at their scene.bin size → `<outdir>/bti_pmx/<flag>_<y>x<z>/`. Textures are the flag `.bti` files found anywhere under the input folder (in the game's layout, `scene/mapObj/flagWhite.bti` etc.), else flags bti2pmx already put in `<outdir>/bti_pmx/`. A flag with no texture is named in the log and skipped. This runs before scene2morph so the flag placements link to their sized PMX.
   The game's sun models among the input `.bmd` files (`sun/model.bmd`, `glow.bmd`, `sun_lensfx.bmd`) are converted like the others but also get the **`SunModelScale`** morph (the SunModel's scene.bin scale × 0.4 = 12, read from the scene.bin the batch finds); their log line says `morph SunModelScale x12/12/12`. `--no-sun-scale-morph` leaves it out.
2. **`[sun]` sun2pmx:** the SunModel billboard → `<outdir>/sun/`. The size comes from the SunModel scale; when the input folder has `sun/model.bmd` (the game's layout), it gives the exact size. `--sun-model` picks another file, `--sun-texture` adds the sprite art.
3. **`[scene]` scene2morph**, as before.

`--no-flags` and `--no-sun` skip steps 1 and 2.

## Batch animation converter (`tools/batch_anim2vmd.py`)
Converts every `.bck` and `.btk` in a folder (recursively) to VMD. Each animation is matched to its `.bmd` by name (`democannon_dom.bck` → `democannon_dom.bmd`, then `democannon.bmd`; a `prefix-` is ignored; a model in the same folder wins; failing that, a same-folder model sharing the first name part, so `eggyoshi_true.bck` finds `eggyoshi_normal.bmd`) Animations the game shares between models are listed from the decomp: `billboardrot.bck` and `billboardrotrev.bck` go to `billboardsun.bmd` (or `billboarddol.bmd`).
```
python tools/batch_anim2vmd.py <input folder> <outdir> [--scale 0.05] [--model MODEL.bmd] [--map ANIM=MODEL ...]
                                 [--bck-only | --btk-only] [--with-pmx] [--btk-loops N] [--btk-tol 1e-4] [-v]
```
- **.bck → `<outdir>/<sub folder>/<anim>.vmd`**, bone keys as `bck2vmd.py` writes them. The BCK's joint count must equal the model's, so an animation never gets applied to the wrong skeleton (`democannon_dom.bck` fails with a clear message until `democannon_dom.bmd` is present). One exception, as in the game: when the model of the **same name** has fewer joints than the BCK has tracks, the first tracks drive its joints and the rest are unused (`shipdolpic.bck` has 3 tracks, `ShipDolpic.bmd` 1 joint), and the status line says so. Joints with scale tracks get `<joint>_sx/_sy/_sz` morph keys; `--with-pmx` also writes the matching PMX (built with `--scale-morphs all`) in `<outdir>/<sub folder>/<anim>/`.
- **.btk → `<outdir>/<sub folder>/<anim>/<model>.pmx` + `<model>_btk.vmd`.** The VMD drives UV morphs whose offsets depend on the animation, so each BTK gets its own converted model (the same conversion as `bmd2mmd --btk-mode uvmorph`, with the model's `.bmt` applied). Load the PMX from that folder together with the VMD. Tracks that are not plain UV transforms stay in the shader and are listed; a BTK with no usable track writes no VMD and is reported as failed. The read-back UV error is checked as in `bmd2mmd`.
- A failure does not stop the batch. `batch_anim_log.txt` in the output folder has the details, and the exit status is 1 if anything failed.

## MMD project (`delfino_plaza.pmm`, `tools/scene2pmm.py`)
`delfino_plaza.pmm` is a MikuMikuDance project ("Polygon Movie maker 0002") that loads the stage, the sun billboard and every scene object with a converted model, **105 models** in total:
- **Stage:** sky (at the scene's Sky position), sun billboard, map, sea, seaindirect.
- **Placed objects (100):** 18 + 5 palms, 13 manholes, 12 crates, 12 Shine Sprites, 7 coins, 7 blue coins, 4 sun billboards, 4 weathercocks, 9 flags, 3 Pinna fountain effects, 2 bells, the cannon, the monument, the fence and the Shine chip.

**Placement:** each model is placed with an initial keyframe on its root bone, using the scene.bin translation and rotation (Z mirrored, ×scale (0.05)). It's corrected for models whose root bone isn't at the origin. Checked against the scene placements: the maximum vertex error is 5e-4 units.

**Camera and light:** the camera looks at Mario's spawn point. The light uses the game's object sun direction at MMD's default intensity. Ground shadow is off; self-shadow is on.

**Model paths:** MMD stores model paths exactly as written. This file uses paths **relative to the .pmm** (`map\map.pmx`, ...). If your MMD asks you to locate the models, regenerate it with your folder:
```
python tools/scene2pmm.py scene.bin <package folder> delfino_plaza.pmm --root "C:\MMD\UserFile\SMS"
```
or `PMM_ROOT="C:\MMD\UserFile\SMS" sh tools/build_all.sh ...`. Options: `--no-stage`, `--with-rig` (also loads scene.pmx), `--max-models` (a PMM holds at most 255 models).

**Limitations:**
- The 9 flags load at their scene.bin size, from the sized flag PMX files (see "Flags at their scene size"). The 3 decoy crates at ×2 are the only placements left with a scale bones can't hold; they load at their model's own size.
- The layout follows the PMM v2 format as implemented by nanoem, and `tools/check_pmm.py` walks every field of the file. It hasn't been opened in MikuMikuDance itself.

## Sun (`sun/`, `tools/sun2pmx.py`)
The game draws the sun from scene.bin's `SunModel` (`太陽モデル`): game position (200000, 500800, 197800), scale 30. `SunMgr` adds a lens flare. From the decompiled `TSunModel` (doldecomp/sms, `src/Camera/sunmodel.cpp`):
- **The position is only a direction.** Every frame the sun model (`/scene/sun/model.bmd` with a scrolling `model.btk`) is placed **250,000 game units from the camera**, toward the SunModel position.
- **The scale sets the size.** On load the game multiplies it by **0.4**, so scale 30 → **12** on every axis (rotation is 0).
- **`sun.fx`'s disc radius comes from that scale:** 0.014 × 12 = 0.168 is the game's sun-visibility ring in screen coordinates, which at the default gameplay field of view (50°) is **4.48°** (it was a hard-coded 3° before). `--fovy` changes the field of view used for the estimate. (model.bmd's own radius is no measure of the disc: it is a large halo quad, about 25,700 game units, mostly faint corona.) (`billboard_sun` / `太陽の看板` are different objects, the rotating sun signboards.)
- **The PMX:** `sun.pmx` has one quad and a **`sun` bone** resting at the SunModel position (25000, 62600, -24725 in MMD units). That's 60.7° up, the same direction as the PMM light and the sun used for the baked channels.
- **The effect:** `sun.fx` keeps the quad facing the camera and places it along the camera-to-sun direction at a fixed distance inside the sky dome, with a constant angular size. MMD's far clip never cuts it off, and buildings still hide it.
- **In the PMM:** it's loaded right after the sky. Move the `sun` bone to move the sun.
- **Controls:** distance, disc radius (degrees; default from the SunModel scale), glow size, sun and glow colors, intensity.
- **The generated disc** in `sun.fx` stands in when the game's sun models aren't available. With them (below) it is off by default (`Generated disc` slider).

### The game's sun, lens glow and lens flare (`sun2pmx.py --sun-dir`)
Given the game's sun folder, `sun2pmx` converts its three models with `bmd2mmd` (billboards, `.btk`, `.brk`) and places each one the way the decompiled game code does, on MMD's camera:

| part | files | game code | what the effect does |
|---|---|---|---|
| `sun/sun_model/` | model.bmd + model.btk | `TSunModel` | the sun in the world, 250,000 game units from the camera toward the `sun` bone, scale 30 × 0.4 = 12; billboarded halo layers; material 1's TEV colour 0 alpha = EaseOut(50, 255, visibility); not drawn beyond 3 screens off-centre |
| `sun/sun_glow/` | glow.bmd + glow.btk + glow.brk | `TLensGlow` | flat on the screen at the sun's screen position, 0.02 screen pixels (of 448) per model unit (`--sunset`: 0.02–0.03 by visibility); `.brk` flickers its konst colours on a 30-frame loop; TEV colour 0 alpha = 0 up to 2 of 17 visible points, then EaseOut(0, 255, (visible − 2) / 15); hidden beyond 1.5 screens |
| `sun/sun_lensfx/` | sun_lensfx.bmd | `TLensFlare` | at the sun, scale (60, 60, 80), its Z axis aimed at the point on the near plane (10 units) at −30000 × the sun's screen position, so the 11 billboarded elements run from just past the sun through the screen centre to the far side; alpha = EaseOut(75 × visibility, 255, visibility), 0 beyond 1.75 screens, hidden beyond 3 |

- **Placement:** all three follow `sun.pmx`'s `sun` bone (or the scene position if `sun.pmx` isn't loaded). **Distance** stands for the game's 250,000 units: everything is scaled with it around the camera, so the picture is the same at any distance. A numeric check over 40 random cameras (fov 20–60°, 4:3 and 16:9) puts every vertex on the same pixel at Distance 9000, 2000 and 31250 (= the game's 1:1 at scale 0.125; the default Distance is the game's 72,000 units × scale, 3600 at 0.05), the glow at exactly the game's screen size, and every flare element on the line through the sun and the screen centre.
- **Visibility:** the game counts how many of 17 points around the sun aren't covered by geometry and fades the glow and flare by that. An MMD effect can't read that, so a **Visibility** slider (1 = sun in the open) stands in for it; keyframe it where buildings cover the sun. The game's frame-to-frame easing of these fades is left out.
- **Billboards:** the BMD's billboard bones (2 in model, 2 in glow, 11 in sun_lensfx) are kept, as in every bmd2mmd model (`<part>_billboard.fxsub`).
- **`SunModelScale` morph** (all three parts, facial panel "Other"): scales the whole model about its origin by the SunModel's scale × 0.4, i.e. scene.bin's 30 → **12** on every axis, the size `TSunModel` draws (the raw 30 would be 2.5× too big). It is for plain MMD and other effects; the package's effects place and size the sun themselves, so they take the morph back out first (`SMS_PRE_ANCHOR`, before the billboard) and the picture is the same at any morph weight. In the game only the sun model is scaled by the SunModel; the glow and flare have their own fixed scales (0.02 on screen, 60/60/80), which the effects apply. `bmd2mmd.py --model-scale-morph NAME=SX[,SY,SZ]` adds such a morph to any model.
- **In the PMM:** the sun model is drawn right after `sun.pmx` (behind the stage); the glow and the flare are the last two models, over everything, like the game.
- **Usage:** `python tools/sun2pmx.py scene.bin <package> --sun-dir <game sun folder>` (or `--sun-model .../model.bmd`: its folder is used). `batch_bmd2mmd.py` picks up a `sun/` folder with `model.bmd` in its input, and `build_all.sh` uses `SUN_DIR` or the folder of `sun_lensfx.bmd`. Uploaded names with a `<hash>-` prefix are recognised.

**bmd2mmd additions behind this (usable for any model):**
- **`--brk FILE.brk`:** TEV colour register animation (J3D `TRK1`, colour and konst registers), Hermite keys looped on the MMD timeline in the effects.
- **Placement hook:** a model's `<name>_billboard.fxsub` may define `SMS_PRE_ANCHOR(pos)`, run before the billboard, `SMS_ANCHOR(pos, normal, origin, restpos)`, run after the billboard and before projection, and `SMS_TEVREG0_ALPHA(material)`, the value game code writes into TEV colour 0's alpha. Without them the effects are unchanged (map.pmx: same PMX, all 232 shader entry points compile).

## Particle effects (`tools/jpa2pmx.py`)
Each .jpa (JEFFjpa1) becomes a **particle carrier PMX**: N quads (the most particles the emitter can have alive), all skinned to an **`emitter`** bone. Each quad carries its particle index and random seeds in AddUV1/AddUV3. The matching `.fx`, applied automatically by the `.emd`, runs the emitter on the GPU from the decoded JPA blocks:
- **BEM1 (emitter):** volume (cube, sphere, cylinder, torus, point, circle, line) with size, sweep and min radius. Rate, or fixed-interval division counts, per frame. Burst vs. continuous emission, start frame and lifetime ± random. Omni/axis/direction/random initial velocity with spread. Per-frame air resistance, integrated in closed form.
- **FLD1 (fields):** gravity and air as acceleration or constant velocity, random as per-particle drift. Other field types are listed as notes in the .fx header.
- **BSP1 (shape):** billboard, Y-billboard or velocity-aligned quads (Direction/Line) using the JPA 50-unit base quad × base size. **Stripe / StripeCross** are ribbons, as `JPADrawExecStripe(Cross)` draws them: one triangle strip (two crossed strips for StripeCross) through every live particle in creation order, width = 25 × base size, u 0 → 1 across, v 0 (newest) → 1 (oldest) along. The carrier holds 8 vertices per segment between consecutively created particles; a segment is drawn while both its particles live. Prm/env colors, with their color-animation tables baked into a small `*_colorramp.dds`. The TEV color combine for `colorInSelect`, blend factors, Z mode and the alpha test.
- **ESP1:** alpha and scale in/out timing, and rotation (angle, speed, random).
- **Particle textures** carry exactly the mip levels the game stores (`P_msm_ami1`: 3, `P_ms_funmsk1_ia`: 1). GX never samples past a texture's last stored level, while a chain generated down to 1×1 washed the fountain's noise and mask out to grey whenever the jet was small on screen.
- **Emitter rotation (BEM1):** whole degrees, as the game reads it (`JPAGetXYZRotateMtx(mRot.x * 182, ...)`, 182 = 65536/360). The fountain's -61° turns its jet up into an arc. Older versions read it as a fraction of a half-turn (-0.33°), so the jet shot out flat.
- **Fields** (gravity etc.) act in the emitter's global frame (`JPAGravityField::set`: `mGlobalRotation`), not turned by the emitter's own rotation, so the fountain's gravity still points down.
- **Particle rotation (ESP1):** as `JPADraw::initParticle` builds it in s16 angle units: angle = rotateAngle × π + random(−1..1) × randomAngle × 2π, speed = rotateSpeed × π × (1 + randomSpeed × random(0..1)) per frame, spin direction + with the probability at 0x62. Older versions doubled the angle and speed (× 2π) and swapped the random-speed and random-angle fields. That put the fountain's crossed ribbons 90° apart instead of 45°, so it showed a wide sheet where the game shows a narrow column.
- **Stripe frame:** seeded with the emitter's Y axis at spawn and carried along each particle's path, as the game carries `params->unk0` from frame to frame, so a falling jet doesn't flip its ribbon. Checked against a frame-by-frame recomputation in the game's way: ≤ 1.4e-5 MMD units.
- **ETX1:** the second texture as a mask (TEV stage 1: colour × mask colour, alpha × mask alpha, on unscrolled coordinates). Indirect distortion is noted, not emulated.
- **PMX material texture:** MMD draws one texture per material, so when an effect has a mask the PMX material gets `tex/<name>_masked.dds` = main texture × mask (the main texture through its texture matrix at time 0). The .fx still samples the two textures separately.
- **KFA1 (emitter key animation):** VolumeSize, VolumeSweep, VolumeMinRad, LifeTime, InitialVelOmni, InitialVelAxis, InitialVelDir and Spread keys are Hermite curves on the emitter clock; each particle takes the value at the frame it spawned (looped when the key track loops), in the .fx and in the bake alike. Rate, Moment and Scale keys are noted, not emulated.
- **Texture matrix (BSP1):** `JPADrawExecSetTexMtx`: uv' = T/2 + S·(uv − T/2 − (static translation + incTrans × tick)), with the static scale S (e.g. 0.69 × 1.52 on the fountain). The tick is each particle's age, or the emitter clock for stripes. The mask/second texture doesn't scroll. Scroll rotation is noted, not emulated.

| effect | what it is | particles |
|---|---|---|
| democannon_a | smoke ring burst, 30 puffs at fixed intervals on a circle | 30 |
| democannon_b | spark streaks (DirectionCross) with a color ramp | 40 |
| democannon_c | muzzle glow flash (DirBillboard) with a color ramp | 12 |
| democannon_d | lingering smoke, 0.1/frame for 240 frames | 25 |
| democannon_e | single directional glow with a color ramp | 1 |
| ms_pinna_funsui | Pinna fountain water jet (continuous; StripeCross: two crossed ribbons along the jet's arc, noise texture × the dome-shaped mask) | 21 |

**Using them:** load the PMX and move or rotate the `emitter` bone. The demo-cannon effects are offset from their attach point the same way as in game. To follow the cannon, set `emitter`'s **outside parent** to democannon's `nullA`/`nullB`/`nullC`. Effect parameters (MMEffect): `Start frame`, `Loop length` (bursts replay every N frames; 0 = once), `Speed`, `Size`. Time follows the MMD timeline at 30 game frames per second.

### Placed effects (`tools/jpaplace.py`)
- **Water sprays:** each Pinna fountain lands on a `MapObjWaterSpray` ("WaterSprayCylinder", `汎用水しぶき（シリンダー）`), the splash where the arc comes down. jpaplace places them with `ms_shib_cyl1.jpa` (other spray models use `ms_shib_cub1.jpa`) as `effects/ms_shib_cyl1/ms_shib_cyl1_<k>.*`, with the settings the object reads from the end of its scene.bin data (`TMapObjWaterSpray::load` / `initMapObj`): emit rate 50 → 0.5 per frame (`setRate`), particle scale 300 → ×3 (`setGlobalParticleScale`), object scale on positions (`setGlobalScale`; 1.2 on spray 1), and global PRM colour (255, 255, 255, alpha 150). The landing points confirm the fountains' physics: fountain 0's arc comes down at x ≈ -3149, z ≈ -624, and spray 0 stands at (-3112, 702, -691); fountain 1's at (-1616, -776), with spray 1 at (-1546, 700, -697).

scene.bin places the Pinna fountain three times (`EffectPinnaFunsui`; `EffectBiancoFunsui` → `ms_bia_funsui.jpa` works the same way). `jpaplace.py` writes one set of files per placement, with its position, rotation and scale built in, so each one loads in the right spot on its own:

| placement | game position | rotation (Y) | scale | files in `effects/ms_pinna_funsui/` |
|---|---|---|---|---|
| ピンナ噴水エフェクト 0 | (-3149.4, 110, -2854.57) | 0° | 1 | `ms_pinna_funsui_0.pmx` / `.fx` / `.emd`, `ms_pinna_funsui_0_baked.pmx` + `_baked.vmd` + `_baked_morph.vmd` |
| ピンナ噴水エフェクト 1 | (-2118.39, 110, -2949.06) | 13° | 1 | `ms_pinna_funsui_1…` (same set) |
| ピンナ噴水エフェクト 2 | (-1440, 100, -3560) | 41° | 1 | `ms_pinna_funsui_2…` (same set) |

- The `emitter` bone rests at the placement's position. The rotation (degrees, Rz·Ry·Rx as `MsMtxSetXYZRPH`) and the scale act inside the emitter, about that bone. Moving or turning `emitter` still moves the effect from there. For the baked version, the particle bones rest there too, so their VMD keys stay relative to it.
- **Scale:** the game builds the fountain's matrix from position and rotation only (`TEffectPinnaFunsui::emitEffect`), so in game the scale does nothing. jpaplace applies it anyway: positions and velocities × scale, particle size × the cube root of its product. `--no-scale` (batch: `--jpa-place-no-scale`) follows the game. The stock scene.bin has (1, 1, 1) on all three, so both give the same result here.
- `scene.pmx` and the scene morph files link each placement to its own file, and `delfino_plaza.pmm` loads the three at the origin, since the placement is already in them.
- Checked: each placed bake read back from its PMX + VMDs equals the unplaced bake moved by the placement (≤ 1e-4 MMD units at coordinates around 400, i.e. float precision; UVs and segment visibility identical). A test placement with rotation 90° and scale 2 moves every particle centre exactly (6.8e-14) and doubles the sizes. All 8 fountain shaders compile.

### Baked particles for plain MMD (`jpa2pmx.py --bake`)
`--bake` writes three more files next to each effect's normal PMX/.fx. They play the same particles in plain MikuMikuDance, no MME needed:

| file | what it holds |
|---|---|
| `<name>_baked.pmx` | one bone `p###` per particle (child of `emitter`) carrying **crossed quads**: 3 for billboards, 2 for Y-billboards and for velocity-stretched shapes (Direction/Line), which the bone turns onto the particle's velocity. One material per particle. The quads rest collapsed at the bone and get their size from morphs, so a dead particle is simply size 0. **Stripes:** the ribbon(s) instead. Each segment is a material `s###` whose two ends are skinned to the bones of the two particles; the bones carry the stripe frame (width axis, direction), `p###_size` the width, the UV morph `p###_v` the particle's place along the ribbon, and the material morph `s###_hide` hides a segment unless both its particles live. |
| `<name>_baked.vmd` | bone keys: each particle's position (and direction for stretched shapes) |
| `<name>_baked_morph.vmd` | morph keys: per-particle size `p###_size` (or `p###_sx` / `p###_sy` when X and Y scale differently), per-particle fade `p###_fade` (material morph: alpha × (1 − weight)), and the texture scroll as UV morphs: `p###_su` / `p###_sv` per particle, keyed by its own age (one full tile at weight 1, so the wrapping sampler repeats it), or one texture-wide pair `uv_scroll_u` / `uv_scroll_v` by timeline frame when per-particle morphs would pass MMD's 255 |

- **How it's made:** the emitter is simulated ahead of time with the vertex shader's own math, ported 1:1 with the same per-particle random numbers, once per MMD frame (30 game frames per second, MMD frame 0 = effect frame 0). Keys that linear interpolation already reproduces are dropped. Reading the files back and evaluating them like MMD matches the simulation within 0.00002 MMD units on every corner, every particle, every frame.
- **Length:** one cycle for burst effects, 300 frames (10 s) for continuous ones; `--bake-frames N` changes it.
- **Using it:** load `<name>_baked.pmx`, then both VMDs onto it. Move the `emitter` bone to place it, as with the MME version.
- **With MME:** `<name>_baked.emd` applies the same `<name>.fx`, which draws one camera-facing quad per particle and ignores the baked bones and morphs (the other crossed quads are skipped). Leave the effect's Start frame / Speed at 0 / 1 and it stays in step with the VMDs.
- **Without MME, by design:** quads face fixed directions (crossed) rather than the camera; particle spin isn't baked; additive blending becomes normal alpha blending; colour uses the first colour of the colour ramp (the ramp's alpha is in the fade keys); the mask is baked into the `_masked.dds` texture, so a masked effect's texture doesn't scroll (the mask would slide with it). These are printed as notes.
- **MMD morph limit:** MMD lists at most 255 morphs. If particles × morphs per particle would exceed it, the fade morphs are left out first, and the tool says which `--max-particles` fits.
- **`effects/ms_pinna_funsui` is built from the game's .jpa** (StripeCross through 21 particles, continuous): the PMX/.fx plus `ms_pinna_funsui_baked.pmx` (two crossed ribbons, 21 segments), `_baked.vmd` (bone keys) and `_baked_morph.vmd` (21 width, 21 ribbon-v and 21 segment-hide morphs, 63 in all). It used to show a white blob: the stripe was drawn as 21 separate quads, each with the whole noise texture (`P_msm_ami1`) and no mask. Now it is the game's ribbon with `P_msm_ami1` × `P_ms_funmsk1_ia`. Ribbon check: every visible ribbon vertex read back from the files against the .fx's stripe math re-derived in game space, ≤ 3e-5 MMD units, v exact, segment visibility identical, at 6 frames. Its KFA1 track animates InitialVelDir 118 → 116 → 118 over a 30-frame loop, so the jets rise and fall; that is now emulated instead of averaged. Checked: the key curve against `j3danim.hermite` (3e-14) and the generated HLSL run as Python (identical); every quad corner of the bake read back from the files against the simulation (≤ 3e-5 MMD units, 300 frames); every vertex UV against corner × tiling + increment × age, mod 1 (exact). The other five effects aren't baked yet (no .jpa sources in the package); `build_all.sh` now bakes every effect it converts.
- **Scale:** the fountain's three scene.bin placements are scale (1, 1, 1), and the game ignores the placement scale anyway: `TEffectPinnaFunsui::emitEffect` builds the effect matrix from position and rotation only (`MsMtxSetXYZRPH`) and never calls `setGlobalScale`. So there is no scale to put in a morph.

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
- **Many game textures ship with few mip levels:** in map.bmd most have 1 or 2 (e.g. `A_billyane_25n` 1, `A_objA09` 2, `A_tamatekari06` 5), which is what tools that copy the game data show (e.g. BrawlBox on a converted .brres). Every DDS here still has a complete chain down to 1×1.
- **Generated levels weight colour by alpha.** CMPR/DXT1 store transparent texels as black, and a plain box filter mixed that black into the visible texels: cut-out edges (curtains, fences, icons, palm leaves) came out up to ~85/255 darker in the smaller levels, i.e. dark outlines at a distance. The filter now averages colour only over visible texels, while alpha is still averaged normally. All DDS files in this package were rebuilt (46 of 85 changed; opaque textures are unaffected).
- **`tools/ddsmips.py FILE_OR_FOLDER`** fixes DDS files converted with the earlier filter, without the source models. It recognises which levels the game shipped (checked against map.bmd: right for all 31 textures), keeps them byte for byte, and regenerates only the generated ones. The result is byte-identical to a fresh conversion. `--dry-run` only reports.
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

Included in bti_pmx/: flagmonte, flagredsun and flagwhite (flags with wave), and wave (the game's sea sparkle, below).

### The sea sparkle (`tools/wave2pmx.py`, `bti_pmx/wave/`)
The game doesn't put `wave.bti` on a model. `TMapObjWave` (doldecomp/sms, `src/MoveBG/MapObjWave.cpp`) draws it every frame on a grid around Mario, and `wave.fx` does exactly that on the MMD timeline:
- **Grid:** 5200 × 5200 game units in 200-unit cells (26 × 27 vertices). It moves with the model's `center` bone: moving, raising or rotating `center` moves the whole sea surface (grid, waves and texture), and without MME the flat grid follows it too. Mario isn't in MMD; set *Follow camera* = 1 to slide the grid under the camera the way the game slides it under Mario (the waves and texture stay put in `center`'s space).
- **Height:** y = A·sin(0.02·x/6.28318 + p₁) + B·sin(0.03·z/6.28318 + p₂), with p₁ += 0.02 and p₂ += 0.03 per frame. A/B is 30/25 for Delfino Plaza and the default case; `--stage N` picks another stage's values from `TMapObjWave::load`.
- **Texture:** two layers of `wave.bti`: uv₀ = (0.0012x + s₀, 0.0012z) and uv₁ = (0.0012x, 0.0015z + s₁), with s₀ and s₁ += 0.0015 per frame.
- **TEV:** colour = 2 × vertex colour (200, 200, 255), which is white. Alpha = 2 × tex(uv₁).a × tex(uv₀).a × vertex alpha, and the vertex alpha fades square-wise to 0 at the grid's edge.
- **Blend and alpha test:** source × source alpha + destination × source colour (additive). The alpha test keeps alpha ≥ 0x55 **or** ≤ 0x23, so mid alphas are cut, which draws the foam outlines. Depth test on, no depth write, no culling.
- **Without MME:** a flat grid.
- **In the project:** `delfino_plaza.pmm` loads it after the stage.

The package's wave was built from the earlier `wave.dds`. With `wave.bti`: `python tools/wave2pmx.py wave.bti <package>/bti_pmx`. `build_all.sh` and `batch_bmd2mmd.py` (`--wave-stage`) route `wave.bti` here.

### Flags at their scene size (`tools/flags2pmx.py`)
The flag placements in scene.bin carry scales like 1×8×2, but the game doesn't scale a flag model. From the decompiled `TMapObjFlag::init` (doldecomp/sms, `src/MoveBG/MapObjFlag.cpp`), it builds each flag's cloth grid from the scale (scale X is unused):
- **Size:** width 100 × scale.z game units along the flag's local Z from the pole, in columns 50 units wide; height 100 × scale.y along local Y, in rows 100 units tall. The top row sits one row below the full height, as in the game.
- **Flutter:** each vertex moves sideways by 20 × scale.z × (column / columns) × sin(phase − column × 125/scale.z + row × 130/scale.y) degrees; the phase starts at random and advances 4° per game frame.
- **Look:** unlit (texture colour only), no blending, alpha test (alpha > 0), double sided.

`flags2pmx.py scene.bin <package>` writes one PMX per distinct texture and size into `bti_pmx/`, with the exact grid and an `.fx` that runs the game's flutter on the MMD timeline (Flutter speed, Start phase and Amplitude sliders):

| model | texture, scale y × z | grid | size (MMD units) | placements |
|---|---|---|---|---|
| flagwhite_8x2 | flagWhite, 8 × 2 | 4 × 8 | 18.75 × 87.5 | 4 |
| flagmonte_8x2 | flagMonte, 8 × 2 | 4 × 8 | 18.75 × 87.5 | 3 |
| flagredsun_4p3x7 | flagRedsun, 4.3 × 7 | 14 × 4 | 81.25 × 40.3 | 1 |
| flagredsun_3p8x6 | flagRedsun, 3.8 × 6 | 12 × 3 | 68.75 × 31.7 | 1 |

**Placed flags:** next to each size's PMX (at the origin), `flags2pmx` writes one PMX per placement with its scene.bin **position and rotation** built in, as `TMapObjFlag` places it (`MsMtxSetXYZRPH`: world = pos + R(rot) × local): `flagwhite_0.pmx` … `flagwhite_3.pmx`, `flagmonte_0…2.pmx`, `flagredsun_0.pmx`, `flagredsun_1.pmx`, each with its own `.fx` (own start phase, as the game starts each flag at a random phase). The flutter moves along the vertex normal, which is the flag's rotated local X, so the same effect works placed or not. `scene2pmx` links each flag placement to its placed PMX (`converted_model`), and `scene2pmm` loads it at the origin, unrotated, scale 1. Checked against the game's transform, every grid corner of all 9 flags in the PMM lands within 0.0001 MMD units. Without MME the flags show flat. `build_all.sh` runs this before `scene2pmx`. The unsized `bti_pmx/flagwhite` etc. from bti2pmx stay for free use.

## Rebuilding everything
`sh tools/build_all.sh <folder with the game files> <outdir>` regenerates every model, texture, shader, .emd and the scene rig in one go. Files are matched by name (map.bmd, sky.bmt, sea.btk, scene.bin ...).

## Re-running
To convert a whole folder of `.bmd` files (recursively), keeping the BMD normals and checking each written PMX against its source:
```
python tools/batch_bmd2mmd.py <input folder> <outdir> [--scale 0.05] [--tex dds|png] [--no-anim] [--no-bti] [--no-jpa] [--no-jpa-bake] [--no-ddsmips] [--no-flags] [--no-sun] [--no-sun-scale-morph] [--no-pmm] [--sun-model FILE] [--sun-texture FILE] [--pmm-name NAME] [--validate] [-v]
```
A same-named `.bmt` / `.btk` next to a model is applied automatically. A `scene.bin` is converted too: it is looked for in the input folder, then up to 4 folders above it (in the game's layout it sits above the model folders), or give it with `--scene path/to/scene.bin`; `--no-scene` skips it. Failures don't stop the batch; see `batch_log.txt`.

One model at a time:
```
python tools/bmd2mmd.py some_model.bmd outdir --name name [--scale 0.05] [--bmt some_model.bmt] [--btk anim.btk ...] [--btk-mode shader|uvmorph] [--brk anim.brk ...] [--tex dds|png]
       [--billboard JOINT=MODE ...] [--hide-morph NAME=JOINT[,JOINT...] | --no-hide-morphs] [--normalize-normals] [--smooth-angle DEG] [--mmd-unlit auto|all|none] [--sky|--no-sky]
python tools/bti2png.py *.bti -o outdir [--format dds|png]   (DDS by default)
python tools/sun2pmx.py scene.bin package_dir [--texture sun.bti] [--sun-dir DIR | --sun-model model.bmd] [--sunset]
python tools/scene2pmm.py scene.bin package_dir out.pmm [--root WINPATH]
python tools/jpa2pmx.py effect.jpa -o outdir [--bake [--bake-frames N]]
python tools/tex2dds.py <files or folders> -o <outdir> [--palette file.plt0] [--png]
python tools/jpaplace.py scene.bin <folder with the .jpa files> <outdir> [--bake [--bake-frames N]] [--no-scale]
python tools/bck2vmd.py model.bmd anim.bck out.vmd
python tools/batch_anim2vmd.py <folder with .bmd/.bck/.btk> <outdir> [--with-pmx]   (all .bck and .btk to VMD)
python tools/bti2pmx.py flag.bti -o outdir [--mode flag|plane|board] [--width W] [--segments N] [--bones N] [--no-wave] [--blend ...]
python tools/flags2pmx.py scene.bin <package> [--bti DIR]
python tools/wave2pmx.py wave.bti <package>/bti_pmx [--stage N]
```
Requires Python 3, numpy and Pillow.

## Every .bmd/.bti texture to DDS (`tools/bmd2dds.py`)
```
python tools/bmd2dds.py                       (run inside a folder: it and its sub folders -> ./dds/)
python tools/bmd2dds.py <folder or files>... [-o <outdir>] [--bti] [--png] [--flat] [--full-mips]
```
- **Mipmaps:** each DDS has exactly the mip levels the texture has in the game (its TEX1/BTI mip count), all decoded as stored, with nothing generated. A texture without mipmaps gives a single-level DDS; `map.bmd`'s `A_tamatekari06` (I4, 5 levels) gives 5. `--full-mips` instead completes the chain down to 1×1 (the game's levels as stored, the rest generated alpha-weighted, as in the models' `tex/`). Checked: every level is byte-identical to the same level of the full-chain file, with no extra bytes.
- **Output:** every texture of every `.bmd`/`.bdl`/`.bmt` → `dds/<sub folders>/<model>/<texture>.dds`, and every standalone `.bti` → `dds/<sub folders>/<name>.dds`. It uses bmd2mmd's writer, so with `--full-mips` the files are byte-identical to the models' own `tex/` (checked on `map.bmd`: 31 of 31).
- `--bti` also saves each model texture as a standalone `.bti` next to its `.dds`: the TEX1 header with its offsets rebased, the palette and every stored mip level. Each one converts back to the same `.dds` (31 of 31).
- `--png` also writes the top level as PNG, and `--flat` drops the sub folders.
- Untextured models (coins, `democannon_mario`) are reported, not counted as errors.
- **In the batch:** its own `[bmd2dds]` step converts every `.bmd`/`.bdl`/`.bmt`/`.bti` → `<outdir>/textures/` with the game's mip levels. `--bmd2dds-bti` and `--bmd2dds-png` also write `.bti`/`.png` copies, `--tex-full-mips` gives full chains, and `--no-bmd2dds` skips it. The `[tex]` step (tex2dds) handles BRRES `.tex0`/`.brres`. `build_all.sh` runs bmd2dds too. The batch's `[ddsmips]` step leaves these files as they are.

## Textures to DDS (`tools/tex2dds.py`)
`tex2dds.py` converts every texture in a container to `.dds`, on its own or as the batch's `[tex]` step:

| input | output |
|---|---|
| `.bmd` `.bdl` `.bmt` | every texture of the TEX1 section → `<out>/<model>/<texture>.dds` (a texture listed twice in TEX1 is written once) |
| `.bti` | `<out>/<name>.dds` |
| `.tex0` (BRRES texture, e.g. exported from BrawlBox) | `<out>/<name>.dds`; C4/C8/C14X2 take the `.plt0` of the same name next to it, or `--palette` |
| `.brres` | every TEX0 inside → `<out>/<archive>/<texture>.dds`, paired with the PLT0 of the same name |

- **Formats:** all GX formats (I4, I8, IA4, IA8, RGB565, RGB5A3, RGBA8, C4, C8, C14X2, CMPR). CMPR stays DXT1 block for block, and the rest become A8R8G8B8. The game's own mip levels are kept as stored, and the rest of the chain is generated alpha-weighted. `--png` also writes the top level as PNG.
- **Headers:** TEX0/PLT0 headers differ between BRRES versions. The reader tries each layout and keeps the one whose name, size, format and data range all fit the file, so an unreadable header fails with a message instead of producing garbage.
- **Checked:** `map.bmd`'s 31 textures come out byte-identical to the ones bmd2mmd writes. Test TEX0/PLT0 files in two header layouts (CMPR with 3 mips, RGB5A3, IA8 with 4 mips, C8 + RGB5A3 palette, C4 + RGB565 palette), alone and inside a `.brres`, match the same data converted as `.bti` byte for byte. These test files were built here; no BrawlBox export has been tried yet.

- **Finding the game's sun (batch):** `model.bmd` counts as the sun when it is in a folder named `sun`, or next to `glow.bmd` or `sun_lensfx.bmd` (a flat folder of game files). Before, a flat folder fell back to the generated stand-in disc, the hard white circle, and the real rays, halo and lens flare were left unplaced.
- **Sun parts in the model step:** when a scene.bin is converted and the game's sun files are found, the model step no longer makes plain copies of `model.bmd`, `glow.bmd` and `sun_lensfx.bmd`. Plain copies just sit at the origin, which is what made the sun look wrong. Their lines point to `sun/sun_model`, `sun/sun_glow` and `sun/sun_lensfx`, which the `[sun]` step builds with the game's placement code (core, rays and halo locked to the sun on screen, flare rings along the sun–screen-centre line, the SunModelScale morph) and `scene.pmm` loads after `sun/sun.pmx`, with its stand-in disc off. `--sun-parts-as-models` makes the plain copies as well. Without a scene.bin (or with `--no-sun`) they are converted as ordinary models, as before.
- **sun.pmx on its own:** its stand-in disc is automatic (`Generated disc` = -1). It draws while neither `sun_model.pmx` nor `sun_glow.pmx` is loaded, so `sun.pmx` alone shows a sun, and hides once the game's own sun models are loaded. 0 forces it off, 1 on. `sun.pmx` needs MMEffect, and the sun sits in the scene.bin sun's direction (high in the sky), so look up to see it.

## Changing the units of converted files (rescale_mmd.py)

The default scale is 0.05 (it was 0.125). Rerunning `batch_bmd2mmd.py` on the game files rebuilds everything at the new size. For files you converted earlier and don't want to rebuild:

```
python tools/rescale_mmd.py <files or folders> --from 0.125 --to 0.05
```

It scales PMX lengths (vertices, SDEF, bones and tails, vertex/bone/impulse morphs, rigid bodies, joints), VMD bone translations and camera distances, the bone rest positions in bmd2mmd's shaders (`M##_Origin`) and jpa2pmx's `UNITS`, in place, keeping a `.bak` copy (`--no-backup` to skip). Rebuild the scene files, flags, wave, sun and placed effects from scene.bin instead; their shaders hold more positions. bti2pmx planes aren't in game units, so leave them out.

