"""jpaplace: the particle effects that scene.bin places (TEffectPinnaFunsui -> ms_pinna_funsui.jpa,
TEffectBiancoFunsui -> ms_bia_funsui.jpa) as one set of files per placement, with the placement's position,
rotation and scale built in:

  <out>/effects/<effect>/<effect>_<k>.pmx / .fx / .emd      MME particle carrier, "emitter" bone at the position
  <out>/effects/<effect>/<effect>_<k>_baked.pmx + _baked.vmd + _baked_morph.vmd   (--bake) the plain-MMD version

k is the number at the end of the placement's name ("ピンナ噴水エフェクト 1" -> ms_pinna_funsui_1).  The rotation
(degrees, Rz Ry Rx as MsMtxSetXYZRPH) and scale act inside the emitter, about the emitter bone, so the files load
at the right spot on their own and the emitter bone still moves/turns the effect from there.  scene2pmx links each
placement to its file and scene2pmm then loads them at the origin.

Water sprays (MapObjWaterSpray "WaterSprayCylinder" -> ms_shib_cyl1.jpa, other models -> ms_shib_cub1.jpa): the
splashes where the Pinna fountains land; their scene.bin data also gives the emit rate, particle scale and colour
(TMapObjWaterSpray::load / initMapObj: setRate, setGlobalScale(object scale), setGlobalParticleScale, global PRM
colour and alpha), and they get all of them.

Scale: the fountains build the effect matrix from position and rotation only (TEffectPinnaFunsui::emitEffect), so
the game never scales them; jpaplace applies the scene.bin scale anyway (positions and velocities x scale, particle
size x the cube root of its product).  --no-scale follows the game.  The stock Delfino scene.bin has (1, 1, 1).

usage: jpaplace.py scene.bin <folder with the .jpa files> <out> [--bake [--bake-frames N]] [--no-scale] [--scale 0.125]
"""
import os, re, sys, struct, argparse
import sms_scene, scene2pmx, jpa2pmx


def water_spray_params(n):
    """TMapObjWaterSpray::load: after the map object's own data, f32 emit rate, f32 scale, u32 r, g, b, a
    (rate > 100: 0.5, else rate / 100; scale -1: 1, else scale / 100). Read from the end of the object's data."""
    p = n.get('payload') or b''
    if len(p) < 24:
        return None
    rate, scl, cr, cg, cb, ca = struct.unpack_from('>ffIIII', p, len(p) - 24)
    if not (0 <= rate < 1e6 and (scl == -1.0 or 0 < scl < 1e5) and max(cr, cg, cb, ca) <= 255):
        return None
    return dict(rate=0.5 if rate > 100 else rate / 100.0, particle_scale=1.0 if scl == -1.0 else scl / 100.0,
                prm_color=(cr, cg, cb, ca))


def effect_placements(scene_path):
    """[(effect name, placed name, desc, pos, rot, scale, extra emitter settings)] for every effect placement"""
    out = []; seen = {}
    for n, _ in sms_scene.walk(sms_scene.load(scene_path)):
        pl = scene2pmx.placement(n)
        if not pl:
            continue
        eff = scene2pmx.effect_of(n['type'], pl.get('model'))
        if not eff:
            continue
        extra = {}
        if n['type'] == 'MapObjWaterSpray':
            extra = water_spray_params(n) or {}
        pname = scene2pmx.effect_placed_name(n['type'], n['desc'], seen.get(eff, 0), model=pl.get('model'))
        seen[eff] = seen.get(eff, 0) + 1
        out.append((eff, pname, n['desc'], pl['pos'], pl['rot'], pl['scale'], extra))
    return out


def find_jpa(eff, dirs):
    """<eff>.jpa (any case, an 8-hex-digit "xxxxxxxx-" prefix allowed) under any of dirs"""
    pat = re.compile(r'^([0-9a-f]{8}-)?%s\.jpa$' % re.escape(eff), re.I)
    for d0 in dirs:
        if d0 and os.path.isfile(d0) and pat.match(os.path.basename(d0)):
            return d0
        if not d0 or not os.path.isdir(d0):
            continue
        for root, ds, fs in os.walk(d0):
            ds.sort()
            hit = next((f for f in sorted(fs) if pat.match(f)), None)
            if hit:
                return os.path.join(root, hit)
    return None


def convert(scene_path, jpa_dirs, out, bake=False, bake_frames=None, apply_scale=True, scale=0.125):
    """-> list of (placed name, status). Effects whose .jpa isn't found are reported, not raised."""
    jpa_dirs = [jpa_dirs] if isinstance(jpa_dirs, str) else list(jpa_dirs)
    res = []
    for eff, pname, desc, pos, rot, sc, extra in effect_placements(scene_path):
        src = find_jpa(eff, jpa_dirs)
        if not src:
            res.append((pname, 'skipped: %s.jpa not found' % eff)); print('%s (%s): %s.jpa not found' % (pname, desc, eff))
            continue
        print('%s (%s): position (%s), rotation (%s), scale (%s)%s%s' % (
            pname, desc, ', '.join('%g' % v for v in pos), ', '.join('%g' % v for v in rot),
            ', '.join('%g' % v for v in sc), '' if apply_scale else ' [scale not applied, as in the game]',
            ''.join(', %s %s' % (k.replace('_', ' '), v) for k, v in extra.items())))
        jpa2pmx.convert(src, os.path.join(out, 'effects'), scale, bake=bake, bake_frames=bake_frames,
                        place=dict(pos=pos, rot=rot, scale=sc, apply_scale=apply_scale, **extra), stem=pname)
        res.append((pname, 'ok'))
    if not res:
        print('%s: no particle-effect placements' % os.path.basename(scene_path))
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('scene'); ap.add_argument('jpa_dir'); ap.add_argument('out')
    ap.add_argument('--bake', action='store_true'); ap.add_argument('--bake-frames', type=int)
    ap.add_argument('--no-scale', action='store_true', help='ignore the scene.bin scale, as the game does')
    ap.add_argument('--scale', type=float, default=0.125)
    a = ap.parse_args()
    convert(a.scene, a.jpa_dir, a.out, a.bake, a.bake_frames, not a.no_scale, a.scale)
