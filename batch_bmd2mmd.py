"""batch_bmd2mmd: convert a game folder (recursively) with every tool of the package, in this order:

  [n/N]     every .bmd -> PMX (bmd2mmd), with its .bmt, .btk (UV morphs + VMD) and .brk (TEV colour animation)
            (the game's sun parts model/glow/sun_lensfx.bmd too: plain PMX here, and placed copies by the [sun] step;
             --no-sun-parts-as-models leaves them to the [sun] step only)
  [anim]    every .bck -> VMD, and every .btk that isn't a model's own -> UV-morph PMX + VMD (batch_anim2vmd / bck2vmd)
  [bmd2dds] every texture of every .bmd/.bdl/.bmt -> <outdir>/textures/<model>/*.dds and every .bti ->
            textures/<name>.dds, with exactly the mip levels it has in the game (bmd2dds; --bmd2dds-bti also saves
            each model texture as a .bti, --bmd2dds-png as a .png; --tex-full-mips: chains down to 1x1)
  [tex]     BRRES .tex0 (+ .plt0) -> textures/<name>.dds, .brres -> textures/<archive>/*.dds (tex2dds)
  [bti]     every .bti -> <outdir>/bti/*.dds (bti2png); flag*.bti also as PMX in bti_pmx/ (bti2pmx); wave.bti ->
            bti_pmx/wave/, the game's sea-sparkle grid with its shader (wave2pmx)
  [jpa]     every .jpa -> <outdir>/effects/<name>/ particle PMX + .fx, and baked PMX + bone VMD + morph/UV VMD (jpa2pmx)
  [ddsmips] DDS files left in <outdir> by older versions get their generated mip levels rebuilt
  per scene.bin: [flags] flags2pmx, [jpaplace] the effects scene.bin places (fountains) with their position/rotation/
                 scale built in -> effects/<effect>/<effect>_<k>.pmx (+ baked), [sun] sun2pmx, [scene] scene2morph/scene2pmx, [pmm] scene2pmm (read back: check_pmm)
  [validate] with --validate: every generated shader compiled with glslang (validate_fx, validate_simple_fx)
Each step has a --no-... switch; library modules (j3d, gxtex, dds, jpa, jpa_bake, btk_morph, j3danim, sms_scene) are used
by these.  Details of the model step:
After the models, ddsmips checks every DDS in <outdir> (--no-ddsmips skips it): textures written by an earlier
version (plain box filter: dark outlines at cut-out edges in the smaller mip levels) get their generated levels
rebuilt alpha-weighted, keeping the game's levels byte for byte; textures converted in this run are already right.

A scene.bin found there (or in a folder above it, or given with --scene) is converted too, after the models:
  flags2pmx  the scene's flags at their scene.bin size -> <outdir>/bti_pmx/<flag>_<y>x<z>/ (textures: the flag .bti
             files found under the input folder, e.g. scene/mapObj/, or flags already in <outdir>/bti_pmx/)
The game's sun models among the inputs (sun/model.bmd, glow.bmd, sun_lensfx.bmd) get a "SunModelScale" morph: the
whole model x the SunModel's scene.bin scale x 0.4 (30 -> 12) at weight 1 (--no-sun-scale-morph: none).
  sun2pmx    the SunModel -> <outdir>/sun/; when the input folder has the game's sun folder (sun/model.bmd, glow.bmd,
             sun_lensfx.bmd + their .btk/.brk), the real sun, lens glow and lens flare -> <outdir>/sun/sun_model,
             sun_glow, sun_lensfx, placed by the game's own code on MMD's camera
  scene2morph  PMX with Translation/Rotation/Scale morphs + VMD, linked to the converted models and flags

usage: python batch_bmd2mmd.py <input folder or .bmd> <outdir> [--scale 0.05] [--tex dds|png]

Output: <outdir>/<sub folders of input>/<model>/<model>.pmx (plus tex/, fx/, .emd).
A <model>.bmt or <model>.btk next to a .bmd is applied automatically. A .btk becomes PMX UV morphs plus
<model>_btk.vmd (add --btk-shader to bake it into the effects instead).

Normals: the BMD's own VTX1 normals are always kept (never renormalised). After each
conversion the written .pmx is read back and compared with normals re-derived from the .bmd.
Geometry that has no normals in the .bmd gets generated smooth normals and is counted
separately: the game stores nothing to be exact to there.
"""
import argparse, contextlib, io, os, re, struct, sys, traceback
import numpy as np
import subprocess, shutil as _shutil
import tex2dds, bmd2dds
import bmd2mmd, j3d, scene2morph, flags2pmx, sun2pmx, ddsmips, jpa2pmx, bti2pmx, scene2pmm, check_pmm, wave2pmx, jpaplace
import batch_anim2vmd

TOOLS = os.path.dirname(os.path.abspath(__file__))


def find_ext(src, ext):
    """files with extension ext below src (or src itself), sorted, as (path, folder relative to src)"""
    if os.path.isfile(src):
        return [(src, '')] if src.lower().endswith(ext) else []
    out = []
    for root, dirs, files in os.walk(src):
        dirs.sort()
        rel = os.path.relpath(root, src)
        out += [(os.path.join(root, f), '' if rel == '.' else rel) for f in sorted(files) if f.lower().endswith(ext)]
    return out


def run_step(log, verbose, tag, label, fn, failed, mismatched):
    """run fn() with its output captured; fn returns (status, bad). One line per step in the console and the log."""
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            status, bad = fn(buf)
        status = re.sub(r'^(ok|OK)\s+', '', status)          # tools that start their own status with "ok"
        if bad:
            mismatched.append(label); status = 'MISMATCH  ' + status
        else:
            status = 'ok  ' + status
    except (Exception, SystemExit) as e:
        failed.append(label); status = 'FAILED  %s: %s' % (type(e).__name__, e)
        buf.write(traceback.format_exc())
    line = '[%s] %s: %s' % (tag, label, status)
    log.write('%s\n%s\n' % (line, buf.getvalue()))
    if verbose:
        say(buf.getvalue())
    say(line)
    return status


def run_tool(script, args, buf):
    """run one of the package's script-style tools (bti2png, validate_*) as a subprocess; its output goes to buf"""
    r = subprocess.run([sys.executable, os.path.join(TOOLS, script)] + list(args), capture_output=True, text=True,
                       encoding='utf-8', errors='replace')
    buf.write(r.stdout + r.stderr)
    if r.returncode != 0:
        raise RuntimeError('%s exited with %d: %s' % (script, r.returncode, (r.stderr or r.stdout).strip()[-300:]))
    return r.stdout

# same per-model options as build_all.sh
PRESETS = {'belldolpic': dict(kalpha_morphs=[0]), 'monumentshine': dict(kalpha_morphs=[0])}
TOLERANCE = 1e-6     # PMX stores float32


def say(text):
    """print that survives consoles which can't show Japanese names"""
    enc = sys.stdout.encoding or 'utf-8'
    print(text.encode(enc, 'replace').decode(enc), flush=True)


def find_models(src, name=None):
    """.bmd files (or, with name='scene.bin', that file) below src, as (path, relative folder)"""
    ext = name or '.bmd'
    if os.path.isfile(src):
        return [(src, '')] if src.lower().endswith(ext) else []
    out = []
    for root, dirs, files in os.walk(src):
        dirs.sort()
        rel = os.path.relpath(root, src)
        out += [(os.path.join(root, f), '' if rel == '.' else rel)
                for f in sorted(files) if (f.lower() == name if name else f.lower().endswith(ext))]
    return out


def find_scene(src, explicit=None, levels=4):
    """scene.bin: the --scene file, else any below src, else in the folders above it (in the game's folder layout it
    sits next to or above the model folders). Returns [(path, relative folder)]."""
    if explicit:
        if not os.path.isfile(explicit):
            sys.exit('--scene file not found: %s' % explicit)
        return [(explicit, '')]
    below = find_models(src, 'scene.bin')
    if below:
        return below
    d = os.path.abspath(src if os.path.isdir(src) else os.path.dirname(src))
    for _ in range(levels):
        hit = next((f for f in os.listdir(d) if f.lower() == 'scene.bin' and os.path.isfile(os.path.join(d, f))), None)
        if hit:
            say('scene.bin found above the input folder: %s' % os.path.join(d, hit))
            return [(os.path.join(d, hit), '')]
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    return []


def companion(path, ext):
    folder = os.path.dirname(path) or '.'
    want = os.path.splitext(os.path.basename(path))[0].lower() + ext
    return next((os.path.join(folder, f) for f in os.listdir(folder) if f.lower() == want), None)


def read_pmx_vertices(path):
    """(positions, normals) as float32, straight from the file's bytes."""
    d = open(path, 'rb').read()
    nadd, bone_size = d[10], d[14]
    o = 17
    for _ in range(4):                       # names and comments
        o += 4 + struct.unpack_from('<i', d, o)[0]
    n, = struct.unpack_from('<i', d, o); o += 4
    pos = np.empty((n, 3), np.float32); nrm = np.empty((n, 3), np.float32)
    for i in range(n):
        pos[i] = np.frombuffer(d, '<f4', 3, o)
        nrm[i] = np.frombuffer(d, '<f4', 3, o + 12)
        o += 32 + 16 * nadd
        deform = d[o]
        o += 1 + (bone_size if deform == 0 else 2 * bone_size + 4) + 4   # + edge scale
    return pos, nrm


def expected_normals(bmd, scale):
    """{(float32 position bytes, VTX1 normal index): [normals the PMX may carry]}"""
    P, N = bmd.vtx[9], bmd.vtx.get(10)
    mirror = np.array([1, 1, -1])
    out, cache = {}, {}
    if N is None:
        return out
    for sh in bmd.shapes:
        cur = [0] * 10
        for pk in sh['packets']:
            for k, m in enumerate(pk['matrices']):
                if m != 0xFFFF:
                    cur[k] = m
            for _, verts in pk['prims']:
                for v in verts:
                    if 10 not in v:
                        continue
                    drw = cur[v.get(0, 0) // 3]
                    if drw not in cache:
                        M = bmd2mmd._vertex_matrix(bmd, drw)[0]
                        cache[drw] = M, np.linalg.inv(M[:3, :3]).T
                    M, NM = cache[drw]
                    n0 = N[v[10]]
                    n = NM @ n0
                    length = np.linalg.norm(n)
                    if length > 0:
                        n = n * (np.linalg.norm(n0) / length)
                    p = (M @ np.r_[P[v[9]], 1.0])[:3] * mirror * scale
                    key = p.astype(np.float32).tobytes(), v[10]
                    out.setdefault(key, []).append((n * mirror).astype(np.float32))
    return out


def check_normals(bmd, V, pmx_path, scale):
    """(game-normal vertices, generated-normal vertices, mismatches, largest difference)"""
    pos, nrm = read_pmx_vertices(pmx_path)
    if len(pos) != len(V['has_n']):
        raise RuntimeError('PMX vertex count does not match the converted geometry')
    want = expected_normals(bmd, scale)
    bad, worst = 0, 0.0
    for i in np.flatnonzero(V['has_n']):
        cands = want.get((pos[i].tobytes(), int(V['nidx'][i])))
        if not cands:
            bad += 1; continue
        diff = float(min(np.abs(c - nrm[i]).max() for c in cands))
        worst = max(worst, diff)
        bad += diff > TOLERANCE
    game = int(V['has_n'].sum())
    return game, len(pos) - game, int(bad), worst


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('input'); ap.add_argument('outdir')
    ap.add_argument('--scale', type=float, default=0.05)
    ap.add_argument('--tex', choices=['dds', 'png'], default='dds')
    ap.add_argument('--smooth-angle', type=float, default=60.0, help='only for geometry without BMD normals')
    ap.add_argument('--scene', metavar='SCENE.BIN', help='scene.bin to convert (default: found in the input folder or up to 4 folders above it)')
    ap.add_argument('--no-scene', action='store_true', help='skip scene.bin')
    ap.add_argument('--scene-merge', action='store_true',
                    help='also join the scene morph chunk files into one scene_morph.pmx/.vmd (all objects in one file)')
    ap.add_argument('--no-scene-linked', action='store_true',
                    help='skip scene_linked_morph.pmx/.vmd (only the ~100 objects that have a converted model, one small file)')
    ap.add_argument('--no-flags', action='store_true', help='skip flags2pmx (flags at their scene.bin size)')
    ap.add_argument('--no-sun', action='store_true', help='skip sun2pmx (the SunModel billboard)')
    ap.add_argument('--no-ddsmips', action='store_true',
                    help='skip the ddsmips pass over the DDS files in <outdir> (rebuilds old-filter mip levels)')
    ap.add_argument('--no-sun-scale-morph', action='store_true',
                    help='no SunModelScale morph on the converted sun models (sun/model.bmd, glow.bmd, sun_lensfx.bmd)')
    ap.add_argument('--sun-texture', metavar='FILE', help='sun sprite art for sun2pmx (.bti/.png/.dds)')
    ap.add_argument('--sun-model', metavar='MODEL.BMD',
                    help='the game\'s sun/model.bmd for the exact sun size (default: sun/model.bmd under the input, if any)')
    ap.add_argument('--btk-shader', action='store_true', help='bake .btk into the shaders instead of UV morphs + VMD')
    ap.add_argument('--btk-loops', type=int, default=1, help='times the .btk animation repeats in its VMD')
    ap.add_argument('--no-anim', action='store_true', help='skip .bck/.btk animations (batch_anim2vmd)')
    ap.add_argument('--anim-with-pmx', action='store_true', help='.bck: also write the matching PMX with scale morphs')
    ap.add_argument('--no-bti', action='store_true', help='skip standalone .bti textures (bti2png, bti2pmx)')
    ap.add_argument('--no-sun-parts-as-models', action='store_true',
                    help='don\'t convert the game\'s sun parts (model/glow/sun_lensfx.bmd) as plain models in the model '
                         'step; only the [sun] step\'s placed versions in sun/ (default: both)')
    ap.add_argument('--sun-parts-as-models', action='store_true', help=argparse.SUPPRESS)   # the default now; kept for old command lines
    ap.add_argument('--no-tex', action='store_true',
                    help='skip [tex]: the textures of every .bmd/.bdl/.bmt/.tex0/.brres as .dds in <outdir>/textures (tex2dds)')
    ap.add_argument('--bmd2dds-bti', action='store_true',
                    help='[bmd2dds]: also save each model texture as a standalone .bti next to its .dds')
    ap.add_argument('--bmd2dds-png', action='store_true', help='[bmd2dds]: also save each texture as a .png')
    ap.add_argument('--no-bmd2dds', dest='no_tex', action='store_true', help='skip [bmd2dds] and [tex] (same as --no-tex)')
    ap.add_argument('--tex-full-mips', action='store_true',
                    help='[tex]: complete each DDS mip chain down to 1x1 (default: exactly the game\'s own mip levels)')
    ap.add_argument('--no-jpa', action='store_true', help='skip .jpa particle effects (jpa2pmx)')
    ap.add_argument('--no-jpa-place', action='store_true',
                    help='skip jpaplace (one placed copy of each effect per scene.bin placement)')
    ap.add_argument('--jpa-place-no-scale', action='store_true',
                    help='jpaplace: ignore the placement scale, as the game does')
    ap.add_argument('--wave-stage', type=int, default=None,
                    help='SMS stage number for wave.bti\'s wave heights (TMapObjWave::load; default 30/25)')
    ap.add_argument('--no-jpa-bake', action='store_true', help='.jpa: no baked PMX + VMDs, only the MME particle carrier')
    ap.add_argument('--bake-frames', type=int, default=None, help='.jpa bake length (default: one cycle / 300 frames)')
    ap.add_argument('--max-particles', type=int, default=1024)
    ap.add_argument('--no-pmm', action='store_true', help='skip the MMD project (scene2pmm)')
    ap.add_argument('--pmm-name', help='file name of the MMD project (default scene.pmm, next to scene/)')
    ap.add_argument('--pmm-root', help='Windows folder of the output, for absolute model paths in the PMM')
    ap.add_argument('--validate', action='store_true', help='compile every generated shader with glslangValidator')
    ap.add_argument('-v', '--verbose', action='store_true', help='show the full converter output')
    a = ap.parse_args()

    models = find_models(a.input)
    scenes = [] if a.no_scene else find_scene(a.input, a.scene)
    # the game's sun models (sun/model.bmd, glow.bmd, sun_lensfx.bmd) get the SunModelScale morph: the SunModel's
    # scene.bin scale x 0.4 (TSunModel::load), like sun2pmx's placed copies
    sun_scale, sun_parts = None, set()
    if scenes:
        sun_scale = tuple(np.array(sun2pmx.find_sun(scenes[0][0])[2], float) * sun2pmx.GAME_SCALE_FACTOR)
        for path_, _ in models:
            if os.path.abspath(path_) in sun_parts:
                continue
            found = sun2pmx.find_part_files(os.path.dirname(path_))
            if 'sun_model' in found:                  # a folder holding the game's sun model
                sun_parts |= {os.path.abspath(v[0]) for v in found.values()}
    if not models and not scenes and not any(find_ext(a.input, e) for e in ('.jpa', '.bti', '.bck', '.btk')):
        sys.exit('no .bmd, .bck, .btk, .bti, .jpa or scene.bin files found in %s' % a.input)
    os.makedirs(a.outdir, exist_ok=True)
    log_path = os.path.join(a.outdir, 'batch_log.txt')
    failed, mismatched = [], []
    n_steps = 0
    with open(log_path, 'w', encoding='utf-8') as log:
        # the game's sun parts are converted here like any model (model/model.pmx, glow/glow.pmx,
        # sun_lensfx/sun_lensfx.pmx, at the origin) and again by the [sun] step into sun/sun_model, sun_glow,
        # sun_lensfx with the game's placement code; --no-sun-parts-as-models leaves them to the [sun] step only
        sun_by_step = {} if (a.no_sun or not a.no_sun_parts_as_models or not scenes) else {
            os.path.abspath(v[0]): k for p_, _ in models for k, v in sun2pmx.find_part_files(os.path.dirname(p_)).items()
            if os.path.abspath(v[0]) in sun_parts}
        sun_step_dirs = set() if (a.no_sun or not scenes) else {
            os.path.normcase(os.path.abspath(os.path.join(a.outdir, 'sun', d_))) for d_ in ('sun_model', 'sun_glow', 'sun_lensfx')}
        for i, (path, rel) in enumerate(models, 1):
            name = os.path.splitext(os.path.basename(path))[0]
            label = os.path.join(rel, name)
            out = os.path.join(a.outdir, rel, name)
            if os.path.normcase(os.path.abspath(out)) in sun_step_dirs:
                # sun/sun_lensfx.bmd would land in sun/sun_lensfx/, where the [sun] step writes its placed copy
                out = os.path.join(a.outdir, rel, 'plain', name); label = os.path.join(rel, 'plain', name)
            if os.path.abspath(path) in sun_by_step:
                part = sun_by_step[os.path.abspath(path)]
                line = '[%d/%d] %s: ok  the game\'s sun part -> sun/%s/%s.pmx by the [sun] step (placed like the game; ' \
                       'without --no-sun-parts-as-models it is also converted here)' % (i, len(models), label, part, part)
                log.write(line + '\n\n'); say(line)
                continue
            buf = io.StringIO()
            try:
                bmt, btk, brk = companion(path, '.bmt'), companion(path, '.btk'), companion(path, '.brk')
                with contextlib.redirect_stdout(buf):
                    _, _, V = bmd2mmd.convert(
                        path, out, a.scale, name, bmt=bmt, btks=[btk] if btk else [], tex_format=a.tex,
                        brks=[brk] if brk else [],
                        smooth_angle=a.smooth_angle, normalize_normals=False,
                        btk_mode='shader' if a.btk_shader else 'uvmorph', btk_loops=a.btk_loops,
                        model_scale_morphs=[dict(name='SunModelScale', name_en='SunModel scale x0.4', factors=sun_scale)]
                        if os.path.abspath(path) in sun_parts and not a.no_sun_scale_morph else (), **PRESETS.get(name.lower(), {}))
                # a fresh parse, so the check does not share state with the conversion
                bmd = j3d.BMD(path)
                game, generated, bad, worst = check_normals(bmd, V, os.path.join(out, name + '.pmx'), a.scale)
                if bad:
                    mismatched.append(label)
                verdict = 'MISMATCH (%d vertices)' % bad if bad else (
                    'ok' if game else 'NO NORMALS IN THIS BMD (all normals generated)')
                status = '%s  game normals %d, generated %d, max diff %.1e' % (verdict, game, generated, worst)
                if os.path.abspath(path) in sun_parts and not a.no_sun_scale_morph:
                    status += '  | morph SunModelScale x%s' % '/'.join('%g' % x for x in sun_scale)
                btk_line = next((l.strip() for l in buf.getvalue().splitlines() if 'BTK ->' in l), None)
                if btk_line:
                    status += '  | ' + btk_line
                    if 'MISMATCH' in btk_line:
                        mismatched.append(label)
                if bmd.vtx_formats.get(10, (0,))[0] != 0:
                    status += '  WARNING: NBT normal format, which j3d.py does not decode properly'
                    mismatched.append(label)
            except (Exception, SystemExit) as e:
                failed.append(label)
                status = 'FAILED  %s: %s' % (type(e).__name__, e)
                buf.write(traceback.format_exc())
            line = '[%d/%d] %s: %s' % (i, len(models), label, status)
            log.write('%s\n%s\n' % (line, buf.getvalue()))
            if a.verbose:
                say(buf.getvalue())
            say(line)
        # ---- [anim] J3D animations (batch_anim2vmd): every .bck, and every .btk that isn't a model's own companion
        if not a.no_anim:
            found = batch_anim2vmd.scan(a.input)
            idx = batch_anim2vmd.model_index(found['.bmd'])
            used_btk = {os.path.abspath(companion(p_, '.btk')) for p_, _ in models if companion(p_, '.btk')}
            anims = [(p_, r_, 'bck') for p_, r_ in found['.bck']] + \
                    [(p_, r_, 'btk') for p_, r_ in found['.btk'] if os.path.abspath(p_) not in used_btk]
            for path_, rel_, kind in anims:
                def do(buf, path_=path_, rel_=rel_, kind=kind):
                    ms = batch_anim2vmd.pick_models(path_, idx)
                    if kind == 'bck':
                        return batch_anim2vmd.convert_bck(path_, ms, a.outdir, rel_, a.scale, a.anim_with_pmx, buf), False
                    st, bad = batch_anim2vmd.convert_btk(path_, ms, a.outdir, rel_, a.scale, a.btk_loops, 1e-4, buf)
                    return st, bad
                run_step(log, a.verbose, 'anim', os.path.join(rel_, os.path.basename(path_)), do, failed, mismatched)
                n_steps += 1
        # ---- [bmd2dds] every texture of every .bmd/.bdl/.bmt and .bti -> <outdir>/textures/ (bmd2dds);
        #      [tex] BRRES .tex0/.brres (tex2dds). Exactly the game's mip levels unless --tex-full-mips.
        if not a.no_tex:
            tex_out = os.path.join(a.outdir, 'textures')
            for ext_ in ('.bmd', '.bdl', '.bmt', '.bti', '.tex0', '.brres'):
                for path_, rel_ in find_ext(a.input, ext_):
                    def do(buf, path_=path_, rel_=rel_, ext_=ext_):
                        od_ = os.path.join(tex_out, rel_)
                        if ext_ == '.bti':
                            res = bmd2dds.convert_bti(path_, od_, a.bmd2dds_png, a.tex_full_mips)
                        elif ext_ in bmd2dds.MODEL_EXTS:
                            res = bmd2dds.convert_model(path_, od_, a.bmd2dds_bti, a.bmd2dds_png, a.tex_full_mips)
                        else:
                            res = tex2dds.convert_file(path_, od_, None, False, lambda m: buf.write(m + '\n'),
                                                       game_mips_only=not a.tex_full_mips)
                        for p_, st_ in res:
                            buf.write('  %s  %s\n' % (os.path.relpath(p_, a.outdir), st_))
                        if not res:
                            return 'no textures (untextured model)', False
                        where = os.path.relpath(os.path.dirname(res[0][0]), a.outdir)
                        return '%d texture(s) -> %s' % (len(res), where), False
                    run_step(log, a.verbose, 'bmd2dds' if ext_ in bmd2dds.MODEL_EXTS + ('.bti',) else 'tex',
                             os.path.join(rel_, os.path.basename(path_)), do, failed, mismatched)
                    n_steps += 1
        # ---- [bti] standalone textures: DDS (bti2png) in <outdir>/bti; flags and wave also as PMX (bti2pmx), as build_all.sh
        if not a.no_bti:
            for path_, rel_ in find_ext(a.input, '.bti'):
                stem = re.sub(r'^[0-9a-f]{8}-', '', os.path.splitext(os.path.basename(path_))[0])
                def do(buf, path_=path_, stem=stem):
                    tmp = os.path.join(a.outdir, '_bti_tmp'); os.makedirs(tmp, exist_ok=True)
                    src = os.path.join(tmp, stem + '.bti'); _shutil.copy(path_, src)
                    try:
                        run_tool('bti2png.py', [src, '-o', os.path.join(a.outdir, 'bti')], buf)
                        made = 'bti/%s.dds' % stem
                        if stem.lower().startswith('flag'):
                            bti2pmx.build(src, os.path.join(a.outdir, 'bti_pmx'), 'flag', None, 16, 6, True, 'auto', a.tex)
                            made += ', bti_pmx/%s (flag)' % stem.lower()
                        elif stem.lower() == 'wave':          # the game's sea sparkle (TMapObjWave)
                            wave2pmx.convert(src, os.path.join(a.outdir, 'bti_pmx'), a.wave_stage, a.scale)
                            made += ', bti_pmx/wave (TMapObjWave grid + shader)'
                    finally:
                        _shutil.rmtree(tmp, ignore_errors=True)
                    return made, False
                run_step(log, a.verbose, 'bti', os.path.join(rel_, os.path.basename(path_)), do, failed, mismatched)
                n_steps += 1
        # ---- [jpa] particle effects (jpa2pmx): PMX + .fx, and with the bake PMX + bone VMD + morph/UV-morph VMD
        if not a.no_jpa:
            for path_, rel_ in find_ext(a.input, '.jpa'):
                def do(buf, path_=path_):
                    r_ = jpa2pmx.convert(path_, os.path.join(a.outdir, 'effects'), a.scale, a.max_particles,
                                         not a.no_jpa_bake, a.bake_frames)
                    d_, baked = r_ if isinstance(r_, tuple) else (r_, None)
                    st = 'effects/%s' % os.path.basename(d_)
                    if baked:
                        st += '  | baked: %d particles, %d frames, %d morphs (%s scroll)' % (
                            baked['particles'], baked['frames'], baked['morphs'],
                            'per-particle' if baked.get('scroll_pp') else 'texture-wide' if baked.get('scroll') else 'no')
                    return st, False
                run_step(log, a.verbose, 'jpa', os.path.join(rel_, os.path.basename(path_)), do, failed, mismatched)
                n_steps += 1
        # ddsmips: DDS files left in <outdir> by an earlier version (before the scene steps, which copy flag textures)
        if not a.no_ddsmips:
            buf = io.StringIO(); counts = {}
            try:
                for root, dirs, fs in os.walk(a.outdir):
                    dirs.sort()
                    for f in sorted(fs):
                        if not f.lower().endswith('.dds'):
                            continue
                        fp_ = os.path.join(root, f)
                        res = ddsmips.fix(fp_)
                        key = ('rebuilt' if 'rebuilt' in res else 'already right' if res.startswith('nothing') else
                               'no mip levels' if res.startswith('no mip') else 'not from dds.py')
                        counts[key] = counts.get(key, 0) + 1
                        buf.write('%s: %s\n' % (os.path.relpath(fp_, a.outdir), res))
                status = 'ok  %d DDS files: %s' % (sum(counts.values()), ', '.join(
                    '%d %s' % (counts[k], k) for k in ('rebuilt', 'already right', 'no mip levels', 'not from dds.py')
                    if counts.get(k)) or '-')
            except Exception as e:
                failed.append('ddsmips'); status = 'FAILED  %s: %s' % (type(e).__name__, e)
                buf.write(traceback.format_exc())
            line = '[ddsmips] %s: %s' % (a.outdir, status)
            log.write('%s\n%s\n' % (line, buf.getvalue()))
            if a.verbose:
                say(buf.getvalue())
            say(line)
        in_root = a.input if os.path.isdir(a.input) else os.path.dirname(a.input)
        for path, rel in scenes:
            pkg = os.path.join(a.outdir, rel)
            # flags first: scene2morph links the flag placements to the PMX of their size
            if not a.no_flags:
                buf = io.StringIO()
                try:
                    with contextlib.redirect_stdout(buf):
                        done = flags2pmx.convert(path, pkg, [in_root, os.path.dirname(path)], a.scale)
                    missing = sorted(set(done.pop('_missing', [])))
                    status = 'ok  %d flag sizes -> %s' % (len(done), ', '.join('bti_pmx/' + n for n in done.values()) or '-')
                    if missing:
                        status += '  (no texture for %s: put its .bti in the input folder)' % ', '.join(missing)
                except (Exception, SystemExit) as e:
                    failed.append(os.path.join(rel, 'scene.bin flags'))
                    status = 'FAILED  %s: %s' % (type(e).__name__, e); buf.write(traceback.format_exc())
                line = '[flags] %s: %s' % (os.path.join(rel, 'scene.bin'), status)
                log.write('%s\n%s\n' % (line, buf.getvalue()))
                if a.verbose:
                    say(buf.getvalue())
                say(line)
            # placed particle effects before the scene steps, so scene2pmx/scene2pmm link each placement to its file
            if not a.no_jpa and not a.no_jpa_place and find_ext(a.input, '.jpa'):
                buf = io.StringIO()
                try:
                    with contextlib.redirect_stdout(buf):
                        res = jpaplace.convert(path, [in_root, os.path.dirname(path)], pkg, not a.no_jpa_bake,
                                               a.bake_frames, not a.jpa_place_no_scale, a.scale)
                    ok_ = [n_ for n_, st_ in res if st_ == 'ok']; miss = [n_ for n_, st_ in res if st_ != 'ok']
                    status = 'ok  %d placed effect(s)%s%s' % (len(ok_), ': ' + ', '.join(ok_) if ok_ else '',
                                                             '  (no .jpa for %s)' % ', '.join(miss) if miss else '')
                except (Exception, SystemExit) as e:
                    failed.append(os.path.join(rel, 'scene.bin jpaplace'))
                    status = 'FAILED  %s: %s' % (type(e).__name__, e); buf.write(traceback.format_exc())
                line = '[jpaplace] %s: %s' % (os.path.join(rel, 'scene.bin'), status)
                log.write('%s\n%s\n' % (line, buf.getvalue()))
                if a.verbose:
                    say(buf.getvalue())
                say(line)
            if not a.no_sun:
                buf = io.StringIO()
                try:
                    # the game's sun: model.bmd in a folder named sun, or next to glow.bmd / sun_lensfx.bmd
                    sun_model = a.sun_model or next((p_ for p_, r_ in find_models(in_root)
                                                     if re.sub(r'^[0-9a-f]{8}-', '', os.path.basename(p_).lower()) == 'model.bmd'
                                                     and (os.path.basename(r_).lower() == 'sun'
                                                          or {'sun_glow', 'sun_lensfx'} & set(
                                                              sun2pmx.find_part_files(os.path.dirname(p_))))), None)
                    with contextlib.redirect_stdout(buf):
                        sun2pmx.convert(path, pkg, a.sun_texture, a.scale, sun_model)
                    parts = [l.split()[0] for l in buf.getvalue().splitlines() if '-> sun/' in l]
                    status = 'ok  ' + (('game sun models: %s (from %s)' % (', '.join(parts), os.path.dirname(sun_model)))
                                       if parts else next(l.strip() for l in buf.getvalue().splitlines() if 'disc radius' in l))
                except (Exception, SystemExit) as e:
                    failed.append(os.path.join(rel, 'scene.bin sun'))
                    status = 'FAILED  %s: %s' % (type(e).__name__, e); buf.write(traceback.format_exc())
                line = '[sun] %s: %s' % (os.path.join(rel, 'scene.bin'), status)
                log.write('%s\n%s\n' % (line, buf.getvalue()))
                if a.verbose:
                    say(buf.getvalue())
                say(line)
            label = os.path.join(rel, 'scene.bin')
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    sdir = os.path.join(a.outdir, rel, 'scene')
                    err = scene2morph.convert(path, sdir, a.scale, models_dir=a.outdir)
                    if a.scene_merge:
                        scene2morph.merge(sdir, 'scene')
                    if not a.no_scene_linked:
                        err = max(err, scene2morph.convert(path, sdir, a.scale, models_dir=a.outdir, chunk=0, only_linked=True))
                    # what MMD is given: every scene PMX must be free of additional UVs (the markers use none)
                    audits = []
                    for f in sorted(os.listdir(sdir)):
                        if f.endswith('.pmx') and f != 'scene.pmx':
                            nadd, nv, nb, nm = scene2morph.audit(os.path.join(sdir, f))
                            audits.append('%s: %d bones, %d morphs, %d additional UV' % (f, nb, nm, nadd))
                            if nadd:
                                mismatched.append(label)
                    buf.write('\n'.join(audits) + '\n')
                status = 'ok  %s' % next(l for l in buf.getvalue().splitlines() if 'PMX file' in l)
                if err >= 1e-4:
                    mismatched.append(label); status = 'MISMATCH  ' + status
            except (Exception, SystemExit) as e:
                failed.append(label); status = 'FAILED  %s: %s' % (type(e).__name__, e)
                buf.write(traceback.format_exc())
            line = '[scene] %s: %s' % (label, status)
            log.write('%s\n%s\n' % (line, buf.getvalue()))
            if a.verbose:
                say(buf.getvalue())
            say(line)
        # ---- [pmm] MMD project (scene2pmm) for each scene.bin, read back with check_pmm
        for path, rel in ([] if a.no_pmm else scenes):
            pkg = os.path.join(a.outdir, rel)
            pmm_path = os.path.join(pkg, a.pmm_name or 'scene.pmm')
            def do(buf, path=path, pkg=pkg, pmm_path=pmm_path):
                inst = scene2pmm.build(path, pkg, pmm_path, a.pmm_root, a.scale)
                info = check_pmm.read(pmm_path)
                exact = info['consumed'] == info['size']
                return '%s: %d models, read back %s' % (os.path.relpath(pmm_path, a.outdir), len(inst),
                                                       'exactly' if exact else 'with %d bytes left over' % (info['size'] - info['consumed'])), not exact
            run_step(log, a.verbose, 'pmm', os.path.join(rel, 'scene.bin'), do, failed, mismatched)
            n_steps += 1
        # ---- [validate] compile every generated shader with glslang (validate_fx / validate_simple_fx)
        if a.validate:
            if not _shutil.which('glslangValidator'):
                say('[validate] skipped: glslangValidator is not installed')
            else:
                model_dirs = sorted({os.path.dirname(os.path.dirname(os.path.join(r, f))) for r, _, fs in os.walk(a.outdir)
                                     for f in fs if f.endswith('_billboard.fxsub')})
                simple = [os.path.join(r, f) for r, _, fs in os.walk(a.outdir) for f in sorted(fs)
                          if f.endswith('.fx') and not os.path.exists(os.path.join(r, 'fx'))
                          and os.path.basename(r) != 'fx']
                for md in model_dirs:
                    def do(buf, md=md):
                        out = run_tool('validate_fx.py', [md], buf)
                        m = re.search(r'compiled OK: (\d+) failed: (\d+)', out)
                        if not m:
                            return 'no compile summary from validate_fx', True
                        return '%s shader entry points compiled, %s failed' % m.groups(), m.group(2) != '0'
                    run_step(log, a.verbose, 'validate', os.path.relpath(md, a.outdir), do, failed, mismatched)
                if simple:
                    def do(buf):
                        out = run_tool('validate_simple_fx.py', simple, buf)
                        bad = [l for l in out.splitlines() if 'FAIL' in l]
                        return '%d standalone effects (flags, sun, particles...): %s' % (
                            len(simple), '%d failed' % len(bad) if bad else 'all compiled'), bool(bad)
                    run_step(log, a.verbose, 'validate', 'standalone .fx', do, failed, mismatched)
    say('\n%d converted, %d failed, %d with problems. Log: %s' % (
        len(models) + len(scenes) + n_steps - len(failed), len(failed), len(set(mismatched)), log_path))
    sys.exit(1 if failed or mismatched else 0)


if __name__ == '__main__':
    main()
