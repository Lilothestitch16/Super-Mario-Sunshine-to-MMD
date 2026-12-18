"""batch_bmd2mmd: convert every .bmd in a folder (recursively) to PMX with bmd2mmd.
After the models, ddsmips checks every DDS in <outdir> (--no-ddsmips skips it): textures written by an earlier
version (plain box filter: dark outlines at cut-out edges in the smaller mip levels) get their generated levels
rebuilt alpha-weighted, keeping the game's levels byte for byte; textures converted in this run are already right.

A scene.bin found there (or in a folder above it, or given with --scene) is converted too, after the models:
  flags2pmx  the scene's flags at their scene.bin size -> <outdir>/bti_pmx/<flag>_<y>x<z>/ (textures: the flag .bti
             files found under the input folder, e.g. scene/mapObj/, or flags already in <outdir>/bti_pmx/)
  sun2pmx    the SunModel as a billboard -> <outdir>/sun/ (size from its scale; exact with sun/model.bmd when the
             input folder has one, --sun-texture for the sprite art)
  scene2morph  PMX with Translation/Rotation/Scale morphs + VMD, linked to the converted models and flags

usage: python batch_bmd2mmd.py <input folder or .bmd> <outdir> [--scale 0.125] [--tex dds|png]

Output: <outdir>/<sub folders of input>/<model>/<model>.pmx (plus tex/, fx/, .emd).
A <model>.bmt or <model>.btk next to a .bmd is applied automatically. A .btk becomes PMX UV morphs plus
<model>_btk.vmd (add --btk-shader to bake it into the effects instead).

Normals: the BMD's own VTX1 normals are always kept (never renormalised). After each
conversion the written .pmx is read back and compared with normals re-derived from the .bmd.
Geometry that has no normals in the .bmd gets generated smooth normals and is counted
separately: the game stores nothing to be exact to there.
"""
import argparse, contextlib, io, os, struct, sys, traceback
import numpy as np
import bmd2mmd, j3d, scene2morph, flags2pmx, sun2pmx, ddsmips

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
    ap.add_argument('--scale', type=float, default=0.125)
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
    ap.add_argument('--sun-texture', metavar='FILE', help='sun sprite art for sun2pmx (.bti/.png/.dds)')
    ap.add_argument('--sun-model', metavar='MODEL.BMD',
                    help='the game\'s sun/model.bmd for the exact sun size (default: sun/model.bmd under the input, if any)')
    ap.add_argument('--btk-shader', action='store_true', help='bake .btk into the shaders instead of UV morphs + VMD')
    ap.add_argument('--btk-loops', type=int, default=1, help='times the .btk animation repeats in its VMD')
    ap.add_argument('-v', '--verbose', action='store_true', help='show the full converter output')
    a = ap.parse_args()

    models = find_models(a.input)
    scenes = [] if a.no_scene else find_scene(a.input, a.scene)
    if not models and not scenes:
        sys.exit('no .bmd or scene.bin files found in %s' % a.input)
    os.makedirs(a.outdir, exist_ok=True)
    log_path = os.path.join(a.outdir, 'batch_log.txt')
    failed, mismatched = [], []
    with open(log_path, 'w', encoding='utf-8') as log:
        for i, (path, rel) in enumerate(models, 1):
            name = os.path.splitext(os.path.basename(path))[0]
            label = os.path.join(rel, name)
            out = os.path.join(a.outdir, rel, name)
            buf = io.StringIO()
            try:
                bmt, btk = companion(path, '.bmt'), companion(path, '.btk')
                with contextlib.redirect_stdout(buf):
                    _, _, V = bmd2mmd.convert(
                        path, out, a.scale, name, bmt=bmt, btks=[btk] if btk else [], tex_format=a.tex,
                        smooth_angle=a.smooth_angle, normalize_normals=False,
                        btk_mode='shader' if a.btk_shader else 'uvmorph', btk_loops=a.btk_loops, **PRESETS.get(name.lower(), {}))
                # a fresh parse, so the check does not share state with the conversion
                bmd = j3d.BMD(path)
                game, generated, bad, worst = check_normals(bmd, V, os.path.join(out, name + '.pmx'), a.scale)
                if bad:
                    mismatched.append(label)
                verdict = 'MISMATCH (%d vertices)' % bad if bad else (
                    'ok' if game else 'NO NORMALS IN THIS BMD (all normals generated)')
                status = '%s  game normals %d, generated %d, max diff %.1e' % (verdict, game, generated, worst)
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
            if not a.no_sun:
                buf = io.StringIO()
                try:
                    sun_model = a.sun_model or next((p_ for p_, r_ in find_models(in_root)
                                                     if os.path.basename(r_).lower() == 'sun'
                                                     and os.path.basename(p_).lower() == 'model.bmd'), None)
                    with contextlib.redirect_stdout(buf):
                        sun2pmx.convert(path, pkg, a.sun_texture, a.scale, sun_model)
                    status = 'ok  ' + next(l.strip() for l in buf.getvalue().splitlines() if 'disc radius' in l)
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
    say('\n%d converted, %d failed, %d with normal problems. Log: %s' % (
        len(models) + len(scenes) - len(failed), len(failed), len(set(mismatched)), log_path))
    sys.exit(1 if failed or mismatched else 0)


if __name__ == '__main__':
    main()
