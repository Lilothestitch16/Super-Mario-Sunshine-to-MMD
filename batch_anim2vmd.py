"""batch_anim2vmd: convert every J3D animation in a folder (recursively) to a MikuMikuDance motion (.vmd).

  .bck  joint animation  -> <outdir>/<sub folder>/<anim>.vmd         (bone keys; bck2vmd)
  .btk  texture-matrix   -> <outdir>/<sub folder>/<anim>/<model>.pmx + <model>_btk.vmd       (btk_morph)

Each animation is matched to the .bmd it belongs to by file name: "democannon_dom.bck" looks for democannon_dom.bmd, then
democannon.bmd (trailing "_xxx" parts are dropped one by one), then any model in the folder that starts with "democannon_"; a "<prefix>-" in front of a name is ignored. A model in the
same folder wins over one elsewhere. A .bck is only accepted for a model with the same number of joints. Use --model to give
the model yourself, or --map ANIM=MODEL (repeatable) for single cases.

A BCK's VMD only needs the model's normal PMX. VMD bones can't scale, so joints whose scale changes get "<joint>_sx/_sy/_sz"
morph keys; the PMX needs those morphs: add --with-pmx to also write a matching PMX (converted with --scale-morphs all)
next to the VMD, in <outdir>/<sub folder>/<anim>/.

A BTK's VMD moves UV morphs that only exist in a PMX converted from the same .btk (their offsets depend on the animation),
so every .btk gets its own converted model folder. A <model>.bmt next to the .bmd is applied. Tracks that are not plain UV
transforms (env/projection maps) are reported and stay in the shader. If no track can be a morph, no VMD is written.

usage: python batch_anim2vmd.py <input folder> <outdir> [--scale 0.125] [--model MODEL.bmd] [--map ANIM=MODEL ...]
                                 [--bck-only | --btk-only] [--with-pmx] [--btk-loops N] [--btk-tol 1e-4] [-v]

Failures don't stop the batch; see batch_anim_log.txt. The exit status is 1 if anything failed.
"""
import argparse, contextlib, io, os, shutil, sys, traceback
import numpy as np
import j3d, j3danim, bck2vmd, bmd2mmd


def say(text):
    enc = sys.stdout.encoding or 'utf-8'
    print(text.encode(enc, 'replace').decode(enc), flush=True)


def scan(src):
    """{'.bmd': [...], '.bmt': [...], '.bck': [...], '.btk': [...]} below src, sorted, as (path, folder relative to src)"""
    found = {'.bmd': [], '.bmt': [], '.bck': [], '.btk': []}
    if os.path.isfile(src):
        ext = os.path.splitext(src)[1].lower()
        if ext in found:
            found[ext].append((src, ''))
        return found
    for root, dirs, files in os.walk(src):
        dirs.sort()
        rel = os.path.relpath(root, src)
        for f in sorted(files):
            ext = os.path.splitext(f)[1].lower()
            if ext in found:
                found[ext].append((os.path.join(root, f), '' if rel == '.' else rel))
    return found


def stem_of(path):
    return os.path.splitext(os.path.basename(path))[0]


def candidates(stem):
    """names an animation's model may have: the stem, then with trailing _parts dropped; also without a 'prefix-'"""
    names = []
    bases = [stem] + ([stem.split('-', 1)[1]] if '-' in stem else [])
    for b in bases:
        while b:
            if b.lower() not in names:
                names.append(b.lower())
            if '_' not in b:
                break
            b = b.rsplit('_', 1)[0]
    return names


def model_index(models):
    idx = {}
    for path, _ in models:
        s = stem_of(path).lower()
        idx.setdefault(s, []).append(path)
        if '-' in s:
            idx.setdefault(s.split('-', 1)[1], []).append(path)
    return idx


# animations the game plays on models of another name (decomp: MoveBG/MapObjInit.cpp billboard_sun/_dolphin_anim_data)
SHARED_ANIMS = {'billboardrot': ['billboardsun', 'billboarddol'],
                'billboardrotrev': ['billboardsun', 'billboarddol']}


def pick_models(anim_path, idx, forced=None):
    """model paths for an animation, best first: longest matching name, then same folder, then closest folder"""
    if forced:
        return [forced]
    here = os.path.abspath(os.path.dirname(anim_path))
    out = []
    for name in candidates(stem_of(anim_path)) + SHARED_ANIMS.get(stem_of(anim_path).lower(), []):
        hits = sorted(idx.get(name, []), key=lambda p: (os.path.abspath(os.path.dirname(p)) != here,
                                                        len(os.path.relpath(os.path.dirname(os.path.abspath(p)), here)), p))
        out += [h for h in hits if h not in out]
    # last resort: models in the same folder sharing the first name part (eggyoshi_true.bck -> eggyoshi_normal.bmd);
    # a BCK still needs the same joint count, a BTK a shared material name, so a wrong guess is rejected
    base = candidates(stem_of(anim_path))[-1].split('_')[0]
    for name, paths in sorted(idx.items()):
        if name.split('_')[0] == base:
            out += [h for h in paths if h not in out and os.path.abspath(os.path.dirname(h)) == here]
    return out


_BMD = {}


def load_bmd(path):
    """parsed once per model (a stage .bmd takes seconds); the matching .bmt, if any, is applied as bmd2mmd does"""
    if path not in _BMD:
        bmd = j3d.BMD(path)
        bmt = companion(path, '.bmt')
        if bmt:
            j3d.apply_bmt(bmd, bmt)
        _BMD[path] = bmd
    return _BMD[path]


def companion(path, ext):
    folder = os.path.dirname(path) or '.'
    want = stem_of(path).lower() + ext
    return next((os.path.join(folder, f) for f in sorted(os.listdir(folder)) if f.lower() == want), None)


# ------------------------------------------------------------------------------------------- BCK
def convert_bck(bck, models, outdir, rel, scale, with_pmx, log):
    """-> status line.  Raises if no candidate model has the BCK's joint count."""
    anim = j3danim.parse_bck(bck)
    nj = len(anim['joints'])
    model, tried = None, []
    for m in models:
        bmd = load_bmd(m)
        if len(bmd.joints) == nj:
            model = m; break
        tried.append('%s (%d joints)' % (os.path.basename(m), len(bmd.joints)))
    note = ''
    if not model and models and stem_of(models[0]).lower() == stem_of(bck).lower():
        # the model of the same name has fewer joints: J3D drives joints by index and ignores the extra tracks
        # (shipdolpic.bck has 3 tracks, ShipDolpic.bmd 1 joint; TFruitsBoat plays it as is)
        mj = len(load_bmd(models[0]).joints)
        if mj < nj:
            model = models[0]
            note = '; BCK has %d joint tracks, the model %d: tracks %d-%d unused (as in the game)' % (nj, mj, mj, nj - 1)
            anim = dict(anim, joints=anim['joints'][:mj]); nj = mj
            bmd = load_bmd(model)
    if not model:
        raise RuntimeError('the BCK animates %d joints; %s' % (
            nj, 'no model has that many: ' + ', '.join(tried) if tried else 'no matching .bmd found (use --model or --map)'))
    frames = bck2vmd.solve(bmd, anim, scale)
    scaled = [(j, bmd.joints[j]['name']) for j in range(nj) if any(abs(s - 1) > 1e-4 for fr in frames for s in fr[1][j])]
    name = stem_of(model)
    dest = os.path.join(outdir, rel)
    if with_pmx:
        dest = os.path.join(dest, stem_of(bck))
    os.makedirs(dest, exist_ok=True)
    vmd = os.path.join(dest, stem_of(bck) + '.vmd')
    bck2vmd.write_vmd(vmd, name, frames, scaled)
    status = 'ok  %d frames x %d bones, model %s -> %s%s' % (len(frames), nj, os.path.basename(model),
                                                         os.path.relpath(vmd, outdir), note)
    if with_pmx:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            bmd2mmd.convert(model, dest, scale, name, bmt=companion(model, '.bmt'),
                            scale_morphs=['all'] if scaled else (), tex_format='dds')
        log.write(buf.getvalue())
        status += '; PMX written next to it'
    if scaled:
        status += '; scale morph keys for %s%s' % (', '.join(n for _, n in scaled[:6]), ' ...' if len(scaled) > 6 else '')
        if not with_pmx:
            status += ' (needs a PMX converted with --scale-morphs; or rerun with --with-pmx)'
    return status


# ------------------------------------------------------------------------------------------- BTK
def convert_btk(btk, models, outdir, rel, scale, loops, tol, log):
    """-> (status line, mismatch?)"""
    A = j3danim.parse_btk(btk)
    wanted = {an['material'] for an in A['anims']}
    model, why = None, []
    for m in models:
        names = {mat['name'] for mat in load_bmd(m).materials}
        if wanted & names:
            model = m; break
        why.append('%s has none of its materials' % os.path.basename(m))
    if not model:
        raise RuntimeError('no model for this BTK (%s)' % ('; '.join(why) if why else 'no matching .bmd found; use --model or --map'))
    name = stem_of(model)
    dest = os.path.join(outdir, rel, stem_of(btk))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        bmd2mmd.convert(model, dest, scale, name, bmt=companion(model, '.bmt'), btks=[btk], tex_format='dds',
                        btk_mode='uvmorph', btk_loops=loops, btk_tol=tol)
    text = buf.getvalue()
    log.write(text)
    line = next((l.strip() for l in text.splitlines() if 'BTK ->' in l), None)
    notes = [l.strip() for l in text.splitlines() if l.strip().startswith('btk:')]
    vmd = os.path.join(dest, name + '_btk.vmd')
    if not line or not os.path.exists(vmd):
        raise RuntimeError('no track of this BTK can be played as UV morphs%s' % (
            ' (' + '; '.join(notes) + ')' if notes else ''))
    status = 'ok  model %s -> %s  | %s' % (os.path.basename(model), os.path.relpath(vmd, outdir), line)
    if notes:
        status += '  | %d track(s) stay in the shader' % len(notes)
    return status, 'MISMATCH' in line


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('input', help='folder with .bck/.btk (and their .bmd), or a single animation file')
    ap.add_argument('outdir')
    ap.add_argument('--scale', type=float, default=0.125)
    ap.add_argument('--model', metavar='MODEL.bmd', help='use this model for every animation')
    ap.add_argument('--map', action='append', default=[], metavar='ANIM=MODEL',
                    help='model for one animation (name or path of the animation, path of the .bmd); repeatable')
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--bck-only', action='store_true'); g.add_argument('--btk-only', action='store_true')
    ap.add_argument('--with-pmx', action='store_true', help='BCK: also write the matching PMX (with scale morphs) next to each VMD')
    ap.add_argument('--btk-loops', type=int, default=1, help='times a BTK animation repeats in its VMD')
    ap.add_argument('--btk-tol', type=float, default=1e-4, help='largest UV error allowed when thinning BTK keys')
    ap.add_argument('-v', '--verbose', action='store_true', help='show the full converter output')
    a = ap.parse_args()

    found = scan(a.input)
    anims = ([] if a.btk_only else [(p, r, 'bck') for p, r in found['.bck']]) + \
            ([] if a.bck_only else [(p, r, 'btk') for p, r in found['.btk']])
    if not anims:
        sys.exit('no %s files found in %s' % ('.bck/.btk' if not (a.bck_only or a.btk_only) else
                                              '.bck' if a.bck_only else '.btk', a.input))
    # models: below the input, and (for a single file) next to it
    pool = list(found['.bmd'])
    if os.path.isfile(a.input):
        pool += scan(os.path.dirname(os.path.abspath(a.input)) or '.')['.bmd']
    idx = model_index(pool)
    forced = {}
    for item in a.map:
        k, _, v = item.partition('=')
        if not v or not os.path.isfile(v):
            sys.exit('--map needs ANIM=MODEL with an existing .bmd, got %r' % item)
        forced[k.lower()] = v
    if a.model and not os.path.isfile(a.model):
        sys.exit('--model file not found: %s' % a.model)

    os.makedirs(a.outdir, exist_ok=True)
    log_path = os.path.join(a.outdir, 'batch_anim_log.txt')
    failed, mismatched = [], []
    with open(log_path, 'w', encoding='utf-8') as log:
        for i, (path, rel, kind) in enumerate(anims, 1):
            label = os.path.join(rel, os.path.basename(path))
            f = forced.get(os.path.basename(path).lower()) or forced.get(stem_of(path).lower()) or \
                forced.get(os.path.abspath(path).lower()) or a.model
            models = pick_models(path, idx, f)
            buf = io.StringIO()
            try:
                if kind == 'bck':
                    status = convert_bck(path, models, a.outdir, rel, a.scale, a.with_pmx, buf)
                else:
                    status, bad = convert_btk(path, models, a.outdir, rel, a.scale, a.btk_loops, a.btk_tol, buf)
                    if bad:
                        mismatched.append(label); status = 'MISMATCH  ' + status
            except (Exception, SystemExit) as e:
                failed.append(label)
                status = 'FAILED  %s: %s' % (type(e).__name__, e)
                buf.write(traceback.format_exc())
            line = '[%d/%d] %s: %s' % (i, len(anims), label, status)
            log.write('%s\n%s\n' % (line, buf.getvalue()))
            if a.verbose:
                say(buf.getvalue())
            say(line)
    say('\n%d converted, %d failed, %d with UV mismatches. Log: %s' % (
        len(anims) - len(failed), len(failed), len(mismatched), log_path))
    sys.exit(1 if failed or mismatched else 0)


if __name__ == '__main__':
    main()
