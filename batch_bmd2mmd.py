"""Batch-convert every .bmd under a folder to PMX with bmd2mmd, optionally with .bmt material tables.

usage: python batch_bmd2mmd.py INPUT_DIR OUTPUT_DIR [options]
  --normals authored|smooth|flat   --scale 0.125   --tex dds|png   --no-recurse
  --bmt FILE.bmt        apply this one material table to EVERY model
  --bmt-dir DIR         per model, use DIR/<model name>.bmt if it exists
  --bmt-auto            per model, use <model name>.bmt from the model's own folder if it exists
                        (this is also on by default when neither --bmt nor --bmt-dir is given)
  --btk-auto            also bake <model name>.btk from the model's folder, if present
Each model goes to OUTPUT_DIR/<model name>/. Failures are reported and skipped.
"""
import os, sys, argparse, traceback
import bmd2mmd

ap = argparse.ArgumentParser()
ap.add_argument('indir'); ap.add_argument('outdir')
ap.add_argument('--scale', type=float, default=0.125)
ap.add_argument('--tex', choices=['dds', 'png'], default='dds')
ap.add_argument('--normals', choices=['authored', 'smooth', 'flat'], default='authored')
ap.add_argument('--no-recurse', action='store_true')
ap.add_argument('--bmt'); ap.add_argument('--bmt-dir'); ap.add_argument('--bmt-auto', action='store_true')
ap.add_argument('--btk-auto', action='store_true')
a = ap.parse_args()
if a.bmt and not os.path.isfile(a.bmt):
    sys.exit('--bmt file not found: ' + a.bmt)
auto = a.bmt_auto or not (a.bmt or a.bmt_dir)


def find_ci(folder, fname):
    """case-insensitive lookup (game files are often upper/lower mixed)"""
    if not os.path.isdir(folder): return None
    for n in os.listdir(folder):
        if n.lower() == fname.lower(): return os.path.join(folder, n)
    return None


files = []
for root, _, names in os.walk(a.indir):
    files += [os.path.join(root, n) for n in names if n.lower().endswith('.bmd')]
    if a.no_recurse: break
files.sort()
print('found %d .bmd files' % len(files))

used, ok, bad = set(), [], []
for i, p in enumerate(files, 1):
    stem = os.path.splitext(os.path.basename(p))[0]
    name, k = stem, 2
    while name in used:                      # same file name in different folders
        name = '%s_%d' % (stem, k); k += 1
    used.add(name)
    folder = os.path.dirname(p)
    bmt = a.bmt
    if not bmt and a.bmt_dir:
        bmt = find_ci(a.bmt_dir, stem + '.bmt')
    if not bmt and auto:
        bmt = find_ci(folder, stem + '.bmt')
    btks = []
    if a.btk_auto:
        b = find_ci(folder, stem + '.btk')
        if b: btks.append(b)
    print('\n[%d/%d] %s  bmt=%s  btk=%s' % (i, len(files), p, bmt or '-', btks[0] if btks else '-'))
    try:
        bmd2mmd.convert(p, os.path.join(a.outdir, name), a.scale, name, bmt, btks, a.tex, (), (), a.normals)
        ok.append(name)
    except Exception:
        traceback.print_exc(); bad.append(p)

print('\ndone: %d converted, %d failed' % (len(ok), len(bad)))
for p in bad: print('  FAILED', p)
