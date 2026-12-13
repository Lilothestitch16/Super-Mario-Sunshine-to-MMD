"""Convert standalone GameCube .bti textures to DDS (with full mip chain, default) or PNG.
usage: bti2png.py file.bti [...] -o outdir [--format dds|png]"""
import sys, os, argparse
from PIL import Image
import j3d, gxtex, dds
ap = argparse.ArgumentParser(); ap.add_argument('files', nargs='+'); ap.add_argument('-o', default='.'); ap.add_argument('--format', choices=['dds', 'png'], default='dds')
a = ap.parse_args(); os.makedirs(a.o, exist_ok=True)
for fn in a.files:
    t = j3d.parse_bti(fn)
    pal = gxtex.read_palette(t['src'], t['pal_off'], t['pal_fmt'], t['pal_cnt']) if t['fmt'] in (8, 9, 10) else None
    img = gxtex.decode(t['src'], t['data_off'], t['fmt'], t['w'], t['h'], pal)
    out = os.path.join(a.o, os.path.splitext(os.path.basename(fn))[0] + '.' + a.format)
    extra = ''
    if a.format == 'dds':
        info = dds.gx_to_dds(out, t['src'], t, pal); extra = ' [%s, %d mips]' % (info['format'], info['mips'])
    else:
        Image.fromarray(img, 'RGBA').save(out)
    print('%s: %s %dx%d, %d mip(s), wrap %s/%s -> %s%s' % (os.path.basename(fn), gxtex.NAMES[t['fmt']], t['w'], t['h'], t['mips'], t['wrap_s'], t['wrap_t'], out, extra))
