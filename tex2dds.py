"""tex2dds: GameCube/Wii textures -> .dds (full mip chain; the game's own mip levels kept)

Inputs (files or folders, searched recursively):
  .bmd .bdl .bmt   J3D models / material tables: every texture of the TEX1 section -> <out>/<model>/<texture>.dds
  .bti             J3D standalone texture                                    -> <out>/<name>.dds
  .tex0            BRRES texture (as BrawlBox exports it), CI formats with the
                   .plt0 of the same name next to it (or --palette file.plt0) -> <out>/<name>.dds
  .brres           every TEX0 inside, with the PLT0 of the same name          -> <out>/<archive>/<texture>.dds

Formats: I4 I8 IA4 IA8 RGB565 RGB5A3 RGBA8 C4 C8 C14X2 CMPR (gxtex).  CMPR stays DXT1 (block-exact, no
re-compression); everything else becomes A8R8G8B8.  Mip levels the file has are decoded as stored; the rest of the
chain is generated alpha-weighted (dds.downsample), as everywhere else in the package.

TEX0/PLT0 headers differ between BRRES versions (v1/v2/v3 add section offsets).  The reader tries each layout and
keeps the one whose name, size, format and data range are all consistent with the file, so a misread header is
reported instead of turning into garbage.

usage: tex2dds.py <file or folder>... -o <outdir> [--palette file.plt0] [--png]
"""
import os, re, sys, struct, argparse
import numpy as np
import gxtex, dds

FMT_NAMES = {0: 'I4', 1: 'I8', 2: 'IA4', 3: 'IA8', 4: 'RGB565', 5: 'RGB5A3', 6: 'RGBA8', 8: 'C4', 9: 'C8',
             10: 'C14X2', 14: 'CMPR'}
CI = (8, 9, 10)
HASH = re.compile(r'^[0-9a-f]{8}-', re.I)


def be(fmt, d, o):
    return struct.unpack_from('>' + fmt, d, o)


def safe_name(s):
    s = re.sub(r'[^0-9A-Za-z._ -]+', '_', s).strip(' .')
    return s or 'texture'


def level_bytes(fmt, w, h, levels):
    n = 0
    for i in range(levels):
        n += dds.level_size_gx(fmt, max(1, w >> i), max(1, h >> i))
    return n


# ------------------------------------------------------------------ J3D
def j3d_textures(path):
    """[(name, tex dict with src)] from the TEX1 section of a .bmd/.bdl/.bmt"""
    d = open(path, 'rb').read()
    if d[:4] != b'J3D2':
        raise ValueError('not a J3D file')
    import j3d
    o = 0x20
    while o + 8 <= len(d):
        tag = d[o:o + 4]; size, = be('I', d, o + 4)
        if tag == b'TEX1':
            out = []
            for t in j3d.parse_tex1(d, o):
                t = dict(t, src=d)
                out.append((t['name'], t))
            return out
        if size == 0:
            break
        o += size
    return []


def bti_texture(path):
    import j3d
    t = j3d.parse_bti(path)
    return t


# ------------------------------------------------------------------ BRRES TEX0 / PLT0
def _cstr(d, o):
    if not (0 < o < len(d)):
        return None
    e = d.find(b'\0', o)
    if e < 0 or e - o > 255:
        return None
    s = d[o:e]
    if not s or any(c < 0x20 or c > 0x7E for c in s):
        return None
    return s.decode('ascii')


def parse_tex0(d, base=0, fallback_name='texture'):
    """TEX0 at d[base:]: dict(name, fmt, w, h, mips, data_off, src) with offsets absolute in d"""
    if d[base:base + 4] != b'TEX0':
        raise ValueError('no TEX0 header')
    size, ver = be('II', d, base + 4)
    end = base + size if 0 < size <= len(d) - base else len(d)
    tried = []
    for nsec in (1, 2, 3):                 # section offsets before the name offset: v1 1, v2 2 (palette?), v3 ...
        o = base + 0x10
        secs = be('%di' % nsec, d, o); o += 4 * nsec
        name_off, = be('i', d, o); o += 4
        flags, w, h, fmt, nimg = be('IHHII', d, o)
        data = base + secs[0]
        ok = (fmt in FMT_NAMES and 1 <= w <= 4096 and 1 <= h <= 4096 and 1 <= nimg <= 12
              and base < data and data + level_bytes(fmt, w, h, 1) <= end)
        tried.append('v%d layout %d: fmt %s %dx%d x%d data @%#x' % (ver, nsec, fmt, w, h, nimg, secs[0]))
        if not ok:
            continue
        name = _cstr(d, base + name_off) or fallback_name
        mips = nimg
        while mips > 1 and data + level_bytes(fmt, w, h, mips) > end:
            mips -= 1
        return dict(name=name, fmt=fmt, w=w, h=h, mips=mips, data_off=data, src=d, ci=bool(flags & 1) or fmt in CI,
                    version=ver)
    raise ValueError('TEX0 header not understood (%s)' % '; '.join(tried))


def parse_plt0(d, base=0, fallback_name='palette'):
    """PLT0 at d[base:]: dict(name, pal_fmt, pal_cnt, pal_off, src)"""
    if d[base:base + 4] != b'PLT0':
        raise ValueError('no PLT0 header')
    size, ver = be('II', d, base + 4)
    end = base + size if 0 < size <= len(d) - base else len(d)
    for nsec in (1, 2, 3):
        o = base + 0x10
        secs = be('%di' % nsec, d, o); o += 4 * nsec
        name_off, = be('i', d, o); o += 4
        pf, cnt = be('IH', d, o)
        data = base + secs[0]
        if pf <= 2 and 1 <= cnt <= 16384 and base < data and data + 2 * cnt <= end:
            return dict(name=_cstr(d, base + name_off) or fallback_name, pal_fmt=pf, pal_cnt=cnt, pal_off=data, src=d)
    raise ValueError('PLT0 header not understood')


def brres_entries(path):
    """every TEX0 and PLT0 inside a .brres (found by their headers; offsets are relative to each sub-file)"""
    d = open(path, 'rb').read()
    tex, plt = [], {}
    for m in re.finditer(b'TEX0|PLT0', d):
        o = m.start()
        if o % 4 or o + 0x40 > len(d):
            continue
        try:
            if d[o:o + 4] == b'TEX0':
                tex.append(parse_tex0(d, o, 'texture_%d' % len(tex)))
            else:
                p = parse_plt0(d, o, 'palette_%d' % len(plt)); plt[p['name']] = p
        except (ValueError, struct.error):
            continue
    return tex, plt


# ------------------------------------------------------------------ writing
def palette_of(tex, plt):
    if plt is None:
        return None
    return gxtex.read_palette(plt['src'], plt['pal_off'], plt['pal_fmt'], plt['pal_cnt'])


def write(tex, path, palette=None, png=False, game_mips_only=False):
    """tex: dict(fmt, w, h, mips, data_off, src) -> .dds (and .png with png=True). Returns a short status."""
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    if tex['fmt'] in CI and palette is None:
        raise ValueError('%s texture without a palette' % FMT_NAMES[tex['fmt']])
    r = dds.gx_to_dds(path, tex['src'], tex, palette, game_mips_only)
    if png:
        from PIL import Image
        img = gxtex.decode(tex['src'], tex['data_off'], tex['fmt'], tex['w'], tex['h'], palette)
        Image.fromarray(np.ascontiguousarray(img, np.uint8), 'RGBA').save(os.path.splitext(path)[0] + '.png')
    return '%s %dx%d, %d game mip(s) -> %s, %d mips' % (FMT_NAMES.get(tex['fmt'], tex['fmt']), tex['w'], tex['h'],
                                                       tex.get('mips', 1), r['format'], r['mips'])


def stem_of(path):
    return HASH.sub('', os.path.splitext(os.path.basename(path))[0])


def convert_file(path, out, palette_path=None, png=False, log=print, game_mips_only=False):
    """one input file -> its .dds files. Returns [(output path, status)]; problems raise ValueError."""
    ext = os.path.splitext(path)[1].lower(); stem = stem_of(path); res = []
    if ext in ('.bmd', '.bdl', '.bmt'):
        texs = j3d_textures(path)             # an untextured model (coins, democannon_mario) has none: nothing to do
        seen = {}
        for name, t in texs:
            fn = safe_name(name)
            if fn.lower() in seen:            # the same texture used twice in TEX1: one file
                if seen[fn.lower()] == (t['data_off'], t['fmt']):
                    continue
                fn = '%s_%d' % (fn, len(seen))
            seen[fn.lower()] = (t['data_off'], t['fmt'])
            pal = gxtex.read_palette(t['src'], t['pal_off'], t['pal_fmt'], t['pal_cnt']) if t['fmt'] in CI else None
            p = os.path.join(out, stem, fn + '.dds')
            res.append((p, write(t, p, pal, png, game_mips_only)))
    elif ext == '.bti':
        t = bti_texture(path)
        pal = gxtex.read_palette(t['src'], t['pal_off'], t['pal_fmt'], t['pal_cnt']) if t['fmt'] in CI else None
        p = os.path.join(out, stem + '.dds'); res.append((p, write(t, p, pal, png, game_mips_only)))
    elif ext == '.tex0':
        d = open(path, 'rb').read()
        t = parse_tex0(d, 0, stem)
        pal = None
        if t['fmt'] in CI:
            pp = palette_path or next((q for q in (os.path.splitext(path)[0] + e for e in ('.plt0', '.PLT0'))
                                       if os.path.isfile(q)), None)
            if pp is None:                    # BrawlBox names the palette after the texture
                for f in os.listdir(os.path.dirname(path) or '.'):
                    if f.lower().endswith('.plt0') and stem_of(f).lower() == stem.lower():
                        pp = os.path.join(os.path.dirname(path), f); break
            if pp is None:
                raise ValueError('%s texture: put its .plt0 (same name) next to it or pass --palette'
                                 % FMT_NAMES[t['fmt']])
            pal = palette_of(t, parse_plt0(open(pp, 'rb').read(), 0, stem))
        p = os.path.join(out, stem + '.dds'); res.append((p, write(t, p, pal, png, game_mips_only)))
    elif ext == '.brres':
        texs, plts = brres_entries(path)
        if not texs:
            raise ValueError('no TEX0 inside')
        for t in texs:
            pal = None
            if t['fmt'] in CI:
                pl = plts.get(t['name']) or (next(iter(plts.values())) if len(plts) == 1 else None)
                if pl is None:
                    log('  %s: %s texture without a PLT0 of the same name, skipped' % (t['name'], FMT_NAMES[t['fmt']]))
                    continue
                pal = palette_of(t, pl)
            p = os.path.join(out, stem, safe_name(t['name']) + '.dds')
            res.append((p, write(t, p, pal, png, game_mips_only)))
    else:
        raise ValueError('not a texture container: %s' % ext)
    return res


EXTS = ('.bmd', '.bdl', '.bmt', '.bti', '.tex0', '.brres')


def inputs(paths):
    out = []
    for p in paths:
        if os.path.isdir(p):
            for root, ds, fs in os.walk(p):
                ds.sort()
                out += [os.path.join(root, f) for f in sorted(fs) if f.lower().endswith(EXTS)]
        else:
            out.append(p)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('inputs', nargs='+'); ap.add_argument('-o', '--out', required=True)
    ap.add_argument('--palette', help='.plt0 for CI .tex0 files (default: the .plt0 of the same name)')
    ap.add_argument('--png', action='store_true', help='also write the top level as .png')
    a = ap.parse_args()
    bad = 0
    for f in inputs(a.inputs):
        try:
            res = convert_file(f, a.out, a.palette, a.png)
            print('%s: %s' % (os.path.basename(f), '%d texture(s)' % len(res) if res else 'no textures (untextured model)'))
            for p, st in res:
                print('  %-40s %s' % (os.path.relpath(p, a.out), st))
        except (ValueError, struct.error, OSError) as e:
            bad += 1; print('%s: FAILED  %s' % (os.path.basename(f), e))
    sys.exit(1 if bad else 0)
