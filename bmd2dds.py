"""bmd2dds: every texture of every .bmd / .bdl / .bmt (and every standalone .bti) in a folder -> .dds

    python bmd2dds.py                          the current folder (and its sub folders) -> ./dds/
    python bmd2dds.py <folder or files>... [-o <outdir>] [--bti] [--png] [--flat]

Output (default <outdir> = dds/ next to the input):
    <outdir>/<sub folders>/<model>/<texture>.dds     each texture of a model's TEX1 section
    <outdir>/<sub folders>/<name>.dds                each standalone .bti
  --bti   also save each model texture as a standalone .bti (<texture>.bti next to its .dds), byte-exact:
          the TEX1 header with its offsets rebased, the palette and every stored mip level
  --png   also save the top level of each texture as .png
  --flat  no sub folders: <outdir>/<model>/... and <outdir>/<name>.dds only
  --full-mips  complete each DDS's mip chain down to 1x1 (default: only the game's own levels)

Mipmaps: each DDS has exactly the mip levels the texture has in the game (TEX1/BTI mip count): a texture
without mipmaps gives a single-level DDS, one with 5 stored levels a 5-level DDS, all decoded as stored, nothing
generated.  --full-mips instead completes the chain down to 1x1 (the game's levels as stored, the rest generated
alpha-weighted), which is what bmd2mmd writes into the models' tex/ folders.

DDS: CMPR stays DXT1 block for block, every other GX format (I4 I8 IA4 IA8 RGB565 RGB5A3 RGBA8 C4 C8 C14X2)
becomes A8R8G8B8.
A model without textures (coins, democannon_mario) is reported, not counted as an error.
"""
import os, sys, struct, argparse
import tex2dds, gxtex, dds

MODEL_EXTS = ('.bmd', '.bdl', '.bmt')


def bti_bytes(t):
    """a TEX1 entry (j3d.parse_tex1 dict with 'src') -> a standalone .bti file (bytes)"""
    d = t['src']
    p = t['hdr_off']
    hdr = bytearray(d[p:p + 0x20])
    pal = b''
    if t['fmt'] in tex2dds.CI and t['pal_cnt']:
        pal = d[t['pal_off']:t['pal_off'] + 2 * t['pal_cnt']]
    data = d[t['data_off']:t['data_off'] + tex2dds.level_bytes(t['fmt'], t['w'], t['h'], max(1, t['mips']))]
    pal_off = 0x20 if pal else 0
    data_off = (0x20 + len(pal) + 0x1F) & ~0x1F
    struct.pack_into('>I', hdr, 0x0C, pal_off)
    struct.pack_into('>I', hdr, 0x1C, data_off)
    out = bytes(hdr) + pal
    out += b'\0' * (data_off - len(out))
    return out + data


def model_textures(path):
    """[(name, tex)] with each entry's header offset kept (for --bti)"""
    d = open(path, 'rb').read()
    if d[:4] != b'J3D2':
        raise ValueError('not a J3D file')
    o = 0x20
    while o + 8 <= len(d):
        tag = d[o:o + 4]; size, = struct.unpack_from('>I', d, o + 4)
        if tag == b'TEX1':
            import j3d
            cnt, = struct.unpack_from('>H', d, o + 8)
            o_h, = struct.unpack_from('>I', d, o + 0x0C)
            out = []
            for i, t in enumerate(j3d.parse_tex1(d, o)):
                out.append((t['name'], dict(t, src=d, hdr_off=o + o_h + i * 0x20)))
            return out
        if size == 0:
            break
        o += size
    return []


def convert_model(path, outdir, write_bti=False, png=False, full_mips=False):
    """-> [(dds path, status)]"""
    stem = tex2dds.stem_of(path); res = []; seen = {}
    for name, t in model_textures(path):
        fn = tex2dds.safe_name(name)
        key = fn.lower()
        if key in seen:
            if seen[key] == (t['data_off'], t['fmt']):
                continue                       # the same texture listed twice in TEX1
            fn = '%s_%d' % (fn, len(seen))
        seen[fn.lower()] = (t['data_off'], t['fmt'])
        pal = gxtex.read_palette(t['src'], t['pal_off'], t['pal_fmt'], t['pal_cnt']) if t['fmt'] in tex2dds.CI else None
        p = os.path.join(outdir, stem, fn + '.dds')
        st = tex2dds.write(t, p, pal, png, not full_mips)
        if write_bti:
            open(os.path.splitext(p)[0] + '.bti', 'wb').write(bti_bytes(t))
            st += ' + .bti'
        res.append((p, st))
    return res


def convert_bti(path, outdir, png=False, full_mips=False):
    t = tex2dds.bti_texture(path)
    pal = gxtex.read_palette(t['src'], t['pal_off'], t['pal_fmt'], t['pal_cnt']) if t['fmt'] in tex2dds.CI else None
    p = os.path.join(outdir, tex2dds.stem_of(path) + '.dds')
    return [(p, tex2dds.write(t, p, pal, png, not full_mips))]


def find_inputs(paths):
    """[(file, sub folder relative to the folder it was found under)]"""
    out = []
    for p in paths:
        if os.path.isdir(p):
            for root, ds, fs in os.walk(p):
                ds[:] = sorted(x for x in ds if x.lower() != 'dds')      # don't walk into our own output
                rel = os.path.relpath(root, p)
                out += [(os.path.join(root, f), '' if rel == '.' else rel) for f in sorted(fs)
                        if f.lower().endswith(MODEL_EXTS + ('.bti',))]
        elif os.path.isfile(p):
            out.append((p, ''))
        else:
            print('%s: not found' % p)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('inputs', nargs='*', help='folders and/or .bmd .bdl .bmt .bti files (default: the current folder)')
    ap.add_argument('-o', '--out', help='output folder (default: dds/ next to the input)')
    ap.add_argument('--bti', action='store_true', help='also save each model texture as a standalone .bti')
    ap.add_argument('--png', action='store_true', help='also save the top level as .png')
    ap.add_argument('--flat', action='store_true', help='no sub folders in the output')
    ap.add_argument('--full-mips', action='store_true',
                    help='complete the mip chain down to 1x1 (default: exactly the game\'s own mip levels)')
    a = ap.parse_args(argv)
    inputs = a.inputs or ['.']
    base = inputs[0] if os.path.isdir(inputs[0]) else (os.path.dirname(inputs[0]) or '.')
    out = a.out or os.path.join(base, 'dds')
    files = find_inputs(inputs)
    if not files:
        print('no .bmd / .bdl / .bmt / .bti files found'); return 1
    n_ok = n_tex = n_bad = 0
    for f, rel in files:
        od = out if a.flat else os.path.join(out, rel)
        try:
            if f.lower().endswith('.bti'):
                res = convert_bti(f, od, a.png, a.full_mips)
            else:
                res = convert_model(f, od, a.bti, a.png, a.full_mips)
            n_ok += 1; n_tex += len(res)
            print('%s: %s' % (os.path.join(rel, os.path.basename(f)),
                              '%d texture(s)' % len(res) if res else 'no textures (untextured model)'))
            for p, st in res:
                print('  %-44s %s' % (os.path.relpath(p, out), st))
        except (ValueError, struct.error, OSError, KeyError, IndexError) as e:
            n_bad += 1
            print('%s: FAILED  %s: %s' % (os.path.join(rel, os.path.basename(f)), type(e).__name__, e))
    print('\n%d file(s) converted (%d textures), %d failed -> %s' % (n_ok, n_tex, n_bad, out))
    return 1 if n_bad else 0


if __name__ == '__main__':
    sys.exit(main())
