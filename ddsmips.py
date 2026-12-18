"""ddsmips: rebuild the generated mip levels of DDS files written by dds.py, in place.

Many game textures ship with only 1 or 2 mip levels (e.g. map.bmd: A_billyane_25n 1, A_objA09 2,
A_tamatekari06 5); dds.py keeps those and generates the rest down to 1x1.  Earlier versions generated them with a
plain box filter, which mixes the black colour of transparent texels into the visible ones: cut-out edges (curtains,
fences, leaves) turned up to ~85/255 darker in the smaller levels.  dds.py now weights colour by alpha.

This tool fixes DDS files already converted, without the .bmd: for each file it finds the first level that the old
filter generated (it re-runs the old filter on the level above and compares bytes), keeps every level before it
byte for byte (those are the game's), and regenerates the rest with the alpha-weighted filter.  A file whose levels
don't match the old filter (not made by dds.py, or already fixed) is left alone.

usage: ddsmips.py FILE_OR_FOLDER [...] [--dry-run]       (folders are searched recursively)
"""
import os, sys, struct, argparse
import numpy as np
import dds, gxtex

FOURCC_DXT1 = b'DXT1'


def read(path):
    d = open(path, 'rb').read()
    if d[:4] != b'DDS ' or len(d) < 128:
        return None
    h, w = struct.unpack_from('<II', d, 12); mips = max(1, struct.unpack_from('<I', d, 28)[0])
    fourcc = d[84:88]; bits = struct.unpack_from('<I', d, 88)[0]
    if fourcc == FOURCC_DXT1:
        kind = 'dxt1'
    elif fourcc == b'\0\0\0\0' and bits == 32:
        kind = 'argb'
    else:
        return None
    levels, off = [], 128
    for i in range(mips):
        lw, lh = max(1, w >> i), max(1, h >> i)
        n = max(1, (lw + 3) // 4) * max(1, (lh + 3) // 4) * 8 if kind == 'dxt1' else lw * lh * 4
        levels.append(d[off:off + n]); off += n
    if off != len(d):
        return None
    return dict(header=d[:128], w=w, h=h, kind=kind, levels=levels)


def decode_dxt1(raw, w, h):
    """DXT1 -> RGBA with gxtex's CMPR arithmetic (dds.py transcodes CMPR block for block, so this equals the
    game-texture decode dds.py worked from)"""
    bw, bh = max(1, (w + 3) // 4), max(1, (h + 3) // 4)
    b = np.frombuffer(raw, np.uint8).reshape(bh * bw, 8)
    c0 = b[:, 0].astype(np.uint32) | b[:, 1].astype(np.uint32) << 8
    c1 = b[:, 2].astype(np.uint32) | b[:, 3].astype(np.uint32) << 8
    p0 = gxtex.rgb565(c0).astype(np.int32); p1 = gxtex.rgb565(c1).astype(np.int32)
    four = (c0 > c1)[:, None]
    p2 = np.where(four, (2 * p0 + p1) // 3, (p0 + p1) // 2)
    p3 = np.where(four, (p0 + 2 * p1) // 3, 0); p3[:, 3] = np.where(four[:, 0], 255, 0)
    pal = np.stack([p0, p1, p2, p3], 1)
    bits = b[:, 4:8].astype(np.uint32)
    idx = np.stack([(bits[:, k // 4] >> (2 * (k % 4))) & 3 for k in range(16)], 1)
    px = pal[np.arange(len(b))[:, None], idx]                       # n,16,4
    img = px.reshape(bh, bw, 4, 4, 4).transpose(0, 2, 1, 3, 4).reshape(bh * 4, bw * 4, 4)
    return img[:h, :w].astype(np.uint8)


def decode(level, kind, w, h):
    if kind == 'dxt1':
        return decode_dxt1(level, w, h)
    return np.frombuffer(level, np.uint8).reshape(h, w, 4)[..., [2, 1, 0, 3]].copy()


def encode(img, kind):
    return dds.dxt1_encode(img) if kind == 'dxt1' else img[..., [2, 1, 0, 3]].tobytes()


def first_generated(t, filt=None):
    """index of the first level the old box filter (or `filt`) generated, or None. Generated levels chain from
    the uncompressed image of the level above, so we follow that chain."""
    filt = filt or dds.downsample_plain
    L = t['levels']; kind = t['kind']
    for k in range(1, len(L)):
        prev = decode(L[k - 1], kind, max(1, t['w'] >> (k - 1)), max(1, t['h'] >> (k - 1)))
        cur = prev
        ok = True
        for i in range(k, len(L)):
            cur = filt(cur)[:max(1, t['h'] >> i), :max(1, t['w'] >> i)]
            if encode(cur, kind) != L[i]:
                ok = False; break
        if ok:
            return k
    return None


def fix(path, dry=False):
    t = read(path)
    if t is None:
        return 'skipped (not a DXT1/A8R8G8B8 DDS with a complete chain)'
    if len(t['levels']) < 2:
        return 'no mip levels'
    k = first_generated(t)
    if k is None:
        if first_generated(t, dds.downsample) is not None:
            return 'nothing to change (already fixed)'
        return 'left alone (levels not from the old filter: already fixed, or not written by dds.py)'
    kind = t['kind']; w, h = t['w'], t['h']
    cur = decode(t['levels'][k - 1], kind, max(1, w >> (k - 1)), max(1, h >> (k - 1)))
    new = list(t['levels'][:k])
    changed = 0
    for i in range(k, len(t['levels'])):
        cur = dds.downsample(cur)[:max(1, h >> i), :max(1, w >> i)]
        enc = encode(cur, kind); changed += enc != t['levels'][i]; new.append(enc)
    if not changed:      # opaque textures: both filters give the same levels; nothing to write
        return 'nothing to change (no transparency, or already fixed)'
    if not dry:
        with open(path, 'wb') as fp:
            fp.write(t['header']); fp.writelines(new)
    return 'game levels %d kept, %d generated levels rebuilt (%d changed)' % (k, len(new) - k, changed)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('paths', nargs='+'); ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    files = []
    for p in a.paths:
        if os.path.isdir(p):
            for root, dirs, fs in os.walk(p):
                dirs.sort(); files += [os.path.join(root, f) for f in sorted(fs) if f.lower().endswith('.dds')]
        else:
            files.append(p)
    for f in files:
        print('%s: %s' % (f, fix(f, a.dry_run)))
