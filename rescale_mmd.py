"""rescale_mmd: change the units of already converted files (PMX models and VMD motions) without the game files

    python rescale_mmd.py <files or folders>... --factor 0.4          (0.125 -> 0.05: factor 0.4)
    python rescale_mmd.py <files or folders>... --from 0.125 --to 0.05

Scales everything that is a length, in place (a .bak copy is kept unless --no-backup):
  PMX  vertex positions, SDEF C/R0/R1, bone positions and tail offsets, vertex-morph offsets, bone-morph
       translations, impulse-morph velocities, rigid body positions and sizes, joint positions and limits
  VMD  bone key translations, camera key distances and positions
  .fx/.fxsub (in the folders given)  the bone rest positions bmd2mmd writes for anchored materials
       (static const float3 M##_Origin) and jpa2pmx's UNITS constant
Normals, UVs, rotations, morph weights and materials are left alone. The sun (sun2pmx), flags (flags2pmx), the
wave, placed effects (jpaplace, baked or not) and the scene files hold more positions in their .fx than these:
rebuild those with the batch at the new --scale (they all come from scene.bin and a few game files).

PMX 2.0/2.1 only; a file that doesn't parse is left untouched and reported.
"""
import os, re, sys, struct, shutil, argparse


class Buf:
    def __init__(self, data):
        self.d = bytearray(data); self.o = 0

    def u(self, fmt):
        v = struct.unpack_from('<' + fmt, self.d, self.o); self.o += struct.calcsize('<' + fmt); return v

    def scale(self, n, k):
        """scale n consecutive float32 in place"""
        v = struct.unpack_from('<%df' % n, self.d, self.o)
        struct.pack_into('<%df' % n, self.d, self.o, *[x * k for x in v]); self.o += 4 * n

    def skip(self, n):
        self.o += n

    def text(self):
        n, = self.u('i'); self.o += n

    def idx(self, size):
        self.o += size


def rescale_pmx(data, k):
    b = Buf(data)
    if bytes(b.d[:4]) != b'PMX ':
        raise ValueError('not a PMX file')
    b.skip(4); ver, = b.u('f'); n, = b.u('B')
    g = b.u('%dB' % n)
    enc, nadd, vs, ts, ms, bs, mos, rs = g[:8]
    for _ in range(4):
        b.text()
    nv, = b.u('i')
    for _ in range(nv):
        b.scale(3, k); b.skip(12 + 8 + 16 * nadd)          # position; normal, uv, additional uv
        w, = b.u('B')
        if w == 0:
            b.idx(bs)
        elif w == 1:
            b.idx(2 * bs); b.skip(4)
        elif w == 2 or w == 4:
            b.idx(4 * bs); b.skip(16)
        elif w == 3:
            b.idx(2 * bs); b.skip(4); b.scale(9, k)           # SDEF C, R0, R1
        else:
            raise ValueError('unknown weight type %d' % w)
        b.skip(4)                                             # edge scale
    nf, = b.u('i'); b.skip(nf * vs)
    nt, = b.u('i')
    for _ in range(nt):
        b.text()
    nm, = b.u('i')
    for _ in range(nm):
        b.text(); b.text(); b.skip(16 + 12 + 4 + 12 + 1 + 16 + 4); b.idx(ts); b.idx(ts); b.skip(1)
        tf, = b.u('B'); b.skip(1) if tf else b.idx(ts)
        b.text(); b.skip(4)
    nb, = b.u('i')
    for _ in range(nb):
        b.text(); b.text(); b.scale(3, k); b.idx(bs); b.skip(4)
        fl, = b.u('H')
        if fl & 0x0001:
            b.idx(bs)
        else:
            b.scale(3, k)                                     # tail offset
        if fl & 0x0300:
            b.idx(bs); b.skip(4)
        if fl & 0x0400:
            b.skip(12)
        if fl & 0x0800:
            b.skip(24)
        if fl & 0x2000:
            b.skip(4)
        if fl & 0x0020:
            b.idx(bs); b.skip(8); nl, = b.u('i')
            for _ in range(nl):
                b.idx(bs); lim, = b.u('B')
                if lim:
                    b.skip(24)
    nmo, = b.u('i')
    for _ in range(nmo):
        b.text(); b.text(); b.skip(1); ty, = b.u('B'); c, = b.u('i')
        for _ in range(c):
            if ty == 0:
                b.idx(mos); b.skip(4)
            elif ty == 1:
                b.idx(vs); b.scale(3, k)
            elif ty == 2:
                b.idx(bs); b.scale(3, k); b.skip(16)
            elif 3 <= ty <= 7:
                b.idx(vs); b.skip(16)
            elif ty == 8:
                b.idx(ms); b.skip(1 + 16 + 12 + 4 + 12 + 16 + 4 + 16 + 16 + 16)
            elif ty == 9:
                b.idx(mos); b.skip(4)
            elif ty == 10:
                b.idx(rs); b.skip(1); b.scale(3, k); b.skip(12)
            else:
                raise ValueError('unknown morph type %d' % ty)
    nd, = b.u('i')
    for _ in range(nd):
        b.text(); b.text(); b.skip(1); c, = b.u('i')
        for _ in range(c):
            t, = b.u('B'); b.idx(bs if t == 0 else mos)
    nr, = b.u('i')
    for _ in range(nr):
        b.text(); b.text(); b.idx(bs); b.skip(1 + 2 + 1); b.scale(3, k); b.scale(3, k); b.skip(12 + 4 + 4 + 4 + 4 + 4 + 1)
    nj, = b.u('i')
    for _ in range(nj):
        b.text(); b.text(); b.skip(1); b.idx(rs); b.idx(rs); b.scale(3, k); b.skip(12); b.scale(6, k); b.skip(12 + 12 + 12 + 12)
    if b.o != len(b.d):
        raise ValueError('PMX did not parse to its end (%d of %d bytes): left unchanged' % (b.o, len(b.d)))
    return bytes(b.d), dict(vertices=nv, bones=nb, morphs=nmo, rigid=nr, joints=nj)


def rescale_vmd(data, k):
    b = Buf(data)
    hdr = bytes(b.d[:30])
    if not hdr.startswith(b'Vocaloid Motion Data'):
        raise ValueError('not a VMD file')
    b.skip(30 + 20)
    nb, = b.u('I')
    for _ in range(nb):
        b.skip(15 + 4); b.scale(3, k); b.skip(16 + 64)
    if b.o >= len(b.d):
        return bytes(b.d), dict(bone_keys=nb)
    nm, = b.u('I'); b.skip(nm * 23)
    nc = 0
    if b.o + 4 <= len(b.d):
        nc, = b.u('I')
        for _ in range(nc):
            b.skip(4); b.scale(1, k); b.scale(3, k); b.skip(12 + 24 + 4 + 1)
    return bytes(b.d), dict(bone_keys=nb, camera_keys=nc)


ORIGIN = re.compile(r'(static const float3 M\d+_Origin = float3\()([^)]*)(\))')
UNITS = re.compile(r'(static const float\s+UNITS = )([-\d.eE+]+)(;)')


def rescale_fx(text, k):
    n = [0]
    def org(m):
        n[0] += 1; return m.group(1) + ', '.join('%g' % (float(v) * k) for v in m.group(2).split(',')) + m.group(3)
    def uni(m):
        n[0] += 1; return m.group(1) + '%g' % (float(m.group(2)) * k) + m.group(3)
    return UNITS.sub(uni, ORIGIN.sub(org, text)), n[0]


def files(paths):
    for p in paths:
        if os.path.isdir(p):
            for root, ds, fs in os.walk(p):
                ds.sort()
                for f in sorted(fs):
                    if f.lower().endswith(('.pmx', '.vmd', '.fx', '.fxsub')):
                        yield os.path.join(root, f)
        else:
            yield p


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('paths', nargs='+')
    ap.add_argument('--factor', type=float)
    ap.add_argument('--from', dest='src', type=float, help='the scale the files were converted at (e.g. 0.125)')
    ap.add_argument('--to', dest='dst', type=float, help='the new scale (e.g. 0.05)')
    ap.add_argument('--no-backup', action='store_true')
    a = ap.parse_args(argv)
    k = a.factor if a.factor else (a.dst / a.src if a.src and a.dst else None)
    if not k:
        ap.error('give --factor, or --from and --to')
    bad = 0
    for f in files(a.paths):
        if f.lower().endswith(('.fx', '.fxsub')):
            text = open(f, encoding='utf-8', errors='surrogateescape').read()
            out, n = rescale_fx(text, k)
            if n:
                if not a.no_backup and not os.path.exists(f + '.bak'):
                    shutil.copy2(f, f + '.bak')
                open(f, 'w', encoding='utf-8', errors='surrogateescape', newline='').write(out)
                print('%s: x%g  %d position constant(s)' % (f, k, n))
            continue
        try:
            data = open(f, 'rb').read()
            out, info = (rescale_pmx if f.lower().endswith('.pmx') else rescale_vmd)(data, k)
            if not a.no_backup and not os.path.exists(f + '.bak'):
                shutil.copy2(f, f + '.bak')
            open(f, 'wb').write(out)
            print('%s: x%g  %s' % (f, k, ', '.join('%d %s' % (v, n.replace('_', ' ')) for n, v in info.items())))
        except (ValueError, struct.error) as e:
            bad += 1; print('%s: not changed (%s)' % (f, e))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
