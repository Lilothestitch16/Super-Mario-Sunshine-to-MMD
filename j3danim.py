"""J3D BTK (TTK1 texture-matrix animation) reader + Hermite evaluator."""
import struct, math
from j3d import be, read_name_table

def parse_btk(path):
    d = open(path, 'rb').read()
    assert d[:8] == b'J3D1btk1', 'not a BTK'
    o = 0x20
    assert d[o:o+4] == b'TTK1'
    loop, angmul, dur, ncomp, nS, nR, nT = be('BBHHHHH', d, o + 8)
    oA, oRemap, oName, oIdx, oCenter, oS, oR, oT = be('8I', d, o + 0x14)
    S = be('%df' % nS, d, o + oS); R = be('%dh' % nR, d, o + oR); T = be('%df' % nT, d, o + oT)
    rscale = (1 << angmul) * math.pi / 32768.0
    names = read_name_table(d, o + oName)
    nanim = ncomp // 3
    anims = []
    for i in range(nanim):
        texmtx = d[o + oIdx + i]
        center = be('3f', d, o + oCenter + i * 12)
        axes = {}
        for ax in range(3):
            base = o + oA + i * 54 + ax * 18
            comp = {}
            for ci, (cname, tab, sc) in enumerate((('scale', S, 1.0), ('rot', R, rscale), ('trans', T, 1.0))):
                cnt, idx, tan = be('3H', d, base + ci * 6)
                if cnt == 1:
                    keys = [(0.0, tab[idx] * sc, 0.0, 0.0)]
                else:
                    st = 3 if tan == 0 else 4
                    keys = []
                    for k in range(cnt):
                        v = tab[idx + k * st: idx + k * st + st]
                        tin = v[2] * sc; tout = (v[3] if st == 4 else v[2]) * sc
                        keys.append((float(v[0]), v[1] * sc, tin, tout))
                comp[cname] = keys
            axes['UVW'[ax]] = comp
        anims.append(dict(material=names[i], texmtx=texmtx, center=center, axes=axes))
    return dict(loop=loop, duration=dur, anims=anims)

def hermite(keys, t):
    if len(keys) == 1: return keys[0][1]
    if t <= keys[0][0]: return keys[0][1]
    for a, b in zip(keys, keys[1:]):
        if t <= b[0]:
            dt = b[0] - a[0]; u = (t - a[0]) / dt
            h1 = 2*u**3 - 3*u**2 + 1; h2 = -2*u**3 + 3*u**2; h3 = u**3 - 2*u**2 + u; h4 = u**3 - u**2
            return h1*a[1] + h2*b[1] + (h3*a[3] + h4*b[2]) * dt
    return keys[-1][1]


def _keys(tab, cnt, idx, tan, sc):
    if cnt == 1:
        return [(0.0, tab[idx] * sc, 0.0, 0.0)]
    st = 3 if tan == 0 else 4
    out = []
    for k in range(cnt):
        v = tab[idx + k * st: idx + k * st + st]
        out.append((float(v[0]), v[1] * sc, v[2] * sc, (v[3] if st == 4 else v[2]) * sc))
    return out


def parse_bck(path):
    """J3D BCK (ANK1 joint animation): per joint, per axis X/Y/Z: scale, rotation (radians), translation."""
    d = open(path, 'rb').read()
    assert d[:8] == b'J3D1bck1', 'not a BCK'
    o = 0x20
    assert d[o:o + 4] == b'ANK1'
    loop, angmul, dur, njoints, nS, nR, nT = be('BBHHHHH', d, o + 8)
    oA, oS, oR, oT = be('4I', d, o + 0x14)
    S = be('%df' % nS, d, o + oS); R = be('%dh' % nR, d, o + oR); T = be('%df' % nT, d, o + oT)
    rscale = (1 << angmul) * math.pi / 32768.0
    joints = []
    for j in range(njoints):
        axes = {}
        for ax in range(3):
            base = o + oA + j * 54 + ax * 18
            c = {}
            for ci, (name, tab, sc) in enumerate((('scale', S, 1.0), ('rot', R, rscale), ('trans', T, 1.0))):
                cnt, idx, tan = be('3H', d, base + ci * 6)
                c[name] = _keys(tab, cnt, idx, tan, sc)
            axes['XYZ'[ax]] = c
        joints.append(axes)
    return dict(loop=loop, duration=dur, joints=joints)
