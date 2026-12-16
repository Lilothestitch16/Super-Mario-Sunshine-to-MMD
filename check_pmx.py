import struct, sys, numpy as np
from PIL import Image, ImageDraw
def read_pmx(path):
    d = open(path,'rb').read(); o = 0
    assert d[:4] == b'PMX '; ver, = struct.unpack_from('<f', d, 4); n, = struct.unpack_from('<B', d, 8)
    g = d[9:9+n]; enc, nadd, vs, ts, ms, bs = g[:6]; o = 9+n
    def s():
        nonlocal o; l, = struct.unpack_from('<i', d, o); o += 4; t = d[o:o+l].decode('utf-16-le'); o += l; return t
    def i(sz, signed=True):
        nonlocal o; v, = struct.unpack_from('<'+({1:'b',2:'h',4:'i'} if signed else {1:'B',2:'H',4:'i'})[sz], d, o); o += sz; return v
    name = s(); s(); s(); s()
    nv, = struct.unpack_from('<i', d, o); o += 4
    P = []; C = []; UV=[]; N = []
    for _ in range(nv):
        v = struct.unpack_from('<8f', d, o); o += 32
        add = [struct.unpack_from('<4f', d, o+16*k) for k in range(nadd)]; o += 16*nadd
        wt = d[o]; o += 1; assert wt in (0, 1)
        if wt == 0: i(bs)
        else: i(bs); i(bs); o += 4
        o += 4
        P.append(v[:3]); N.append(v[3:6]); UV.append(v[6:8]); C.append(add[1] if len(add) > 1 else (1, 1, 1, 1))
    ni, = struct.unpack_from('<i', d, o); o += 4
    F = np.frombuffer(d, {1:'<u1',2:'<u2',4:'<i4'}[vs], ni, o).reshape(-1,3); o += ni*vs
    nt, = struct.unpack_from('<i', d, o); o += 4; texs = [s() for _ in range(nt)]
    nm, = struct.unpack_from('<i', d, o); o += 4; mats = []
    for _ in range(nm):
        mn = s(); s(); col = struct.unpack_from('<4f3ff3f', d, o); o += 16+12+4+12; fl = d[o]; o += 1; o += 16+4; ti = i(ts); i(ts); o += 1; sh = d[o]; o += 1
        if sh: toon = ('shared', d[o]); o += 1
        else: toon = ('tex', i(ts))
        s(); fc, = struct.unpack_from('<i', d, o); o += 4; mats.append((mn, ti, fc, fl, col, toon))
    nb, = struct.unpack_from('<i', d, o); o += 4
    for _ in range(nb):
        s(); s(); o += 12; i(bs); o += 4; fl, = struct.unpack_from('<H', d, o); o += 2
        o += bs if fl & 1 else 12
        if fl & 0x0300: o += bs + 4
        if fl & 0x0400: o += 12
        if fl & 0x0800: o += 24
        assert not fl & 0x2020, 'IK/external parent not expected'
    nmo, = struct.unpack_from('<i', d, o); o += 4
    morphs = []
    for _ in range(nmo):
        mn = s(); s(); panel = d[o]; typ = d[o + 1]; o += 2
        cnt, = struct.unpack_from('<i', d, o); o += 4
        tg = []; op = None; vals = [] if typ in (3, 4, 5, 6, 7) else ()
        for _ in range(cnt):
            if typ == 1:
                tg.append(i(vs, False)); o += 12
            elif typ in (3, 4, 5, 6, 7):        # UV morphs: vertex, vec4
                tg.append(i(vs, False)); vals.append(struct.unpack_from('<4f', d, o)); o += 16
            elif typ == 2:                      # bone morph: bone, translation, quaternion
                tg.append(i(bs)); o += 28
            else:
                assert typ == 8
                tg.append(i(ms)); op = d[o]; o += 1
                vals = struct.unpack_from('<28f', d, o); o += 112
        morphs.append((mn, panel, tg, op, vals))
    nf, = struct.unpack_from('<i', d, o); o += 4
    for _ in range(nf):
        s(); s(); o += 1; ne, = struct.unpack_from('<i', d, o); o += 4
        for _ in range(ne):
            t = d[o]; o += 1; i(bs if t == 0 else g[6])
    nr, = struct.unpack_from('<i', d, o); o += 4; nj, = struct.unpack_from('<i', d, o); o += 4
    assert o == len(d), (o, len(d))
    assert sum(m[2] for m in mats) == ni and F.max() < nv
    return dict(morphs=morphs, ver=ver, nadd=nadd, P=np.array(P), N=np.array(N), C=np.array(C), UV=np.array(UV), F=F, mats=mats, texs=texs, bones=nb)

def render(m, out, eye, target, fov=60, W=900, H=560, cull=True):
    P, C, F = m['P'], m['C'], m['F']
    f = np.array(target) - eye; f /= np.linalg.norm(f)
    r = np.cross([0,1,0], f); r /= np.linalg.norm(r); u = np.cross(f, r)   # left-handed basis
    rel = P - eye; x, y, z = rel@r, rel@u, rel@f
    k = 1/np.tan(np.radians(fov)/2)
    sx = W/2 + x/np.maximum(z,1e-3)*k*H/2; sy = H/2 - y/np.maximum(z,1e-3)*k*H/2
    tri = F; zt = z[tri].mean(1); vis = (z[tri] > 1).all(1)
    ax, ay = sx[tri[:,0]], sy[tri[:,0]]; bx, by = sx[tri[:,1]], sy[tri[:,1]]; cx, cy = sx[tri[:,2]], sy[tri[:,2]]
    area = (bx-ax)*(cy-ay) - (by-ay)*(cx-ax)   # >0 = clockwise on screen (y down)
    front = area > 0
    keep = vis & (front if cull else True)
    order = np.argsort(-zt[keep]); idx = np.nonzero(keep)[0][order]
    img = Image.new('RGB', (W,H), (40,40,60)); dr = ImageDraw.Draw(img)
    col = (np.clip(C[tri].mean(1)[:, :3], 0, 1)*255).astype(int)
    for t in idx:
        dr.polygon([(ax[t],ay[t]),(bx[t],by[t]),(cx[t],cy[t])], fill=tuple(col[t]))
    img.save(out)
    return front[vis].mean()

if __name__ == '__main__':
    m = read_pmx(sys.argv[1])
    print('PMX %.1f addUV=%d verts=%d tris=%d mats=%d texs=%d bones=%d' % (m['ver'], m['nadd'], len(m['P']), len(m['F']), len(m['mats']), len(m['texs']), m['bones']))
    print('bbox', m['P'].min(0).round(1), m['P'].max(0).round(1))
    print('AddUV2 (vertex color) range', m['C'].min(0).round(3), m['C'].max(0).round(3))
