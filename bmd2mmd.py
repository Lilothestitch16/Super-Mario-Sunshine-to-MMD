"""bmd2mmd: Super Mario Sunshine J3D (.bmd) -> PMX 2.0 + MME .fx/.fxsub

  * Geometry  -> PMX (BDEF1 per joint, left-handed, scaled)
       UV0      = GX TEX0
       AddUV1   = (TEX1.xy, TEX2.xy)
       AddUV2   = CLR0 vertex color RGBA (0..1)
       AddUV3   = CLR1 (only if the model has a second color set)
  * Textures  -> PNG (GX I4/I8/IA4/IA8/RGB565/RGB5A3/RGBA8/C4/C8/C14X2/CMPR)
  * MAT3      -> one .fxsub per material holding its decompiled TEV program,
                 texgens, color channels, alpha compare, blend/Z/cull state;
                 a thin .fx per material and one combined .fx that uses
                 MME `Subset` annotations to drive every material at once.
usage: python bmd2mmd.py model.bmd outdir [--scale 0.08] [--name NAME]
"""
import os, sys, math, struct, argparse, re
import numpy as np
from PIL import Image
import j3d, gxtex, j3danim, dds, btk_morph

# ======================================================================= PMX
class PMXWriter:
    def __init__(self):
        self.b = bytearray()

    def s(self, txt):
        e = txt.encode('utf-16-le'); self.b += struct.pack('<i', len(e)) + e

    def p(self, fmt, *v):
        self.b += struct.pack('<' + fmt, *v)

    def idx(self, size, v, signed=True):
        code = {1: 'b', 2: 'h', 4: 'i'}[size] if signed else {1: 'B', 2: 'H', 4: 'i'}[size]
        self.p(code, v)


def idx_size(n, vertex=False):
    if vertex:
        return 1 if n < 256 else 2 if n < 65536 else 4
    return 1 if n < 128 else 2 if n < 32768 else 4


def write_emd(path, whole=None, per_material=()):
    """MME effect-assignment file (INI). Placed next to the .pmx with the same base name,
    MME/nanoem apply it automatically when the model is loaded.  Paths are relative to the
    model's folder.  Obj = whole-model effect ("none" for none); Obj[n] = effect for material n."""
    L = ['[Info]', 'Version = 3', '', '[Effect]', 'Obj = %s' % (whole.replace('/', '\\') if whole else 'none')]
    for i, fx in per_material:
        L.append('Obj[%d] = %s' % (i, fx.replace('/', '\\')))
    open(path, 'w', encoding='ascii', newline='\r\n').write('\n'.join(L) + '\n')


def write_pmx(path, model):
    V = model['verts']; mats = model['materials']; bones = model['bones']; texs = model['textures']
    nadd = model['n_adduv']
    vs = idx_size(len(V['pos']), True); ts = idx_size(len(texs)); ms = idx_size(len(mats))
    bs = idx_size(len(bones))
    w = PMXWriter()
    w.b += b'PMX '; w.p('f', 2.0); w.p('B', 8)
    mos = idx_size(len(model.get('morphs', [])))
    w.p('8B', 0, nadd, vs, ts, ms, bs, mos, 1)
    w.s(model['name']); w.s(model['name']); w.s(model['comment']); w.s(model['comment'])
    n = len(V['pos'])
    w.p('i', n)
    pos, nrm, uv, add, bone = V['pos'], V['nrm'], V['uv'], V['add'], V['bone']
    for i in range(n):
        w.p('8f', *pos[i], *nrm[i], *uv[i])
        for k in range(nadd):
            w.p('4f', *add[k][i])
        if 'bone2' in V and V['bone2'][i] >= 0 and V['weight'][i] < 1.0:
            w.p('B', 1); w.idx(bs, int(bone[i])); w.idx(bs, int(V['bone2'][i])); w.p('f', float(V['weight'][i]))
        else:
            w.p('B', 0); w.idx(bs, int(bone[i]))
        w.p('f', 1.0)
    faces = model['faces']
    w.p('i', len(faces))  # faces is a flat index list
    fmt = {1: 'B', 2: 'H', 4: 'i'}[vs]
    w.b += np.asarray(faces, {1: '<u1', 2: '<u2', 4: '<i4'}[vs]).tobytes()
    w.p('i', len(texs))
    for t in texs:
        w.s(t)
    w.p('i', len(mats))
    for m in mats:
        w.s(m['name']); w.s(m['name_en'])
        w.p('4f', *m['diffuse']); w.p('3f', *m.get('specular', (0, 0, 0))); w.p('f', m.get('power', 5.0)); w.p('3f', *m['ambient'])
        # 0x02 = MMD ground shadow: always off (stage geometry and props shouldn't cast it)
        w.p('B', m['flags'] & ~0x02); w.p('4f', 0, 0, 0, 1); w.p('f', 0.0)
        w.idx(ts, m['tex']); w.idx(ts, -1); w.p('B', 0)
        if m.get('toon') is not None:          # individual toon (white for game-unlit materials)
            w.p('B', 0); w.idx(ts, m['toon'])
        else:
            w.p('B', 1); w.p('B', 0)  # shared toon 0 (toon01)
        w.s(m['memo']); w.p('i', m['nidx'])
    w.p('i', len(bones))
    for bi, bo in enumerate(bones):
        w.s(bo['name']); w.s(bo.get('name_en', bo['name']))
        w.p('3f', *bo['pos']); w.idx(bs, bo['parent']); w.p('i', 0)
        flags = bo.get('flags', 0x0002 | 0x0004 | 0x0008 | 0x0010)  # rot, move, visible, operable
        if 'local_axis' in bo:
            flags |= 0x0800
        w.p('H', flags)
        w.p('3f', *bo.get('tail', (0, 1, 0)))
        if 'local_axis' in bo:
            w.p('3f', *bo['local_axis'][0]); w.p('3f', *bo['local_axis'][1])
    morphs = model.get('morphs', [])
    w.p('i', len(morphs))
    for mo in morphs:
        # material morph (type 8): every offset is a no-op multiply unless given; MME effects
        # read the morph weight through CONTROLOBJECT for things PMX can't express
        if mo.get('type', 8) == 2:      # bone morph: offsets = (bone index, translation xyz, quaternion xyzw)
            w.s(mo['name']); w.s(mo.get('name_en', mo['name'])); w.p('B', mo.get('panel', 4)); w.p('B', 2)
            w.p('i', len(mo['offsets']))
            for bi, t, q in mo['offsets']:
                w.idx(bs, int(bi)); w.p('3f', *t); w.p('4f', *q)
            continue
        if mo.get('type', 8) in (3, 4, 5, 6, 7):   # UV morph (3 = UV, 4-7 = additional UV1-4): offsets = (vertex, (x, y, z, w))
            w.s(mo['name']); w.s(mo.get('name_en', mo['name'])); w.p('B', mo.get('panel', 4)); w.p('B', mo['type'])
            w.p('i', len(mo['offsets']))
            vfmt = {1: 'B', 2: 'H', 4: 'i'}[vs]
            for vi, d4 in mo['offsets']:
                w.p(vfmt, int(vi)); w.p('4f', *d4)
            continue
        if mo.get('type', 8) == 1:      # vertex morph
            w.s(mo['name']); w.s(mo.get('name_en', mo['name'])); w.p('B', mo.get('panel', 4)); w.p('B', 1)
            w.p('i', len(mo['offsets']))
            vfmt = {1: 'B', 2: 'H', 4: 'i'}[vs]
            for vi, dv in mo['offsets']:
                w.p(vfmt, int(vi)); w.p('3f', *dv)
            continue
        w.s(mo['name']); w.s(mo.get('name_en', mo['name'])); w.p('B', mo.get('panel', 4)); w.p('B', 8)
        w.p('i', len(mo['materials']))
        dmul = mo.get('diffuse_mul', (1, 1, 1, 1))     # hide morphs: alpha x0, so plain MMD (no MME) hides it as well
        emul = mo.get('edge_mul', (1, 1, 1, 1))
        for mi in mo['materials']:
            w.idx(ms, mi); w.p('B', 0)
            w.p('4f', *dmul); w.p('3f', 1, 1, 1); w.p('f', 1); w.p('3f', 1, 1, 1)
            w.p('4f', *emul); w.p('f', 1); w.p('4f', 1, 1, 1, 1); w.p('4f', 1, 1, 1, 1); w.p('4f', 1, 1, 1, 1)
    frames = model.get('frames')
    if frames is not None:
        w.p('i', 2 + len(frames))
        w.s('Root'); w.s('Root'); w.p('B', 1); w.p('i', 1); w.p('B', 0); w.idx(bs, 0)
        w.s('表情'); w.s('Exp'); w.p('B', 1); w.p('i', len(morphs))
        for k in range(len(morphs)):
            w.p('B', 1); w.idx(mos, k)
        for fname, fen, items in frames:
            w.s(fname); w.s(fen); w.p('B', 0); w.p('i', len(items))
            for bi in items:
                w.p('B', 0); w.idx(bs, bi)
        w.p('i', 0); w.p('i', 0)
        open(path, 'wb').write(w.b)
        return
    w.p('i', 3 if len(bones) > 1 else 2)  # display frames
    w.s('Root'); w.s('Root'); w.p('B', 1); w.p('i', 1); w.p('B', 0); w.idx(bs, 0)
    w.s('表情'); w.s('Exp'); w.p('B', 1); w.p('i', len(morphs))
    for k in range(len(morphs)):
        w.p('B', 1); w.idx(mos, k)
    if len(bones) > 1:
        w.s('Bones'); w.s('Bones'); w.p('B', 0); w.p('i', len(bones) - 1)
        for bi in range(1, len(bones)):
            w.p('B', 0); w.idx(bs, bi)
    w.p('i', 0); w.p('i', 0)  # rigid bodies, joints
    open(path, 'wb').write(w.b)


# ======================================================================= geometry
def tri_list(typ, n):
    if typ == 0x90:
        return [(i, i + 1, i + 2) for i in range(0, n - 2, 3)]
    if typ == 0x98:  # strip
        return [((i, i + 1, i + 2) if i % 2 == 0 else (i + 1, i, i + 2)) for i in range(n - 2)]
    if typ == 0xA0:  # fan
        return [(0, i + 1, i + 2) for i in range(n - 2)]
    return []  # quads/lines/points unused in SMS map data


DEFAULT_SCALE = 0.05     # game units -> MMD units (all the tools' default: Delfino Plaza ~ 1000 MMD units across)
SUN_DIR_GAME = np.array([200000.0, 500000.0, 200000.0])   # scene.bin 太陽（オブジェクト）
SUN_COLOR = np.array([1.0, 1.0, 1.0])
SPEC_SHININESS = 50.0   # TLightCommon::mShininess (src/MarioUtil/LightUtil.cpp): GXInitLightShininess(GX_LIGHT2, 50)


SPEC_MMD_POWER = 25.0   # MMD specular power closest to the GX shininess-50 lobe near its peak


def spec_attn(x, s):
    """GX specular attenuation set up by GXInitLightShininess(s): x^2 / (s/2 + (1 - s/2) x^2)."""
    return np.clip(x * x / np.maximum(s / 2 + (1 - s / 2) * x * x, 1e-6), 0, 1)


def bake_channels(bmd, V, shape_material, sun_dir=SUN_DIR_GAME, sun_color=SUN_COLOR):
    """Per-vertex GX colour channels 0/1 for each vertex's material, lit by the game sun."""
    L = np.array([1, 1, -1.0]) * sun_dir; L = L / np.linalg.norm(L)
    n = len(V['pos'])
    ch0 = np.ones((n, 4)); ch1 = np.ones((n, 4))
    ndl = V['nrm'] @ L
    has_c1 = 12 in bmd.vtx
    for si in np.unique(V['shape']):
        m = bmd.materials[shape_material[si]]
        vid = np.nonzero(V['shape'] == si)[0]
        res = []
        for ci in range(4):
            k = ci // 2; comp = slice(3, 4) if ci % 2 else slice(0, 3)
            ch = m['chans'][ci]
            if ch is None or k >= m['chancount']:
                res.append(np.ones((len(vid), 1 if ci % 2 else 3))); continue
            vc = V['clr1'][vid] if (k == 1 and has_c1) else V['clr0'][vid]
            mat = vc[:, comp] if ch['matsrc'] else np.tile(np.array(m['matcolor'][k], float)[comp] / 255, (len(vid), 1))
            if ch['enable']:
                amb = vc[:, comp] if ch['ambsrc'] else np.tile(np.array(m['ambcolor'][k], float)[comp] / 255, (len(vid), 1))
                d = ndl[vid].copy()
                if ch['diffusefn'] == 2: d = np.maximum(d, 0)
                elif ch['diffusefn'] == 0: d = np.ones_like(d)
                if ch['attnfn'] == 0:
                    # GX_AF_SPEC: attn = poly(N.H) with GXInitLightShininess; a bake has no camera, so H = L
                    # (the highlight as seen from the sun).  The .fx default for these channels is live (real camera).
                    x = np.where(ndl[vid] >= 0, np.maximum(ndl[vid], 0), 0)
                    att = spec_attn(x, SPEC_SHININESS)
                else:
                    att = np.ones_like(d)   # spot/none: the sun is effectively at infinity
                # light slots: 0 = sun, 1 = sub-sun (black in scene.bin), 2 = specular sun
                slots = [(0, sun_color), (2, sun_color)]
                diff = np.zeros((len(vid), 1 if ci % 2 else 3))
                for slot, col in slots:
                    if ch['litmask'] & (1 << slot):
                        diff += (d * att)[:, None] * (col[comp] if not ci % 2 else np.ones(1))
                val = mat * np.clip(amb + diff, 0, 1)
            else:
                val = mat
            res.append(val)
        ch0[vid] = np.column_stack([res[0], res[1]]); ch1[vid] = np.column_stack([res[2], res[3]])
    return np.clip(ch0, 0, 1), np.clip(ch1, 0, 1)


def _vertex_matrix(bmd, drw):
    """GX position matrix of a DRW1 entry and the PMX bone that should own the vertex.
    Rigid entries: the joint's world matrix (vertex stored in joint space).
    Envelope entries: sum(w_i * JointWorld_i * InvBind_i) (vertex stored in bind-pose model space)."""
    weighted, ji = bmd.drw[drw]
    if not weighted:
        return bmd.joint_world[ji], ji
    env = bmd.evp[ji]
    M = np.zeros((4, 4))
    for j, w in env:
        M += w * (bmd.joint_world[j] @ bmd.evp_ibm.get(j, np.eye(4)))
    return M, max(env, key=lambda t: t[1])[0]


def normal_matrix(M3):
    """GX lights with the inverse-transpose of the position matrix (J3D's normal matrix)."""
    return np.linalg.inv(M3).T


def smooth_normals(pos, tris, crease_deg=60.0, fixed=None, fixed_nrm=None, eps=1e-4):
    """Smooth vertex normals for geometry the BMD gives no normals for.
    Faces around each welded position (UV / colour / shape seams ignored) are grouped into
    smoothing clusters: two faces join when they meet at less than crease_deg (transitively).
    Every vertex of a cluster gets the same angle-weighted normal, so coincident vertices never
    disagree.  If a cluster touches vertices with BMD normals (fixed), it adopts their average,
    so generated and game normals meet without a seam."""
    a, b, c = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    fn = np.cross(b - a, c - a)          # front-facing for PMX clockwise-front
    fl = np.linalg.norm(fn, axis=1); ok = fl > 1e-12
    fu = np.zeros_like(fn); fu[ok] = fn[ok] / fl[ok, None]

    def ang(p, q, r):
        u = q - p; v = r - p
        cu = np.einsum('ij,ij->i', u, v) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-20)
        return np.arccos(np.clip(cu, -1, 1))
    w = np.stack([ang(a, b, c), ang(b, c, a), ang(c, a, b)], 1) * ok[:, None]
    key = np.round(pos / eps).astype(np.int64)
    _, wid = np.unique(key, axis=0, return_inverse=True); wid = wid.ravel()
    cv = tris.ravel(); cf = np.repeat(np.arange(len(tris)), 3); cw = w.ravel()
    cok = cw > 0
    cv, cf, cw = cv[cok], cf[cok], cw[cok]
    cn = fu[cf]
    cwid = wid[cv]
    order = np.argsort(cwid, kind='stable')
    bounds = np.flatnonzero(np.diff(cwid[order])) + 1
    cosc = np.cos(np.radians(min(crease_deg, 180.0)))
    if fixed is None:
        fixed = np.zeros(len(pos), bool)
    out = np.zeros_like(pos)
    vote = {}   # vertex -> (best weight, normal)
    corner_n = np.zeros((len(tris) * 3, 3))      # cluster normal of every triangle corner
    corner_idx = np.flatnonzero(cok)
    for grp in np.split(order, bounds):
        k = len(grp)
        # union-find over the corners at this position
        par = list(range(k))

        def find(x):
            while par[x] != x:
                par[x] = par[par[x]]; x = par[x]
            return x
        if crease_deg >= 180:
            lab = np.zeros(k, int)
        else:
            G = cn[grp] @ cn[grp].T >= cosc
            ii, jj = np.nonzero(np.triu(G, 1))
            for i, j in zip(ii, jj):
                ri, rj = find(i), find(j)
                if ri != rj:
                    par[ri] = rj
            lab = np.array([find(i) for i in range(k)])
        for L in np.unique(lab):
            sel = grp[lab == L]
            n = (cn[sel] * cw[sel, None]).sum(0)
            fv = cv[sel][fixed[cv[sel]]]
            if len(fv) and fixed_nrm is not None:
                n = fixed_nrm[fv].sum(0)          # meet the game's own normals seamlessly
            ln = np.linalg.norm(n)
            if ln < 1e-20:
                continue
            n = n / ln
            corner_n[corner_idx[sel]] = n
            # a vertex whose corners fall in several clusters takes the heaviest one
            for v in np.unique(cv[sel]):
                wv = cw[sel][cv[sel] == v].sum()
                if wv > vote.get(v, (-1, None))[0]:
                    vote[v] = (wv, n)
    for v, (_, n) in vote.items():
        out[v] = n
    bad = np.linalg.norm(out, axis=1) < 1e-20
    out[bad] = (0, 1, 0)                       # only on degenerate triangles: point up
    return out, corner_n


def build_geometry(bmd, scale, normalize_normals=False, smooth_angle=60.0):
    """Vertices per (shape, attribute indices, matrix).  Normals are the BMD's own VTX1 normals,
    decoded exactly as the GX hardware does, transformed by the inverse-transpose of the vertex
    matrix and mirrored into MMD space.  Their length is kept (GX does not renormalise), unless
    normalize_normals.  Models without a normal stream get smooth face normals (flagged)."""
    vtx = bmd.vtx
    P = vtx[9]; N = vtx.get(10); C0 = vtx.get(11); C1 = vtx.get(12)
    T = [vtx.get(13 + i) for i in range(8)]
    keymap = {}
    pos, nrm, uv, uv1, clr0, clr1, bone, has_n, vshape, nidx = [], [], [], [], [], [], [], [], [], []
    shape_tris = {}
    mcache = {}
    for si, sh in enumerate(bmd.shapes):
        tris = []
        cur = [0] * 10
        for pk in sh['packets']:
            for k, m in enumerate(pk['matrices']):
                if m != 0xFFFF:
                    cur[k] = m
            for typ, verts in pk['prims']:
                ids = []
                for v in verts:
                    mslot = v.get(0, 0) // 3
                    drw = cur[mslot]
                    if drw not in mcache:
                        M, ji = _vertex_matrix(bmd, drw)
                        mcache[drw] = (M, normal_matrix(M[:3, :3]), ji)
                    M, NM, ji = mcache[drw]
                    key = (si, v[9], v.get(10, -1), v.get(11, -1), v.get(12, -1),
                           v.get(13, -1), v.get(14, -1), v.get(15, -1), drw)   # per shape: baked lighting is per material
                    vi = keymap.get(key)
                    if vi is None:
                        vi = len(pos); keymap[key] = vi
                        p = M @ np.r_[P[v[9]], 1.0]
                        pos.append(p[:3])
                        if N is not None and 10 in v:
                            n0 = N[v[10]]
                            nn = NM @ n0
                            ln = np.linalg.norm(nn)
                            if ln > 0:
                                nn = nn * (np.linalg.norm(n0) / ln)   # direction from the normal matrix, GX length kept
                            nrm.append(nn); has_n.append(True); nidx.append(v[10])
                        else:
                            nrm.append(np.zeros(3)); has_n.append(False); nidx.append(-1)
                        uv.append(T[0][v[13]] if 13 in v else (0, 0))
                        t1 = T[1][v[14]] if 14 in v else (0, 0)
                        t2 = T[2][v[15]] if 15 in v else (0, 0)
                        uv1.append((*t1, *t2)); vshape.append(si)
                        clr0.append(C0[v[11]] if 11 in v else (1, 1, 1, 1))
                        clr1.append(C1[v[12]] if 12 in v else (1, 1, 1, 1))
                        bone.append(ji)
                    ids.append(vi)
                for a, b, c in tri_list(typ, len(ids)):
                    if ids[a] != ids[b] and ids[b] != ids[c] and ids[a] != ids[c]:
                        tris.append((ids[a], ids[b], ids[c]))
        shape_tris[si] = tris
    pos = np.array(pos); nrm = np.array(nrm); has_n = np.array(has_n)
    # GX(right-handed) -> PMX(left-handed): mirror Z
    pos = pos * np.array([1, 1, -1]) * scale
    nrm = nrm * np.array([1, 1, -1])
    alltris = np.array([t for ts in shape_tris.values() for t in ts])
    # decide winding by comparing geometric normal with authored normals
    flip = False
    if has_n.any():
        a, b, c = pos[alltris[:, 0]], pos[alltris[:, 1]], pos[alltris[:, 2]]
        gn = np.cross(b - a, c - a)
        vn = nrm[alltris].sum(1)
        ok = has_n[alltris].all(1)
        agree = (np.einsum('ij,ij->i', gn[ok], vn[ok]) > 0).mean()
        # PMX/D3D left-handed, clockwise-front: cross(b-a,c-a) points TOWARD the viewer,
        # i.e. it must agree with the authored normal. Flip only if most disagree.
        flip = agree < 0.5
        print('  winding check: %.1f%% of normals agree with CCW-right-handed cross' % (agree * 100))
    if flip:
        shape_tris = {k: [(a, c, b) for a, b, c in v] for k, v in shape_tris.items()}
    # Shapes without a VTX1 normal stream (the game never lights them): smooth normals welded by
    # position across UV / colour / shape seams, angle-weighted, with a crease angle.
    if not has_n.all():
        tt = np.array([t for ts in shape_tris.values() for t in ts])
        fn_ = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-20)
        sn, corner_n = smooth_normals(pos, tt, smooth_angle, fixed=has_n, fixed_nrm=fn_)
        nrm[~has_n] = sn[~has_n]
        # a generated-normal vertex that sits on a crease (its triangles fall in different smoothing
        # clusters) is split into one copy per cluster, so both sides keep their own smooth normal
        extra = {}
        cv = tt.ravel()
        newtris = tt.copy().ravel()
        nsplit = 0
        for ci in range(len(cv)):
            v = cv[ci]
            if has_n[v]:
                continue
            cn_ = corner_n[ci]
            if not cn_.any() or np.abs(cn_ - nrm[v]).max() < 1e-6:
                continue
            k = (v, tuple(np.round(cn_, 6)))
            if k not in extra:
                extra[k] = len(pos) + len(extra); nsplit += 1
            newtris[ci] = extra[k]
        if extra:
            src = np.array([k[0] for k in sorted(extra, key=extra.get)])
            newn = np.array([k[1] for k in sorted(extra, key=extra.get)])
            pos = np.vstack([pos, pos[src]]); nrm = np.vstack([nrm, newn]); has_n = np.r_[has_n, has_n[src]]
            uv = list(uv) + [uv[i] for i in src]; uv1 = list(uv1) + [uv1[i] for i in src]
            clr0 = list(clr0) + [clr0[i] for i in src]; clr1 = list(clr1) + [clr1[i] for i in src]
            bone = list(bone) + [bone[i] for i in src]; vshape = list(vshape) + [vshape[i] for i in src]
            nidx = list(nidx) + [nidx[i] for i in src]
            newtris = newtris.reshape(-1, 3)
            k = 0
            for si in shape_tris:          # same order as tt
                m = len(shape_tris[si])
                shape_tris[si] = [tuple(int(x) for x in t) for t in newtris[k:k + m]]
                k += m
            print('  normals: %d vertices split along creases of the generated smooth normals' % nsplit)
    if has_n.any():
        L = np.linalg.norm(nrm[has_n], axis=1)
        print('  normals: %d/%d vertices use the BMD normals (VTX1 %s), length %.4f..%.4f%s; rest smooth-generated (crease %g deg)' % (
            has_n.sum(), len(has_n), bmd.vtx_formats.get(10), L.min(), L.max(),
            ', renormalised' if normalize_normals else '', smooth_angle))
    else:
        print('  normals: BMD has no normal stream; smooth normals generated (welded, crease %g deg)' % smooth_angle)
    if normalize_normals:
        l = np.linalg.norm(nrm, axis=1, keepdims=True); l[l == 0] = 1
        nrm = nrm / l
    return dict(pos=pos, nrm=nrm, uv=np.array(uv, float), uv1=np.array(uv1, float),
                clr0=np.array(clr0, float), clr1=np.array(clr1, float), bone=np.array(bone), shape=np.array(vshape),
                has_n=has_n, nidx=np.array(nidx), has_clr1=12 in vtx), shape_tris


# ======================================================================= TEV -> HLSL
CC = ['prev.rgb', 'prev.aaa', 'r0.rgb', 'r0.aaa', 'r1.rgb', 'r1.aaa', 'r2.rgb', 'r2.aaa',
      'tex.rgb', 'tex.aaa', 'ras.rgb', 'ras.aaa', 'float3(1,1,1)', 'float3(0.5,0.5,0.5)', 'kon.rgb', 'float3(0,0,0)']
CA = ['prev.a', 'r0.a', 'r1.a', 'r2.a', 'tex.a', 'ras.a', 'kon.a', '0.0']
GX_CC = ['CPREV', 'APREV', 'C0', 'A0', 'C1', 'A1', 'C2', 'A2', 'TEXC', 'TEXA', 'RASC', 'RASA', 'ONE', 'HALF', 'KONST', 'ZERO']
GX_CA = ['APREV', 'A0', 'A1', 'A2', 'TEXA', 'RASA', 'KONST', 'ZERO']
REG = ['prev', 'r0', 'r1', 'r2']
GX_REG = ['PREV', 'REG0', 'REG1', 'REG2']
BIAS = ['', ' + 0.5', ' - 0.5']
SCALE = ['', ' * 2.0', ' * 4.0', ' * 0.5']
GX_BIAS = ['0', '+0.5', '-0.5']; GX_SCALE = ['1', '2', '4', '0.5']
CMP_NAMES = {8: 'R8_GT', 9: 'R8_EQ', 10: 'GR16_GT', 11: 'GR16_EQ', 12: 'BGR24_GT', 13: 'BGR24_EQ', 14: 'RGB8_GT', 15: 'RGB8_EQ'}
KSEL_FRAC = {0: '1.0', 1: '0.875', 2: '0.75', 3: '0.625', 4: '0.5', 5: '0.375', 6: '0.25', 7: '0.125'}
CHAN = {0: 'COLOR0', 1: 'COLOR1', 2: 'ALPHA0', 3: 'ALPHA1', 4: 'COLOR0A0', 5: 'COLOR1A1', 6: 'COLOR_ZERO', 7: 'ALPHA_BUMP', 8: 'ALPHA_BUMPN', 0xFF: 'COLOR_NULL'}
CMP_FN = ['false', '({a} < {r})', '({a} == {r})', '({a} <= {r})', '({a} > {r})', '({a} != {r})', '({a} >= {r})', 'true']
GX_CMP = ['NEVER', 'LESS', 'EQUAL', 'LEQUAL', 'GREATER', 'NEQUAL', 'GEQUAL', 'ALWAYS']
D3D_Z = ['NEVER', 'LESS', 'EQUAL', 'LESSEQUAL', 'GREATER', 'NOTEQUAL', 'GREATEREQUAL', 'ALWAYS']
SRC_BL = ['ZERO', 'ONE', 'DESTCOLOR', 'INVDESTCOLOR', 'SRCALPHA', 'INVSRCALPHA', 'DESTALPHA', 'INVDESTALPHA']
DST_BL = ['ZERO', 'ONE', 'SRCCOLOR', 'INVSRCCOLOR', 'SRCALPHA', 'INVSRCALPHA', 'DESTALPHA', 'INVDESTALPHA']
TG_SRC = {0: 'POS', 1: 'NRM', 2: 'BINRM', 3: 'TANGENT', **{4 + i: 'TEX%d' % i for i in range(8)},
          **{12 + i: 'TEXCOORD%d' % i for i in range(7)}, 19: 'COLOR0', 20: 'COLOR1'}
WRAP = ['CLAMP', 'WRAP', 'MIRROR']


def f(v):
    return ('%.6f' % v).rstrip('0').rstrip('.') if '.' in '%.6f' % v else '%g' % v


def fv(vals):
    return 'float%d(%s)' % (len(vals), ', '.join(f(x) for x in vals))


def konst_expr(sel, alpha=False):
    if sel in KSEL_FRAC:
        v = KSEL_FRAC[sel]
        return v if alpha else 'float3(%s,%s,%s)' % (v, v, v)
    if 0x0C <= sel <= 0x0F:
        k = sel - 0x0C
        return 'K%d.a' % k if alpha else 'K%d.rgb' % k
    if 0x10 <= sel <= 0x1F:
        k = (sel - 0x10) % 4; c = 'rgba'[(sel - 0x10) // 4]
        return 'K%d.%s' % (k, c) if alpha else 'K%d.%s%s%s' % (k, c, c, c)
    return '1.0' if alpha else 'float3(1,1,1)'


def texmtx_2x3(tm):
    """J3D 'basic' SRT texture matrix (scale/rotate about center, then translate)."""
    sx, sy = tm['scale']; r = tm['rot']; tx, ty = tm['trans']; cx, cy = tm['center'][:2]
    c, s = math.cos(r), math.sin(r)
    m00, m01 = sx * c, -sx * s
    m10, m11 = sy * s, sy * c
    m02 = tx + cx - (m00 * cx + m01 * cy)
    m12 = ty + cy - (m10 * cx + m11 * cy)
    return (m00, m01, m02), (m10, m11, m12)


MAP_MODES = {0: 'none', 1: 'envmap_basic', 2: 'projmap_basic', 3: 'viewprojmap_basic', 6: 'envmap_old',
             7: 'envmap', 8: 'projmap', 9: 'viewprojmap', 10: 'envmap_old_effect', 11: 'envmap_effect'}


def pre_anchor_call():
    """optional step before the billboard: SMS_PRE_ANCHOR(pos) (sun2pmx: undo the scale morph, the effect scales)"""
    return ['#ifdef SMS_PRE_ANCHOR', '    SMS_PRE_ANCHOR(In.Pos);', '#endif']


def anchor_call(P):
    """optional per-model placement after the billboard (sun2pmx: sun parts placed relative to the camera).
    A model's <name>_billboard.fxsub may define SMS_ANCHOR(pos, nrm, origin, restpos); default: nothing."""
    return ['#ifdef SMS_ANCHOR', '    SMS_ANCHOR(In.Pos, In.Normal, %sOrigin, SMS_RestPos);' % P, '#endif']


def hermite_hlsl(name, keys):
    if len(keys) == 1:
        return 'float %s(float f) { return %s; }' % (name, f(keys[0][1]))
    L = ['float %s(float f)' % name, '{']
    for a, c in zip(keys, keys[1:]):
        L.append('    if (f < %s) return SMS_Hermite(f, %s, %s);' % (f(c[0]), fv(a), fv(c)))
    L.append('    return %s;' % f(keys[-1][1]))
    L.append('}')
    return '\n'.join(L)


def btk_hlsl(P, k, an):
    ax = an['axes']; n = '%sA%d_' % (P, k)
    L = ['// BTK texture-matrix animation for TEXMTX%d (Hermite keys: frame, value, tanIn, tanOut)' % k]
    for comp, axis, fn in (('scale', 'U', 'SU'), ('scale', 'V', 'SV'), ('rot', 'W', 'RW'), ('trans', 'U', 'TU'), ('trans', 'V', 'TV')):
        L.append(hermite_hlsl(n + fn, ax[axis][comp]))
    L.append('void %sAnimTexMtx%d(float f, out float3 row0, out float3 row1)' % (P, k))
    L.append('{')
    L.append('    SMS_SRT(float2(%sSU(f), %sSV(f)), %sRW(f), float2(%sTU(f), %sTV(f)), %s, row0, row1);' % (n, n, n, n, n, fv(an['center'][:2])))
    L.append('}')
    L.append('')
    return L


def uses_konst_alpha(m, k):
    """True if any TEV stage consumes register Kk's alpha (colour sel K_A as KONST input,
    or alpha sel K_A / colour sel Kk-as-alpha with an alpha KONST input)."""
    ka = 0x1C + k
    for st in m['stages']:
        if 14 in st['c_in'] and st['kcsel'] == ka:
            return True
        if 6 in st['a_in'] and st['kasel'] in (ka, 0x0C + k):
            return True
    return False


def safe_ident(s):
    return re.sub(r'[^A-Za-z0-9_]', '_', s)


class MatGen:
    def __init__(self, bmd, mi, pmx_index, tex_files, anims=None, kalpha_morphs=(), prefix=None, bb=None, uvmorph=(),
                 hide_morphs=(), brk=None, origin=(0.0, 0.0, 0.0)):
        self.brk = brk          # (duration, [BRK anims of this material]) - TEV colour register animation
        self.origin = origin    # rest position of this material's bone (MMD units), for SMS_ANCHOR
        self.hide_morphs = list(hide_morphs)   # PMX material morph names that hide this material (CONTROLOBJECT weight)
        self.uvmorph = set(uvmorph)   # texture matrices animated by UV morphs: the shader applies identity for them
        self.kalpha_morphs = [(k, n) for k, n in kalpha_morphs if uses_konst_alpha(bmd.materials[mi], k)]
        self.anims = anims or {}   # texmtx index -> BTK anim
        self.uses_scene = False
        self.anim_duration = 0
        self.bmd = bmd; self.m = bmd.materials[mi]; self.mi = mi
        self.pmx_index = pmx_index; self.tex_files = tex_files
        self.P = prefix or 'M%02d_' % mi
        self.bb = bb      # dict(bone=PMX bone name, macro=SMS_BB_<bone>, rest=3x3 joint axes, game=str)
        self.notes = []

    # ---------------------------------------------------------------- texgen
    def texgen_code(self):
        m = self.m; out = []; dis = []
        for i, tg in enumerate(m['texgens']):
            src = TG_SRC.get(tg['src'], '?%d' % tg['src'])
            if src == 'TEX0': s = 'In.Tex.xy'
            elif src == 'TEX1': s = 'In.AddUV1.xy'
            elif src == 'TEX2': s = 'In.AddUV4.xy'
            elif src == 'NRM': s = 'In.Normal.xy'
            elif src == 'POS': s = 'In.Pos.xz'
            elif src.startswith('TEXCOORD'): s = 'tc[%d]' % int(src[8:])
            elif src == 'COLOR0': s = 'In.AddUV2.rg'
            else:
                s = 'float2(0,0)'; self.notes.append('texgen%d source %s not available in PMX; using 0' % (i, src))
            if tg['type'] == 10:
                # GX_TG_SRTG: s,t = red/green of the *lit* colour channel (toon-ramp lookups)
                s = 'Out.Clr1.rg' if src == 'COLOR1' else 'Out.Clr0.rg'
                self.notes = [n for n in self.notes if not n.startswith('texgen%d source' % i)]
            line = '    tc[%d] = %s;' % (i, s)
            mtxdesc = 'IDENTITY'
            if tg['mtx'] != 60 and 30 <= tg['mtx'] < 60:
                k = (tg['mtx'] - 30) // 3
                tm = m['texmtx'][k] if k < len(m['texmtx']) else None
                if tm is not None:
                    mode = tm['info'] & 0x3F
                    r0, r1 = texmtx_2x3(tm)
                    mtxdesc = 'TEXMTX%d [%s] S=(%s,%s) R=%.1fdeg T=(%s,%s) C=(%s,%s)' % (
                        k, MAP_MODES.get(mode, mode), f(tm['scale'][0]), f(tm['scale'][1]), math.degrees(tm['rot']),
                        f(tm['trans'][0]), f(tm['trans'][1]), f(tm['center'][0]), f(tm['center'][1]))
                    if mode in (1, 6, 7, 10, 11):
                        line = '    tc[%d] = SMS_EnvMapUV(In.Normal);' % i
                    elif mode in (2, 3, 8, 9):
                        line = '    tc[%d] = SMS_ProjMapUV(Out.Pos);' % i
                        self.notes.append('texgen%d uses projection mapping; approximated with screen-space UV' % i)
                    if k in self.anims:
                        line += '\n    { float3 r0, r1; %sAnimTexMtx%d(SMS_AnimFrame(%d), r0, r1);' % (self.P, k, self.anims[k]['duration'])
                        line += '\n      tc[%d] = SMS_TexMtx(tc[%d], r0, r1, %sTexScroll%d); }' % (i, i, self.P, k)
                        mtxdesc += '  + BTK animation (%d frames)' % self.anims[k]['duration']
                    elif k in self.uvmorph:
                        line += '\n    tc[%d] = SMS_TexMtx(tc[%d], float3(1,0,0), float3(0,1,0), %sTexScroll%d);' % (i, i, self.P, k)
                        mtxdesc += '  -> BTK animation is in the PMX UV morphs (identity here)'
                    else:
                        line += '\n    tc[%d] = SMS_TexMtx(tc[%d], %s, %s, %sTexScroll%d);' % (
                            i, i, fv(r0), fv(r1), self.P, k)
            out.append(line)
            tname = {0: 'MTX3x4', 1: 'MTX2x4', 10: 'SRTG'}.get(tg['type'], 'type%d' % tg['type'])
            dis.append('  TEXGEN%d: %s(%s) * %s' % (i, tname, src, mtxdesc))
        return out, dis

    # ---------------------------------------------------------------- color channels
    def chan_code(self):
        """Light channels 0/1. Three sources, picked per channel in MMEffect:
        0 = baked (AddUV1.zw+AddUV4.zw / AddUV3, lit by the game's sun), 1 = live MMD light, 2 = unlit."""
        m = self.m; dis = []
        labels = ['COLOR0', 'ALPHA0', 'COLOR1', 'ALPHA1']
        live, unlit = [], []
        for ci in range(4):
            ch = m['chans'][ci]
            if ch is None or ci // 2 >= m['chancount']:
                one = '1.0' if ci % 2 else 'float3(1,1,1)'
                live.append(one); unlit.append(one); continue
            sw = '.a' if ci % 2 else '.rgb'
            vc = 'vc0' if ci < 2 else 'vc1'
            k = ci // 2
            mc = m['matcolor'][k]; ac = m['ambcolor'][k]
            matsrc = (vc + sw) if ch['matsrc'] else ((f(mc[3] / 255)) if ci % 2 else fv([x / 255 for x in mc[:3]]))
            matsrc = '(%s * SMS_Chan%dTint%s)' % (matsrc, k, '.a' if ci % 2 else '.rgb')
            unlit.append(matsrc)
            if ch['enable']:
                amb = (vc + sw) if ch['ambsrc'] else ((f(ac[3] / 255)) if ci % 2 else fv([x / 255 for x in ac[:3]]))
                fn = 'SMS_LightSpec' if ch['attnfn'] == 0 else 'SMS_Light'
                light = '%s(%d, In.Normal, In.Pos)%s' % (fn, ch['diffusefn'], '.x' if ci % 2 else '')
                if not (ch['litmask'] & 0b101):
                    light = ('0.0' if ci % 2 else 'float3(0,0,0)')   # only the (black) sub-sun is enabled
                live.append('%s * saturate(%s * SMS_Chan%dAmbient + %s)' % (matsrc, amb, k, light))
                lit = 'lit (diffuse fn %d, %s, lights %s, amb=%s)' % (ch['diffusefn'], ['SPEC attn', 'spot attn', 'no attn'][min(ch['attnfn'], 2)],
                                                                    bin(ch['litmask']), 'VTX' if ch['ambsrc'] else 'REG %s' % (ac,))
            else:
                live.append(matsrc); lit = 'unlit'
            dis.append('  %s = %s, %s' % (labels[ci], 'VERTEX CLR%d' % k if ch['matsrc'] else 'MATCOLOR%d %s' % (k, mc), lit))
        out = ['    float4 live0 = float4(%s, %s), live1 = float4(%s, %s);' % (live[0], live[1], live[2], live[3]),
               '    float4 unlit0 = float4(%s, %s), unlit1 = float4(%s, %s);' % (unlit[0], unlit[1], unlit[2], unlit[3]),
               '    float4 baked0 = float4(In.AddUV1.zw, In.AddUV4.zw) * SMS_Chan0Tint, baked1 = In.AddUV3 * SMS_Chan1Tint;',
               '    Out.Clr0 = SMS_PickChannel(SMS_Chan0Mode, baked0, live0, unlit0);',
               '    Out.Clr1 = SMS_PickChannel(SMS_Chan1Mode, baked1, live1, unlit1);']
        if m['chancount'] == 0:
            out.append('    Out.Clr0 = float4(0,0,0,0); Out.Clr1 = float4(0,0,0,0);')
            dis.append('  no color channels')
        return out, dis

    # ---------------------------------------------------------------- TEV
    def is_screen_copy(self, tcn, tinfo):
        """A projection texgen (J3D proj/viewproj map mode) sampling a tiny placeholder texture
        (e.g. 8x8 'indirectdummy') is an EFB screen copy filled in at runtime. Projections of real
        textures (decals, shadows) are left as ordinary projected textures."""
        if tinfo['w'] * tinfo['h'] > 256 and 'dummy' not in tinfo['name'].lower():
            return False
        tgs = self.m['texgens']
        if tcn >= len(tgs):
            return False
        mtx = tgs[tcn]['mtx']
        if not (30 <= mtx < 60):
            return False
        tm = self.m['texmtx'][(mtx - 30) // 3]
        return tm is not None and (tm['info'] & 0x3F) in (2, 3, 8, 9)

    def ind_stage_code(self, out, si, ist, uv, screen, tinfo):
        ind = self.m['ind']
        bits = {0: 8, 1: 5, 2: 4, 3: 3}.get(ist['format'], 8)
        bias = -128.0 if bits == 8 else 1.0
        c = 'ind%d' % ist['indstage']
        if bits != 8:
            c = 'fmod(%s, %d.0)' % (c, 1 << bits)
        bvec = fv([bias if ist['bias'] & (1 << k) else 0.0 for k in range(3)])
        mi = ist['matrix']
        if 1 <= mi <= 3:
            mx = ind['mtx'][mi - 1]
            r0, r1 = mx['m']; sc = 2.0 ** mx['exp']
            off = 'float2(dot(%s, ic), dot(%s, ic)) * %s' % (fv(r0), fv(r1), f(sc))
            mdesc = 'static IND_MTX%d %s*2^%d' % (mi - 1, (r0, r1), mx['exp'])
        else:
            # dynamic S/T matrices depend on the texcoord itself; approximate with unit scale
            off = 'ic.xy'
            mdesc = 'dynamic matrix %d (approximated)' % mi
            self.notes.append('stage %d uses dynamic indirect matrix %d; approximated' % (si, mi))
        size = 'SMS_EFBSize' if screen else 'float2(%d, %d)' % (tinfo['w'], tinfo['h'])
        out.append('    { float3 ic = %s + %s;   // indirect stage %d, %d-bit, bias mask %d' % (c, bvec, ist['indstage'], bits, ist['bias']))
        expr = '%s * SMS_IndirectStrength / %s' % (off, size)
        if ist['add_prev']:
            out.append('      indPrev += %s; }' % expr)
        else:
            out.append('      indPrev = %s; }' % expr)
        if ist['wrap_s'] or ist['wrap_t']:
            self.notes.append('stage %d indirect wrap %d/%d ignored' % (si, ist['wrap_s'], ist['wrap_t']))
        return '%s + indPrev' % uv, '\n      + INDIRECT offset: %s from IND%d (%d-bit, bias %d)' % (mdesc, ist['indstage'], bits, ist['bias'])

    def tev_code(self):
        m = self.m; out = []; dis = []
        used_tex = {}
        ind = m.get('ind') if m.get('indirect') else None
        if ind:
            out.append('    float2 indPrev = float2(0, 0);')
            for i in range(ind['nstages']):
                od = ind['orders'][i]; s_s, s_t = ind['scales'][i]
                if od['texmap'] < 8 and m['texno'][od['texmap']] is not None:
                    used_tex[od['texmap']] = m['texno'][od['texmap']]
                    out.append('    float3 ind%d = tex2D(%sSamp%d, tc[%d] / %s).abg * 255.0;   // GX indirect stage %d' % (
                        i, self.P, od['texmap'], od['texcoord'], fv([2.0 ** s_s, 2.0 ** s_t]), i))
                    dis.append('  IND STAGE %d: TEXMAP%d (%s) @ TEXCOORD%d / (2^%d, 2^%d)' % (
                        i, od['texmap'], self.bmd.textures[m['texno'][od['texmap']]]['name'], od['texcoord'], s_s, s_t))
        for si, st in enumerate(m['stages']):
            o = st['order']
            ts = m['swaptables'][st['tex_swap']]; rs = m['swaptables'][st['ras_swap']]
            tsw = '.' + ''.join('rgba'[x] for x in ts); rsw = '.' + ''.join('rgba'[x] for x in rs)
            out.append('    // ---- stage %d' % si)
            if o['texmap'] != 0xFF and o['texmap'] < 8 and m['texno'][o['texmap']] is not None:
                tcn = o['texcoord'] if o['texcoord'] != 0xFF else 0
                tinfo = self.bmd.textures[m['texno'][o['texmap']]]
                screen = self.is_screen_copy(tcn, tinfo)
                uv = 'SMS_ScreenUV(In.ScrPos)' if screen else 'tc[%d]' % tcn
                ind_txt = ''
                ist = ind['stages'][si] if ind else None
                if ist and ist['matrix'] != 0 and ist['indstage'] < ind['nstages']:
                    uv, ind_txt = self.ind_stage_code(out, si, ist, uv, screen, tinfo)
                if screen:
                    self.uses_scene = True
                    out.append('    tex = tex2D(SMS_SceneSamp, %s)%s;' % (uv, tsw if tsw != '.rgba' else ''))
                    texd = 'TEXMAP%d (%s = runtime EFB screen copy -> MME offscreen scene RT) @ TEXCOORD%d' % (o['texmap'], tinfo['name'], tcn)
                else:
                    used_tex[o['texmap']] = m['texno'][o['texmap']]
                    out.append('    tex = tex2D(%sSamp%d, %s)%s;' % (self.P, o['texmap'], uv, tsw if tsw != '.rgba' else ''))
                    texd = 'TEXMAP%d (%s) @ TEXCOORD%d' % (o['texmap'], tinfo['name'], tcn)
                texd += ind_txt
            else:
                out.append('    tex = float4(0,0,0,0);'); texd = 'no texture'
            ch = o['chan']
            ras = {0: 'float4(In.Clr0.rgb, 0)', 1: 'float4(In.Clr1.rgb, 0)', 2: 'In.Clr0.aaaa', 3: 'In.Clr1.aaaa',
                   4: 'In.Clr0', 5: 'In.Clr1', 6: 'float4(0,0,0,0)'}.get(ch, 'float4(0,0,0,0)')
            if ch == 2: ras = 'float4(0,0,0,In.Clr0.a)'
            if ch == 3: ras = 'float4(0,0,0,In.Clr1.a)'
            out.append('    ras = %s%s;' % (ras, rsw if rsw != '.rgba' else ''))
            out.append('    kon = float4(%s, %s);' % (konst_expr(st['kcsel']), konst_expr(st['kasel'], True)))
            a, b, c, d = [CC[x] for x in st['c_in']]
            if st['c_op'] in (0, 1):
                core = '%s %s lerp(%s, %s, %s)' % (d, '+' if st['c_op'] == 0 else '-', a, b, c)
                expr = '(%s%s)%s' % (core, BIAS[st['c_bias']] if st['c_bias'] < 3 else '', SCALE[st['c_scale']])
            else:
                expr = 'TevCmp_%s(%s, %s, %s, %s)' % (CMP_NAMES[st['c_op']], a, b, c, d)
            clamp = 'saturate' if st['c_clamp'] else 'TevClampS11'
            out.append('    %s.rgb = %s(%s);' % (REG[st['c_reg']], clamp, expr))
            aa, ab, ac, ad = [CA[x] for x in st['a_in']]
            if st['a_op'] in (0, 1):
                core = '%s %s lerp(%s, %s, %s)' % (ad, '+' if st['a_op'] == 0 else '-', aa, ab, ac)
                aexpr = '(%s%s)%s' % (core, BIAS[st['a_bias']] if st['a_bias'] < 3 else '', SCALE[st['a_scale']])
            else:
                aexpr = 'TevCmpA_%s(%s, %s, %s, %s)' % (CMP_NAMES[st['a_op']], aa, ab, ac, ad)
            clamp = 'saturate' if st['a_clamp'] else 'TevClampS11'
            out.append('    %s.a = %s(%s);' % (REG[st['a_reg']], clamp, aexpr))
            last = REG[st['c_reg']]
            # disassembly
            dis.append('  STAGE %d: %s, ras=%s  ksel=(%d,%d)  swap tex=%s ras=%s' % (
                si, texd, CHAN.get(ch, ch), st['kcsel'], st['kasel'], tsw, rsw))
            ci = [GX_CC[x] for x in st['c_in']]; ai = [GX_CA[x] for x in st['a_in']]
            if st['c_op'] < 2:
                dis.append('    %s.rgb = %s((%s %s lerp(%s,%s,%s) %s) * %s)' % (
                    GX_REG[st['c_reg']], 'clamp' if st['c_clamp'] else '', ci[3], '+-'[st['c_op']], ci[0], ci[1], ci[2],
                    GX_BIAS[min(st['c_bias'], 2)], GX_SCALE[st['c_scale']]))
            else:
                dis.append('    %s.rgb = %s + (%s %s %s ? %s : 0)' % (GX_REG[st['c_reg']], ci[3], ci[0], CMP_NAMES[st['c_op']], ci[1], ci[2]))
            if st['a_op'] < 2:
                dis.append('    %s.a   = %s((%s %s lerp(%s,%s,%s) %s) * %s)' % (
                    GX_REG[st['a_reg']], 'clamp' if st['a_clamp'] else '', ai[3], '+-'[st['a_op']], ai[0], ai[1], ai[2],
                    GX_BIAS[min(st['a_bias'], 2)], GX_SCALE[st['a_scale']]))
            else:
                dis.append('    %s.a   = %s + (%s %s %s ? %s : 0)' % (GX_REG[st['a_reg']], ai[3], ai[0], CMP_NAMES[st['a_op']], ai[1], ai[2]))
        if m['stages']:
            lr = REG[m['stages'][-1]['c_reg']]; la = REG[m['stages'][-1]['a_reg']]
            out.append('    float4 result = float4(%s.rgb, %s.a);' % (lr, la))
        else:
            out.append('    float4 result = In.Clr0;')
        return out, dis, used_tex

    # ---------------------------------------------------------------- full fxsub
    def fxsub(self, tex_rel_dir):
        m = self.m; P = self.P
        tg_code, tg_dis = self.texgen_code()
        ch_code, ch_dis = self.chan_code()
        tev, tev_dis, used = self.tev_code()
        L = []
        L.append('// ===================================================================')
        L.append('// Material %d "%s"  (PMX material #%d)' % (self.mi, m['name'], self.pmx_index))
        L.append('// Decompiled from J3D MAT3 by bmd2mmd. Include AFTER SMS_Common.fxsub.')
        L.append('// ===================================================================')
        L.append('/* GX state disassembly')
        L.append('  draw flag  : %d (%s)' % (m['flag'], {1: 'OPA', 2: 'EDGE', 4: 'XLU'}.get(m['flag'], '?')))
        L.append('  cull       : %s' % ['NONE', 'FRONT', 'BACK', 'ALL'][m['cull']])
        L += ch_dis + tg_dis
        L.append('  KONST      : ' + '  '.join('K%d=%s' % (i, c) for i, c in enumerate(m['kcolor'])))
        L.append('  TEVREG s10 : ' + '  '.join('%s=%s' % (n, c) for n, c in zip(['C0', 'C1', 'C2', 'PREV'], m['tevcolor'])))
        L += tev_dis
        ac = m['alphacomp']
        L.append('  ALPHA TEST : (A %s %d) %s (A %s %d)' % (GX_CMP[ac['comp0']], ac['ref0'], ['AND', 'OR', 'XOR', 'XNOR'][ac['op']], GX_CMP[ac['comp1']], ac['ref1']))
        bl = m['blend']
        L.append('  BLEND      : %s src=%s dst=%s' % (['NONE', 'BLEND', 'LOGIC', 'SUBTRACT'][bl['type']], SRC_BL[bl['src']], DST_BL[bl['dst']]))
        z = m['zmode']
        L.append('  Z          : test=%d func=%s write=%d  zcomploc=%d' % (z['enable'], GX_CMP[z['func']], z['update'], m['zcomploc']))
        if m['fog'] and m['fog']['enable']:
            L.append('  FOG        : type %d color %s (approximated by SMS_Fog)' % (m['fog']['type'], m['fog']['color']))
        for n in self.notes:
            L.append('  NOTE       : ' + n)
        L.append('*/')
        L.append('')
        # constants
        for i, c in enumerate(m['kcolor']):
            L.append('static const float4 %sK%d = %s;' % (P, i, fv([x / 255 for x in c])))
        for i, c in enumerate(m['tevcolor']):
            L.append('static const float4 %sTEVREG%d = %s;  // s10 %s' % (P, i, fv([x / 255 for x in c]), c))
        for k, mname in self.kalpha_morphs:
            L.append('float %sMorphK%dA : CONTROLOBJECT < string name = "(self)"; string item = "%s"; >;' % (P, k, mname))
        L.append('static const float3 %sOrigin = %s;   // rest position of bone "%s" (SMS_ANCHOR)' % (
            P, fv(self.origin), self.bb['bone'] if self.bb else '?'))
        if self.brk:
            dur, ans = self.brk
            for an in ans:
                L.append('// BRK: %s%d animated (Hermite keys: frame, value 0-255, tanIn, tanOut), loop %d frames' % (
                    'tevColor' if an['kind'] == 'C' else 'konst K', an['id'], dur))
                for ch in 'rgba':
                    L.append(hermite_hlsl('%sBRK_%s%d_%s' % (P, an['kind'], an['id'], ch), an['keys'][ch]))
        for k, hname in enumerate(self.hide_morphs):
            L.append('float %sHide%d : CONTROLOBJECT < string name = "(self)"; string item = "%s"; >;   // hide morph' % (P, k, hname))
        hidew = 'saturate(%s)' % ' + '.join('%sHide%d' % (P, k) for k in range(len(self.hide_morphs))) if self.hide_morphs else None
        for k, tm in enumerate(m['texmtx']):
            if tm is not None:
                L.append('float2 %sTexScroll%d < string UIName = "%s scroll%d"; string UIWidget = "Spinner"; float UIStep = 0.01; > = float2(0, 0);' % (P, k, m['name'][:20], k))
        L.append('')
        for k, an in sorted(self.anims.items()):
            L += btk_hlsl(self.P, k, an)
        if self.uses_scene:
            L += ['#ifndef SMS_SCENE_RT',
                  '#define SMS_SCENE_RT',
                  '// SMS copies the framebuffer (EFB) into a texture for refraction/heat-haze.',
                  '// MME equivalent: an offscreen render of the scene with this object hidden.',
                  '// Assign effects per object in MMEffect > "SMS_SceneRT" tab if needed.',
                  'texture SMS_SceneRT : OFFSCREENRENDERTARGET <',
                  '    string Description = "SMS EFB copy (scene behind refractive surfaces)";',
                  '    float2 ViewPortRatio = {1.0, 1.0}; float4 ClearColor = {0.4, 0.6, 0.9, 1}; float ClearDepth = 1.0;',
                  '    bool AntiAlias = false; string DefaultEffect = "self = hide; *seaindirect* = hide; * = none;"; >;',
                  'sampler2D SMS_SceneSamp = sampler_state { texture = <SMS_SceneRT>; MINFILTER = LINEAR; MAGFILTER = LINEAR; MIPFILTER = NONE; ADDRESSU = CLAMP; ADDRESSV = CLAMP; };',
                  '#endif', '']
        for slot, ti in sorted(used.items()):
            t = self.bmd.textures[ti]
            L.append('texture2D %sTex%d < string ResourceName = "%s%s"; >;  // %s %dx%d %s' % (
                P, slot, tex_rel_dir, self.tex_files[ti], t['name'], t['w'], t['h'], gxtex.NAMES.get(t['fmt'])))
            L.append('sampler2D %sSamp%d = sampler_state {' % (P, slot))
            L.append('    texture = <%sTex%d>; MINFILTER = %s; MAGFILTER = %s; MIPFILTER = LINEAR;' % (
                P, slot, 'LINEAR', 'LINEAR' if t['mag_filter'] else 'POINT'))
            L.append('    ADDRESSU = %s; ADDRESSV = %s;' % (WRAP[min(t['wrap_s'], 2)], WRAP[min(t['wrap_t'], 2)]))
            L.append('};')
        L.append('')
        bbcall = []
        if self.bb:
            bb = self.bb
            L.append('// ---- bone "%s" (game billboard: %s).  Billboard settings: %s' % (bb['bone'], bb['game'], bb['file']))
            L.append('// The first bone in this chain whose setting is not Off billboards this material.')
            seen = {}
            for mc, bname, rest in bb['chain']:
                if bname not in seen:
                    k = len(seen); seen[bname] = k
                    L.append('float4x4 %sBone%d : CONTROLOBJECT < string name = "(self)"; string item = "%s"; >;' % (P, k, bname))
                    L.append('static const float3x3 %sBoneRest%d = { %s, %s, %s };' % (P, k, fv(rest[0]), fv(rest[1]), fv(rest[2])))
            L.append('')
            for n_, (mc, bname, rest) in enumerate(bb['chain']):
                k = seen[bname]
                bbcall.append('#%s %s != SMS_BB_OFF' % ('if' if n_ == 0 else 'elif', mc))
                bbcall.append('    SMS_Billboard(%s, %sBone%d, %sBoneRest%d, In.Pos, In.Normal);' % (mc, P, k, P, k))
            bbcall.append('#endif')
        # vertex shader
        L.append('SMS_VSOUT %sVS(SMS_VSIN In)' % P)
        L.append('{')
        L.append('    SMS_VSOUT Out = (SMS_VSOUT)0;')
        L += pre_anchor_call()
        L.append('    float4 SMS_RestPos = In.Pos;')
        L += bbcall
        L += anchor_call(P)
        L.append('    Out.Pos = mul(In.Pos, WorldViewProjMatrix);')
        L.append('    Out.WPos = mul(In.Pos, WorldMatrix).xyz;')
        L.append('    Out.ScrPos = Out.Pos;')
        if hidew:
            L.append('    if (%s >= 0.999) Out.Pos = SMS_HIDDEN_POS;   // hide morph at 1: no geometry at all' % hidew)
        L.append('    float4 vc0 = SMS_VertexColor(In.AddUV2);')
        L.append('    float4 vc1 = vc0;   // no CLR1 stream in PMX: channel 1 vertex source falls back to CLR0 (baked channel 1 used CLR1 if present)')
        L.append('    float2 tc[8] = { float2(0,0), float2(0,0), float2(0,0), float2(0,0), float2(0,0), float2(0,0), float2(0,0), float2(0,0) };')
        L += ch_code      # channels first: SRTG texgens read the lit colour
        L += tg_code
        L.append('    Out.Tc01 = float4(tc[0], tc[1]); Out.Tc23 = float4(tc[2], tc[3]);')
        L.append('    Out.Tc45 = float4(tc[4], tc[5]); Out.Tc67 = float4(tc[6], tc[7]);')
        L.append('    return Out;')
        L.append('}')
        L.append('')
        # pixel shader
        L.append('float4 %sPS(SMS_VSOUT In) : COLOR0' % P)
        L.append('{')
        L.append('    float2 tc[8] = { In.Tc01.xy, In.Tc01.zw, In.Tc23.xy, In.Tc23.zw, In.Tc45.xy, In.Tc45.zw, In.Tc67.xy, In.Tc67.zw };')
        L.append('    float4 K0 = %sK0, K1 = %sK1, K2 = %sK2, K3 = %sK3;' % (P, P, P, P))
        for k, mname in self.kalpha_morphs:
            L.append('    K%d.a = lerp(K%d.a, 0.0, %sMorphK%dA);   // PMX material morph "%s" -> K%d alpha = 0' % (k, k, P, k, mname, k))
        if hidew:
            L.append('    SMS_HideClip(In.ScrPos, %s);   // hide morph: dithered fade-out' % hidew)
        L.append('    float4 r0 = %sTEVREG0, r1 = %sTEVREG1, r2 = %sTEVREG2, prev = %sTEVREG3;' % (P, P, P, P))
        if self.brk:
            dur, ans = self.brk
            L.append('    { float bf = SMS_AnimFrame(%d);   // BRK frame' % dur)
            regs = {('C', 0): 'r0', ('C', 1): 'r1', ('C', 2): 'r2', ('C', 3): 'prev',
                    ('K', 0): 'K0', ('K', 1): 'K1', ('K', 2): 'K2', ('K', 3): 'K3'}
            for an in ans:
                fn = '%sBRK_%s%d_' % (P, an['kind'], an['id'])
                v = 'float4(%sr(bf), %sg(bf), %sb(bf), %sa(bf)) / 255.0' % (fn, fn, fn, fn)
                L.append('      %s = %s;' % (regs[(an['kind'], an['id'])], 'saturate(%s)' % v if an['kind'] == 'K' else v))
            L.append('    }')
        L.append('#ifdef SMS_TEVREG0_ALPHA')
        L.append('    r0.a = SMS_TEVREG0_ALPHA(%d) / 255.0;   // tevColor[0].a set by game code (J3D material %d)' % (self.mi, self.mi))
        L.append('#endif')
        L.append('    float4 tex, ras, kon;')
        L += tev
        q = 'round(result.a * 255.0)'
        c0 = CMP_FN[ac['comp0']].format(a=q, r='%d.0' % ac['ref0'])
        c1 = CMP_FN[ac['comp1']].format(a=q, r='%d.0' % ac['ref1'])
        opx = ['&&', '||', '!=', '=='][ac['op']]
        cond = '(%s) %s (%s)' % (c0, opx, c1)
        trivially_pass = (ac['op'] == 1 and (ac['comp0'] == 7 or ac['comp1'] == 7)) or (ac['op'] == 0 and ac['comp0'] == 7 and ac['comp1'] == 7)
        if not trivially_pass:
            L.append('    // GX alpha compare')
            L.append('    clip((%s) ? 1 : -1);' % cond)
        if m['fog'] and m['fog']['enable']:
            L.append('    result.rgb = SMS_Fog(result.rgb, In.WPos, %s);' % fv([x / 255 for x in m['fog']['color'][:3]]))
        L.append('    return SMS_Output(result);')
        L.append('}')
        L.append('')
        # render state + techniques
        bl = m['blend']; z = m['zmode']
        st = []
        if bl['type'] == 1:
            st += ['AlphaBlendEnable = TRUE', 'BlendOp = ADD', 'SrcBlend = %s' % SRC_BL[bl['src']], 'DestBlend = %s' % DST_BL[bl['dst']]]
        elif bl['type'] == 3:
            st += ['AlphaBlendEnable = TRUE', 'BlendOp = REVSUBTRACT', 'SrcBlend = ONE', 'DestBlend = ONE']
        else:
            st += ['AlphaBlendEnable = FALSE']
        st += ['AlphaTestEnable = FALSE']
        st += ['ZEnable = %s' % ('TRUE' if z['enable'] else 'FALSE'), 'ZFunc = %s' % D3D_Z[z['func']],
               'ZWriteEnable = %s' % ('TRUE' if z['update'] else 'FALSE')]
        st += ['CullMode = %s' % ['NONE', 'SMS_CULL_FRONT', 'SMS_CULL_BACK', 'NONE'][m['cull']]]
        for passname in ['object', 'object_ss']:
            L.append('technique %sTec_%s < string MMDPass = "%s";' % (P, passname, passname))
            L.append('#ifdef SMS_COMBINED')
            L.append('    string Subset = "%d";' % self.pmx_index)
            L.append('#endif')
            L.append('> {')
            L.append('    pass DrawObject {')
            for s in st:
                L.append('        %s;' % s)
            L.append('        VertexShader = compile vs_3_0 %sVS();' % P)
            L.append('        PixelShader  = compile ps_3_0 %sPS();' % P)
            L.append('    }')
            L.append('}')
        # self-shadow caster: same as MMD's default, but follows the billboard
        L.append('SMS_ZOUT %sZVS(SMS_VSIN In)' % P)
        L.append('{')
        L.append('    SMS_ZOUT Out;')
        L += pre_anchor_call()
        L.append('    float4 SMS_RestPos = In.Pos;')
        L += bbcall
        L += anchor_call(P)
        L.append('    Out.Pos = mul(In.Pos, SMS_LightWVP); Out.Sh = Out.Pos;')
        if hidew:
            L.append('    if (%s >= 0.5) { Out.Pos = SMS_HIDDEN_POS; Out.Sh = Out.Pos; }   // hide morph: no self-shadow' % hidew)
        L.append('    return Out;')
        L.append('}')
        L.append('technique %sTec_zplot < string MMDPass = "zplot";' % P)
        L.append('#ifdef SMS_COMBINED')
        L.append('    string Subset = "%d";' % self.pmx_index)
        L.append('#endif')
        L.append('> {')
        L.append('    pass ZValuePlot {')
        L.append('        AlphaBlendEnable = FALSE;')
        L.append('        CullMode = %s;' % ['NONE', 'SMS_CULL_FRONT', 'SMS_CULL_BACK', 'NONE'][m['cull']])
        L.append('        VertexShader = compile vs_3_0 %sZVS();' % P)
        L.append('        PixelShader  = compile ps_3_0 SMS_ZPS();')
        L.append('    }')
        L.append('}')
        return '\n'.join(L) + '\n', used


COMMON_FXSUB = r'''// ===================================================================
// SMS_Common.fxsub - shared GX/TEV emulation helpers for MikuMikuEffect
// Generated by bmd2mmd (Super Mario Sunshine J3D -> MMD)
//
// PMX vertex layout produced by the converter (identical for every model):
//   TEXCOORD0 (UV)      = GX TEX0
//   TEXCOORD1 (AddUV1)  = xy: GX TEX1          zw: Light Channel 0 baked (COLOR0.r, COLOR0.g)
//   TEXCOORD2 (AddUV2)  = GX CLR0 vertex color RGBA
//   TEXCOORD3 (AddUV3)  = Light Channel 1 baked (COLOR1.rgb, ALPHA1)
//   TEXCOORD4 (AddUV4)  = xy: GX TEX2          zw: Light Channel 0 baked (COLOR0.b, ALPHA0)
// Baked channels use each material's GX channel setup lit by the game's object sun
// (scene.bin 太陽（オブジェクト）: white, from (200000, 500000, 200000)).
// ===================================================================

float4x4 WorldViewProjMatrix : WORLDVIEWPROJECTION;
float4x4 WorldMatrix         : WORLD;
float4x4 ViewMatrix          : VIEW;
float4x4 WorldViewMatrix     : WORLDVIEW;
float3   LightDirection      : DIRECTION < string Object = "Light"; >;
float3   LightDiffuse        : DIFFUSE   < string Object = "Light"; >;
float3   LightAmbient        : AMBIENT   < string Object = "Light"; >;
float3   CameraPosition      : POSITION  < string Object = "Camera"; >;
float2   ViewportSize        : VIEWPORTPIXELSIZE;
float    SMS_Time            : TIME < bool SyncInEditMode = true; >;   // follows the MMD timeline
// Accessory-style controller: MMD "Tr" (transparency) of the model fades everything.
float4   SMS_MatDiffuse      : DIFFUSE < string Object = "Geometry"; >;

// ---- user tunables (MMEffect > Effect Assignment > edit, or via MME UI)
float SMS_VertexColorStrength < string UIName = "Vertex color"; string UIWidget = "Slider"; float UIMin = 0.0; float UIMax = 1.0; > = 1.0;
float SMS_Brightness          < string UIName = "Brightness";   string UIWidget = "Slider"; float UIMin = 0.0; float UIMax = 2.0; > = 1.0;
// ---- light channels: 0 = baked (game sun, in AddUVs), 1 = live (MMD light), 2 = unlit (material/vertex colour only)
int    SMS_Chan0Mode    < string UIName = "Ch0 mode (0 bake,1 live,2 unlit)"; string UIWidget = "Spinner"; int UIMin = 0; int UIMax = 2; > = 0;
// Channel 1 is the game's specular channel (GX_AF_SPEC on GX_LIGHT2): view-dependent, so live by default
int    SMS_Chan1Mode    < string UIName = "Ch1 mode (0 bake,1 live,2 unlit)"; string UIWidget = "Spinner"; int UIMin = 0; int UIMax = 2; > = 1;
float4 SMS_Chan0Tint    < string UIName = "Ch0 material tint"; string UIWidget = "Color"; > = float4(1, 1, 1, 1);
float4 SMS_Chan1Tint    < string UIName = "Ch1 material tint"; string UIWidget = "Color"; > = float4(1, 1, 1, 1);
float  SMS_Chan0Ambient < string UIName = "Ch0 ambient (live)"; string UIWidget = "Slider"; float UIMin = 0; float UIMax = 2; > = 1.0;
float  SMS_Chan1Ambient < string UIName = "Ch1 ambient (live)"; string UIWidget = "Slider"; float UIMin = 0; float UIMax = 2; > = 1.0;
float SMS_AnimSpeed           < string UIName = "Anim speed";   string UIWidget = "Slider"; float UIMin = 0.0; float UIMax = 10.0; > = 1.0;
float SMS_FogStart = 3000.0;   // MMD units
float SMS_FogEnd   = 12000.0;

// GX culls in its own winding; the converter emits PMX clockwise-front triangles.
#define SMS_CULL_BACK  CCW
#define SMS_CULL_FRONT CW

struct SMS_VSIN {
    float4 Pos    : POSITION;
    float3 Normal : NORMAL;
    float2 Tex    : TEXCOORD0;
    float4 AddUV1 : TEXCOORD1;
    float4 AddUV2 : TEXCOORD2;
    float4 AddUV3 : TEXCOORD3;
    float4 AddUV4 : TEXCOORD4;
};

struct SMS_VSOUT {
    float4 Pos  : POSITION;
    float4 Clr0 : COLOR0;     // GX COLOR0 / ALPHA0 channel result
    float4 Clr1 : COLOR1;     // GX COLOR1 / ALPHA1 channel result
    float4 Tc01 : TEXCOORD0;
    float4 Tc23 : TEXCOORD1;
    float4 Tc45 : TEXCOORD2;
    float4 Tc67 : TEXCOORD3;
    float3 WPos : TEXCOORD4;
    float4 ScrPos : TEXCOORD5;
};

float4 SMS_PickChannel(int mode, float4 baked, float4 live, float4 unlit)
{
    return mode == 0 ? baked : (mode == 1 ? live : unlit);
}

float4 SMS_VertexColor(float4 c)
{
    return lerp(float4(1,1,1,1), c, SMS_VertexColorStrength);
}

// TLightCommon::setLight: GX_LIGHT2 = GXInitSpecularDir(sun) + GXInitLightShininess(50), the sun's colour
float SMS_SpecShininess < string UIName = "Specular shininess (live)"; string UIWidget = "Slider"; float UIMin = 1; float UIMax = 128; > = 50.0;
bool  SMS_SpecGameSun   < string UIName = "Specular from the game sun (else MMD light)"; > = true;
static const float3 SMS_SUN_DIR = @@SUN_DIR@@;      // toward the scene.bin sun, MMD space
static const float3 SMS_SUN_COLOR = @@SUN_COLOR@@;

// ---- normals: the PMX carries the BMD's own normals exactly as the GX hardware decodes them.
// GX does not renormalise normals, so neither do we (a uniform world scale is divided out).
bool SMS_NormalizeNormals < string UIName = "Renormalize normals (non-GX)"; > = false;
float3 SMS_GXNormal(float3 n, float3x3 m)
{
    float3 N = mul(n, m) / length(m[0]);
    return SMS_NormalizeNormals ? normalize(N) : N;
}

// GX diffuse function: 0 = NONE, 1 = SIGN, 2 = CLAMP. Single directional MMD light.
float3 SMS_Light(int diffuseFn, float3 n, float4 pos)
{
    float3 N = SMS_GXNormal(n, (float3x3)WorldMatrix);
    float d = dot(N, -LightDirection);
    if (diffuseFn == 2) d = saturate(d);
    if (diffuseFn == 0) d = 1.0;
    return LightDiffuse * d;
}

// GX_AF_SPEC light (GXInitLightShininess): N.H with the real camera, x^2 / (s/2 + (1 - s/2) x^2)
float3 SMS_LightSpec(int diffuseFn, float3 n, float4 pos)
{
    float3 N = SMS_GXNormal(n, (float3x3)WorldMatrix);
    float3 L = SMS_SpecGameSun ? SMS_SUN_DIR : -LightDirection;
    float3 E = normalize(CameraPosition - mul(pos, WorldMatrix).xyz);
    float3 H = normalize(L + E);
    float x = dot(N, L) >= 0 ? saturate(dot(N, H)) : 0;
    float s = SMS_SpecShininess;
    float att = saturate(x * x / max(s * 0.5 + (1 - s * 0.5) * x * x, 1e-4));
    float d = dot(N, L);
    if (diffuseFn == 2) d = saturate(d);
    if (diffuseFn == 0) d = 1.0;
    return (SMS_SpecGameSun ? SMS_SUN_COLOR : LightDiffuse) * d * att;
}

float2 SMS_TexMtx(float2 uv, float3 row0, float3 row1, float2 scroll)
{
    float3 p = float3(uv, 1.0);
    return float2(dot(row0, p), dot(row1, p)) + scroll * SMS_Time;
}

// ---- BTK texture animation support (J3D runs at 30 frames/s; tracks loop)
float SMS_AnimFrame(float duration)
{
    return fmod(SMS_Time * 30.0 * SMS_AnimSpeed, duration);
}

// J3D Hermite key interpolation; keys are (frame, value, tangentIn, tangentOut)
float SMS_Hermite(float t, float4 a, float4 b)
{
    float dt = b.x - a.x;
    float u = (t - a.x) / dt, u2 = u * u, u3 = u2 * u;
    return (2*u3 - 3*u2 + 1) * a.y + (-2*u3 + 3*u2) * b.y + ((u3 - 2*u2 + u) * a.w + (u3 - u2) * b.z) * dt;
}

// J3D basic SRT texture matrix: scale + rotate about center, then translate
void SMS_SRT(float2 s, float r, float2 t, float2 c, out float3 row0, out float3 row1)
{
    float cs = cos(r), sn = sin(r);
    float m00 = s.x * cs, m01 = -s.x * sn, m10 = s.y * sn, m11 = s.y * cs;
    row0 = float3(m00, m01, t.x + c.x - (m00 * c.x + m01 * c.y));
    row1 = float3(m10, m11, t.y + c.y - (m10 * c.x + m11 * c.y));
}

// J3D env-map texgen: view-space normal -> [0,1]
float2 SMS_EnvMapUV(float3 n)
{
    float3 N = SMS_GXNormal(n, (float3x3)WorldViewMatrix);
    return N.xy * float2(0.5, -0.5) + 0.5;
}

float  SMS_IndirectStrength < string UIName = "Refraction"; string UIWidget = "Slider"; float UIMin = 0.0; float UIMax = 4.0; > = 1.0;
static const float2 SMS_EFBSize = float2(640.0, 480.0);   // GX framebuffer size the offsets were authored for

float2 SMS_ScreenUV(float4 scrPos)
{
    return scrPos.xy / scrPos.w * float2(0.5, -0.5) + 0.5 + 0.5 / ViewportSize;
}

float2 SMS_ProjMapUV(float4 clipPos)
{
    return clipPos.xy / clipPos.w * float2(0.5, -0.5) + 0.5;
}

// TEV results are 11-bit signed when the stage clamp bit is off
float3 TevClampS11(float3 v) { return clamp(v, -1024.0/255.0, 1023.0/255.0); }
float  TevClampS11(float  v) { return clamp(v, -1024.0/255.0, 1023.0/255.0); }

float  TevQ(float x)  { return round(saturate(x) * 255.0); }
float3 TevQ3(float3 x){ return round(saturate(x) * 255.0); }

// ---- TEV comparison ops (color)
float3 TevCmp_R8_GT   (float3 a, float3 b, float3 c, float3 d) { return d + ((TevQ(a.r) >  TevQ(b.r)) ? c : 0); }
float3 TevCmp_R8_EQ   (float3 a, float3 b, float3 c, float3 d) { return d + ((TevQ(a.r) == TevQ(b.r)) ? c : 0); }
float  TevGR16(float3 v) { return TevQ(v.g) * 256.0 + TevQ(v.r); }
float  TevBGR24(float3 v){ return TevQ(v.b) * 65536.0 + TevQ(v.g) * 256.0 + TevQ(v.r); }
float3 TevCmp_GR16_GT (float3 a, float3 b, float3 c, float3 d) { return d + ((TevGR16(a) >  TevGR16(b)) ? c : 0); }
float3 TevCmp_GR16_EQ (float3 a, float3 b, float3 c, float3 d) { return d + ((TevGR16(a) == TevGR16(b)) ? c : 0); }
float3 TevCmp_BGR24_GT(float3 a, float3 b, float3 c, float3 d) { return d + ((TevBGR24(a) >  TevBGR24(b)) ? c : 0); }
float3 TevCmp_BGR24_EQ(float3 a, float3 b, float3 c, float3 d) { return d + ((TevBGR24(a) == TevBGR24(b)) ? c : 0); }
float3 TevCmp_RGB8_GT (float3 a, float3 b, float3 c, float3 d) { return d + step(TevQ3(b) + 0.5, TevQ3(a)) * c; }
float3 TevCmp_RGB8_EQ (float3 a, float3 b, float3 c, float3 d) { return d + (1.0 - saturate(abs(TevQ3(a) - TevQ3(b)))) * c; }
// ---- TEV comparison ops (alpha). For the R8/GR16/BGR24 variants GX compares the
// colour channels of the selected inputs; with only alpha available we compare alpha.
float TevCmpA_R8_GT   (float a, float b, float c, float d) { return d + ((TevQ(a) >  TevQ(b)) ? c : 0); }
float TevCmpA_R8_EQ   (float a, float b, float c, float d) { return d + ((TevQ(a) == TevQ(b)) ? c : 0); }
float TevCmpA_GR16_GT (float a, float b, float c, float d) { return TevCmpA_R8_GT(a, b, c, d); }
float TevCmpA_GR16_EQ (float a, float b, float c, float d) { return TevCmpA_R8_EQ(a, b, c, d); }
float TevCmpA_BGR24_GT(float a, float b, float c, float d) { return TevCmpA_R8_GT(a, b, c, d); }
float TevCmpA_BGR24_EQ(float a, float b, float c, float d) { return TevCmpA_R8_EQ(a, b, c, d); }
float TevCmpA_RGB8_GT (float a, float b, float c, float d) { return TevCmpA_R8_GT(a, b, c, d); }
float TevCmpA_RGB8_EQ (float a, float b, float c, float d) { return TevCmpA_R8_EQ(a, b, c, d); }

float3 SMS_Fog(float3 c, float3 wpos, float3 fogColor)
{
    float dist = length(wpos - CameraPosition);
    return lerp(c, fogColor, saturate((dist - SMS_FogStart) / (SMS_FogEnd - SMS_FogStart)));
}

// ---- hide morphs (bmd2mmd --hide-morph): a PMX material morph whose weight the effect reads via CONTROLOBJECT.
// 0 = shown, 1 = gone (vertices moved outside the clip volume, no self-shadow); in between, a screen-door fade
// so opaque materials fade too.
#define SMS_HIDDEN_POS float4(0, 0, -2, 1)
void SMS_HideClip(float4 scr, float w)
{
    if (w <= 0.0) return;
    float2 px = floor((scr.xy / scr.w * float2(0.5, -0.5) + 0.5) * ViewportSize);
    float2 q = fmod(px, 4.0);
    // 4x4 ordered-dither threshold: one of 16 levels per pixel of each 4x4 block
    float t = (fmod(q.x, 2.0) * 2.0 + fmod(q.y, 2.0)) * 4.0 + (floor(q.x / 2.0) * 2.0 + floor(q.y / 2.0));
    clip((t + 0.5) / 16.0 - w);
}

float4 SMS_Output(float4 c)
{
    c = saturate(c);
    c.rgb *= SMS_Brightness;
    c.a *= SMS_MatDiffuse.a;
    return c;
}

// ===================================================================
// Bone billboard settings (BrawlCrate-style), applied in the vertex shader.
// Each PMX material belongs to one bone; its mode comes from fx/sub/<model>_billboard.fxsub.
//   Off                 : normal skinned bone
//   Standard            : bone XY plane parallel to the screen, bone Y = screen up   (J3D SHP1 type 1)
//   StandardPerspective : faces the camera position instead of the view plane
//   Rotation            : parallel to the screen, keeps the bone's roll (bone Y projected on screen)
//   RotationPerspective : Rotation, facing the camera position
//   Y                   : turns about the bone's Y axis only, toward the view direction (J3D SHP1 type 2)
//   YPerspective        : Y, turning toward the camera position
// Vertices keep their joint-space coordinates (incl. scale), as J3DCalcBBoardMtx does.
// ===================================================================
#define SMS_BB_OFF                  0
#define SMS_BB_STANDARD             1
#define SMS_BB_STANDARD_PERSPECTIVE 2
#define SMS_BB_ROTATION             3
#define SMS_BB_ROTATION_PERSPECTIVE 4
#define SMS_BB_Y                    5
#define SMS_BB_Y_PERSPECTIVE        6

// bone : CONTROLOBJECT matrix of the bone (posed, world).  rest : joint axes (rows) at rest, MMD space.
void SMS_Billboard(int mode, float4x4 bone, float3x3 rest, inout float4 pos, inout float3 nrm)
{
    float3 o = bone[3].xyz;
    float3x3 R = (float3x3)bone;              // PMX bones have no rest rotation: this is the pose
    float3x3 A = mul(rest, R);                // posed joint axes in world (rows)
    float3 l  = mul(mul(pos.xyz - o, transpose(R)), transpose(rest));   // joint-space vertex
    float3 ln = mul(mul(nrm, transpose(R)), transpose(rest));           // joint-space normal
    float3 right = float3(ViewMatrix._11, ViewMatrix._21, ViewMatrix._31);   // camera axes in world
    float3 up    = float3(ViewMatrix._12, ViewMatrix._22, ViewMatrix._32);
    float3 fwd   = float3(ViewMatrix._13, ViewMatrix._23, ViewMatrix._33);
    bool persp = (mode == SMS_BB_STANDARD_PERSPECTIVE || mode == SMS_BB_ROTATION_PERSPECTIVE || mode == SMS_BB_Y_PERSPECTIVE);
    float3 Z = fwd;
    if (persp) { float3 v = o - CameraPosition; Z = dot(v, v) > 1e-8 ? normalize(v) : fwd; }
    float3 X, Y;
    if (mode == SMS_BB_Y || mode == SMS_BB_Y_PERSPECTIVE) {
        Y = normalize(A[1]);
        float3 z = Z - dot(Z, Y) * Y;
        if (dot(z, z) < 1e-10) z = cross(right, Y);       // looking straight along the axis
        Z = normalize(z);
        X = cross(Y, Z);
    } else {
        float3 y0 = (mode == SMS_BB_ROTATION || mode == SMS_BB_ROTATION_PERSPECTIVE) ? A[1] : up;
        float3 y = y0 - dot(y0, Z) * Z;
        if (dot(y, y) < 1e-10) y = up - dot(up, Z) * Z;
        Y = normalize(y);
        X = cross(Y, Z);
    }
    pos.xyz = o + l.x * X + l.y * Y + l.z * Z;
    nrm = ln.x * X + ln.y * Y + ln.z * Z;
}

// Self-shadow caster (zplot) that follows billboarded bones; same output as MMD's default.
float4x4 SMS_LightWVP : WORLDVIEWPROJECTION < string Object = "Light"; >;
struct SMS_ZOUT { float4 Pos : POSITION; float4 Sh : TEXCOORD0; };
float4 SMS_ZPS(float4 sh : TEXCOORD0) : COLOR { return float4(sh.z / sh.w, 0, 0, 1); }

// Stages have no MMD edge outline or ground shadow.
technique SMS_EdgeTec   < string MMDPass = "edge";   > { }
technique SMS_ShadowTec < string MMDPass = "shadow"; > { }
'''


# ======================================================================= main
BB_MODES = ['Off', 'Standard', 'StandardPerspective', 'Rotation', 'RotationPerspective', 'Y', 'YPerspective']
BB_MACROS = ['SMS_BB_OFF', 'SMS_BB_STANDARD', 'SMS_BB_STANDARD_PERSPECTIVE', 'SMS_BB_ROTATION',
             'SMS_BB_ROTATION_PERSPECTIVE', 'SMS_BB_Y', 'SMS_BB_Y_PERSPECTIVE']
# J3D SHP1 matrix type -> billboard (J3DShapeMtxBBoard / J3DShapeMtxYBBoard are view-plane, not perspective)
SHP1_BB = {1: 1, 2: 5}


def bb_mode(txt):
    k = txt.strip().lower().replace('_', '').replace('-', '').replace(' ', '').replace('peespective', 'perspective')
    for i, m in enumerate(BB_MODES):
        if m.lower() == k:
            return i
    try:
        return BB_MODES.index(BB_MODES[int(k)])
    except (ValueError, IndexError):
        raise SystemExit('unknown billboard mode %r (use one of %s)' % (txt, ', '.join(BB_MODES)))


def parse_bb_overrides(items):
    out = {}
    for it in items or ():
        if '=' not in it:
            raise SystemExit('--billboard expects JOINT=MODE, got %r' % it)
        j, m = it.rsplit('=', 1)
        out[j.strip()] = bb_mode(m)
    return out


# Hide morphs added by default, by model name: (morph name, joints whose geometry it hides, with their child joints).
# map.bmd: 01house is the boathouse interior (its child joint "maniya"), cafe is the cafe interior (under 02house).
DEFAULT_HIDE_MORPHS = {
    'map': [('Hide_Interiors', ['01house', 'cafe'])],
}


def parse_hide_morphs(items):
    """['NAME=JOINT,JOINT', ...] -> [(name, [joints])]"""
    out = []
    for it in items:
        if '=' not in it:
            raise SystemExit('--hide-morph expects NAME=JOINT[,JOINT...], got %r' % it)
        n, j = it.split('=', 1)
        joints = [x.strip() for x in j.split(',') if x.strip()]
        if not n.strip() or not joints:
            raise SystemExit('--hide-morph expects NAME=JOINT[,JOINT...], got %r' % it)
        out.append((n.strip(), joints))
    return out


def convert(path, outdir, scale, name, bmt=None, btks=(), tex_format='dds', kalpha_morphs=(), scale_morphs=(),
            billboard=None, normalize_normals=False, smooth_angle=60.0, mmd_unlit='auto', sky=None,
            btk_mode='shader', btk_loops=1, btk_tol=1e-4, btk_adduv=True, hide_morphs=None, brks=(), anchor=None,
            model_scale_morphs=()):
    """btk_mode 'shader' bakes .btk into the effects; 'uvmorph' turns it into PMX UV morphs plus <name>_btk.vmd.
    hide_morphs: [(morph name, [joint names])] material morphs that hide every PMX material on those joints and their
    children. None = DEFAULT_HIDE_MORPHS for this model name (map: Hide_Interiors), [] = none."""
    bmd = j3d.BMD(path)
    if bmt:
        j3d.apply_bmt(bmd, bmt)
        print('  applied material table', os.path.basename(bmt))
    for jn, sc in bmd.collapsed_joints:
        print('  joint %s has bind-pose scale %s (hidden until animated); exported at scale 1' % (jn, sc))
    anims = {}
    for btk in btks:
        A = j3danim.parse_btk(btk)
        for an in A['anims']:
            an['duration'] = A['duration']; an['loop'] = A['loop']
            anims.setdefault(an['material'], {})[an['texmtx']] = an
        print('  applied texture animation %s (%d frames, %d texmtx tracks)' % (os.path.basename(btk), A['duration'], len(A['anims'])))
    brk_of = {}    # material name -> (duration, [TEV colour register anims])
    for brk in brks:
        B = j3danim.parse_brk(brk)
        for an in B['anims']:
            brk_of.setdefault(an['material'], (B['duration'], []))[1].append(an)
        print('  applied TEV colour animation %s (%d frames, %d register tracks on %s)' % (
            os.path.basename(brk), B['duration'], len(B['anims']), ', '.join(sorted({a['material'] for a in B['anims']}))))
    os.makedirs(outdir, exist_ok=True)
    for sub in ('tex', 'fx', 'fx/sub'):
        os.makedirs(os.path.join(outdir, sub), exist_ok=True)
    print('[%s] %d shapes, %d materials, %d textures, %d joints' % (name, len(bmd.shapes), len(bmd.materials), len(bmd.textures), len(bmd.joints)))

    # ---- textures
    tex_files = []; seen = {}; tex_report = []
    for i, t in enumerate(bmd.textures):
        pal = gxtex.read_palette(t.get('src', bmd.data), t['pal_off'], t['pal_fmt'], t['pal_cnt']) if t['fmt'] in (8, 9, 10) else None
        img = gxtex.decode(t.get('src', bmd.data), t['data_off'], t['fmt'], t['w'], t['h'], pal)
        base = safe_ident(t['name']) or 'tex'
        key = (base, img.tobytes())
        if key in seen:
            tex_files.append(seen[key]); continue
        ext = '.' + tex_format
        fn = base + ext
        k = 1
        while fn in seen.values():
            fn = '%s_%d%s' % (base, k, ext); k += 1
        if tex_format == 'dds':
            info = dds.gx_to_dds(os.path.join(outdir, 'tex', fn), t.get('src', bmd.data), t, pal)
            tex_report.append('%s: %s %dx%d -> %s, %d mips (%d from game)' % (fn, gxtex.NAMES[t['fmt']], t['w'], t['h'], info['format'], info['mips'], info['game_mips']))
        else:
            Image.fromarray(img, 'RGBA').save(os.path.join(outdir, 'tex', fn))
        seen[key] = fn; tex_files.append(fn)

    # ---- geometry
    V, shape_tris = build_geometry(bmd, scale, normalize_normals, smooth_angle)

    # ---- .btk as UV morphs: the animation moves out of the shaders into PMX morphs + a VMD
    uvm_morphs, uvm_keys, uvm_specs, uvm_ks = [], [], [], {}
    if btk_mode == 'uvmorph' and anims:
        uvm_morphs, uvm_keys, uvm_ks, uvm_specs, notes = btk_morph.build(bmd, V, anims, TG_SRC, btk_loops, btk_tol, btk_adduv)
        for mat_name, ks in uvm_ks.items():
            for k in ks:
                del anims[mat_name][k]
        for n_ in notes:
            print('  btk: ' + n_)

    # ---- material order: OPA (flag 1) -> EDGE (2) -> XLU (4), INF1 order inside each
    inf_order = []
    for t, idx in bmd.hier:
        if t == 0x12 and idx not in inf_order:
            inf_order.append(idx)
    # ---- PMX materials: one per (J3D material, joint, game billboard mode) so that every bone
    # can carry its own billboard setting in the vertex shader.
    shape_bb = {si: SHP1_BB.get(bmd.shapes[si]['mtx_type'], 0) for si in range(len(bmd.shapes))}
    sub = {}   # (mi, ji, gm) -> triangles
    sub_order = []
    for si in inf_order:
        mi = bmd.shape_material[si]
        for t in shape_tris[si]:
            ji = int(V['bone'][t[0]])
            key = (mi, ji, shape_bb[si])
            if key not in sub:
                sub[key] = []; sub_order.append(key)
            sub[key].append(t)
    mat_split = {}
    for mi, ji, gm in sub_order:
        mat_split.setdefault(mi, []).append((ji, gm))
    joint_modes = {}
    for mi, ji, gm in sub_order:
        joint_modes.setdefault(ji, set()).add(gm)
    flag_rank = {1: 0, 2: 1, 4: 2}
    first_seen = {k: i for i, k in enumerate(sub_order)}
    mat_first = {}
    for k in sub_order:
        mat_first.setdefault(k[0], first_seen[k])
    sub_order.sort(key=lambda k: (flag_rank.get(bmd.materials[k[0]]['flag'], 1), mat_first[k[0]], first_seen[k]))
    # ---- billboard settings.  A bone's setting carries its child bones with it (BrawlCrate);
    # J3D billboards are per shape (SHP1) and are not inherited, so a game billboard becomes the
    # bone's default only when that is exact, otherwise a per-shape setting.
    billboard = billboard or {}
    jnames = [j['name'] for j in bmd.joints]
    for jn in billboard:
        if jn != 'all' and jn not in jnames:
            print('  WARNING: --billboard joint %r not in model (joints: %s)' % (jn, ', '.join(jnames)))
    jid = []
    for jn in jnames:
        b0 = safe_ident(jn) or 'joint'; b1 = b0; k = 1
        while b1 in jid:
            b1 = '%s_%d' % (b0, k); k += 1
        jid.append(b1)
    nj = len(jnames)
    geom = set(int(x) for x in np.unique(V['bone']))

    def ancestors(j):
        out = []
        while j >= 0:
            out.append(j); j = bmd.joint_parent[j]
        return out
    desc_geom = {j: False for j in range(nj)}
    for g in geom:
        for a_ in ancestors(g)[1:]:
            desc_geom[a_] = True
    joint_game = {}
    for ji, modes in joint_modes.items():
        if len(modes) == 1 and 0 not in modes and not desc_geom[ji]:
            joint_game[ji] = next(iter(modes))
    joint_mode = {j: billboard.get(jnames[j], billboard.get('all', joint_game.get(j, 0))) for j in range(nj)}
    shape_macros = {}   # (ji, gm) -> (macro, mode) for game billboards not expressible per bone
    for mi, ji, gm in sub_order:
        if gm and ji not in joint_game:
            shape_macros[(ji, gm)] = ('SMS_BB_%s_%sShape' % (jid[ji], BB_MODES[gm]),
                                      billboard.get(jnames[ji], billboard.get('all', gm)))
    for j in range(nj):
        if joint_game.get(j, 0) or joint_mode[j]:
            print('  billboard %-24s game=%s  ->  %s' % (jnames[j], BB_MODES[joint_game.get(j, 0)], BB_MODES[joint_mode[j]]))
    for (ji, gm), (mc, mode) in shape_macros.items():
        print('  billboard %-24s game=%s on some shapes  ->  %s (%s)' % (jnames[ji], BB_MODES[gm], BB_MODES[mode], mc))

    def rest_axes(ji):
        Rw = np.diag([1, 1, -1.0]) @ bmd.joint_world[ji][:3, :3] @ np.diag([1, 1, -1.0])
        return (Rw / np.linalg.norm(Rw, axis=0)).T          # rows = joint X/Y/Z axes in MMD space

    def bb_chain(ji, gm):
        ch = []
        if (ji, gm) in shape_macros:
            ch.append((shape_macros[(ji, gm)][0], ji))
        ch += [('SMS_BB_' + jid[a_], a_) for a_ in ancestors(ji)]
        return ch

    def bb_effective(ji, gm):
        for mc, a_ in bb_chain(ji, gm):
            md = shape_macros[(ji, gm)][1] if mc.endswith('Shape') else joint_mode[a_]
            if md:
                return '%s via %s' % (BB_MODES[md], jnames[a_]) if a_ != ji else BB_MODES[md]
        return 'Off'

    pmx_tex = []; pmx_tex_idx = {}
    def tex_index(fn):
        if fn not in pmx_tex_idx:
            pmx_tex_idx[fn] = len(pmx_tex); pmx_tex.append('tex\\' + fn)
        return pmx_tex_idx[fn]

    def sub_base(mi, ji, gm):
        base = '%02d_%s' % (mi, safe_ident(bmd.materials[mi]['name']))
        if len(mat_split[mi]) > 1:
            base += '__%s' % jid[ji] + ('_%s' % BB_MODES[gm] if len(joint_modes[ji]) > 1 else '')
        return base

    def sub_prefix(mi, ji, gm):
        k = mat_split[mi].index((ji, gm))
        return 'M%02d_' % mi if len(mat_split[mi]) == 1 else 'M%02d_%d_' % (mi, k)

    # ---- unlit look in MMD and sky-dome detection
    def game_unlit(mi):
        ch = bmd.materials[mi]['chans']
        return all(c is None or not c['enable'] for c in ch[:2])
    no_normals = 10 not in bmd.vtx
    def mmd_unlit_mat(mi):
        if mmd_unlit == 'none':
            return False
        return game_unlit(mi) and (mmd_unlit == 'all' or no_normals)
    if sky is None:
        P_ = V['pos']; tt_ = np.array([t for ts in shape_tris.values() for t in ts])
        a_, b_, c_ = P_[tt_[:, 0]], P_[tt_[:, 1]], P_[tt_[:, 2]]
        fn_ = np.cross(b_ - a_, c_ - a_); ar_ = np.linalg.norm(fn_, axis=1)
        cen_ = (((a_ + b_ + c_) / 3) * ar_[:, None]).sum(0) / max(ar_.sum(), 1e-20)
        inward = (ar_ * ((fn_ * (cen_ - (a_ + b_ + c_) / 3)).sum(1) > 0)).sum() / max(ar_.sum(), 1e-20)
        ext = P_.max(0) - P_.min(0)
        sky = bool(no_normals and inward > 0.95 and ext[1] > 0.25 * max(ext[0], ext[2])
                   and all(game_unlit(mi) for mi in range(len(bmd.materials))))
    is_sky = sky
    if is_sky:
        print('  sky dome: inward-facing and unlit -> no self-shadow cast/receive')
    if any(mmd_unlit_mat(mi) for mi in range(len(bmd.materials))):
        from PIL import Image
        Image.new('RGB', (32, 32), (255, 255, 255)).save(os.path.join(outdir, 'tex', 'toon_unlit.bmp'))
        print('  game-unlit materials: white toon + emissive colour for MMD shading')

    mat_order = [k[0] for k in sub_order]
    faces = []; pmx_mats = []
    for pi, (mi, ji, gm) in enumerate(sub_order):
        m = bmd.materials[mi]
        tris = sub[(mi, ji, gm)]
        faces += tris
        ti = -1
        for st in m['stages']:
            tm = st['order']['texmap']
            if tm < 8 and m['texno'][tm] is not None:
                ti = tex_index(tex_files[m['texno'][tm]]); break
        mc = m['matcolor'][0]
        flags = 0x08 | 0x04  # receive + cast self-shadow
        if m['cull'] == 0: flags |= 0x01
        diffuse = (mc[0] / 255, mc[1] / 255, mc[2] / 255, 1.0); ambient = (0.5, 0.5, 0.5); toon = None
        if mmd_unlit_mat(mi):
            # The game never lights this material.  For MMD's own shading (and effects that use the
            # PMX material/toon): no light term, white toon, colour = GX material colour, so the
            # normals can't darken it.  (The package's .fx is unaffected: it renders the GX channels.)
            c0 = m['chans'][0]
            if c0 is not None and c0['matsrc']:
                # vertex-coloured: MMD's own shading has no vertex colours, so use their average
                # (untextured) or white (textured: the texture carries the detail)
                vid = np.unique(np.array(tris).ravel())
                col = tuple(float(x) for x in V['clr0'][vid, :3].mean(0)) if ti < 0 else (1.0, 1.0, 1.0)
            else:
                col = tuple(x / 255 for x in mc[:3])
            diffuse = (0.0, 0.0, 0.0, 1.0); ambient = col; toon = tex_index('toon_unlit.bmp')
        spec, power = (0.0, 0.0, 0.0), 5.0
        c1 = m['chans'][2] if len(m['chans']) > 2 else None
        if (c1 is not None and m['chancount'] >= 2 and c1['enable'] and c1['attnfn'] == 0 and c1['litmask'] & 0b100
                and any(st['order'].get('chan') in (1, 3, 5) for st in m['stages']) and not mmd_unlit_mat(mi)):
            # light channel 1 = the game's specular (GX_LIGHT2, shininess 50): MMD's own specular for plain MMD,
            # power 25 ~ x^2 / (25 - 24 x^2) around the peak; colour = the channel's material colour
            mc1 = m['matcolor'][1]
            spec = tuple(x / 255 for x in mc1[:3]) if not c1['matsrc'] else (1.0, 1.0, 1.0)
            power = SPEC_MMD_POWER
        if is_sky:
            flags &= ~(0x04 | 0x08)   # a sky dome must not cast or receive self-shadow
        mname = m['name'] if len(mat_split[mi]) == 1 else '%s@%s' % (m['name'], jnames[ji])
        pmx_mats.append(dict(name=mname, name_en=mname, diffuse=diffuse, specular=spec, power=power,
                             ambient=ambient, flags=flags, tex=ti, toon=toon,
                             memo='J3D mat %d  bone %s  billboard %s  fx\\%s.fx' % (
                                 mi, jnames[ji], bb_effective(ji, gm), sub_base(mi, ji, gm)),
                             nidx=len(tris) * 3))

    bones = []
    for ji, j in enumerate(bmd.joints):
        wp = bmd.joint_world[ji][:3, 3] * np.array([1, 1, -1]) * scale
        bones.append(dict(name=j['name'], pos=wp, parent=bmd.joint_parent[ji]))

    ch0, ch1 = bake_channels(bmd, V, bmd.shape_material)
    add = [np.column_stack([V['uv1'][:, :2], ch0[:, 0:2]]),      # AddUV1: TEX1 | ch0.rg
           V['clr0'],                                               # AddUV2: CLR0 vertex colour
           ch1,                                                     # AddUV3: light channel 1
           np.column_stack([V['uv1'][:, 2:4], ch0[:, 2:4]])]       # AddUV4: TEX2 | ch0.ba
    morphs = list(uvm_morphs)
    for k in kalpha_morphs:
        targets = [pi for pi, mi in enumerate(mat_order) if uses_konst_alpha(bmd.materials[mi], k)]
        if targets:
            morphs.append(dict(name='K%d_Alpha_0' % k, name_en='K%d Alpha 0' % k, panel=4, materials=targets))
            print('  morph K%d_Alpha_0 -> PMX materials %s' % (k, targets))
        else:
            print('  no material uses K%d alpha; morph skipped' % k)
    kalpha_morphs = [(k, 'K%d_Alpha_0' % k) for k in kalpha_morphs]
    # ---- hide morphs: PMX material morph (diffuse alpha x0 for plain MMD) + CONTROLOBJECT hook in each target's effect
    if hide_morphs is None:
        key = name.lower().split('-')[-1]          # an upload hash prefix "<hash>-map" still finds the map defaults
        hide_morphs = DEFAULT_HIDE_MORPHS.get(key, [])
    hide_of = {}                                    # PMX material index -> [morph names]
    for hname, hjoints in hide_morphs:
        missing = [jn for jn in hjoints if jn not in jnames]
        if missing:
            print('  WARNING: hide morph %s: joint(s) %s not in model (joints: %s)' % (hname, ', '.join(missing), ', '.join(jnames)))
        roots = {jnames.index(jn) for jn in hjoints if jn in jnames}
        targets = [pi for pi, (mi, ji, gm) in enumerate(sub_order) if roots & set(ancestors(ji))]
        if not targets:
            print('  hide morph %s: no geometry on %s; morph skipped' % (hname, ', '.join(hjoints)))
            continue
        morphs.append(dict(name=hname, name_en=hname, panel=4, materials=targets,
                           diffuse_mul=(1, 1, 1, 0), edge_mul=(1, 1, 1, 0)))
        for pi in targets:
            hide_of.setdefault(pi, []).append(hname)
        print('  hide morph %s (%s) -> %d PMX materials: %s' % (
            hname, ', '.join(hjoints), len(targets), ', '.join(pmx_mats[pi]['name'] for pi in targets)))
    if scale_morphs:
        wanted = [j for j, jt in enumerate(bmd.joints) if scale_morphs == ['all'] or jt['name'] in scale_morphs]
        for j in wanted:
            vids = np.nonzero(V['bone'] == j)[0]
            if not len(vids):
                continue
            pivot = bmd.joint_world[j][:3, 3] * np.array([1, 1, -1]) * scale
            Rw = np.diag([1, 1, -1.0]) @ bmd.joint_world[j][:3, :3] @ np.diag([1, 1, -1.0])
            for k, axn in enumerate('xyz'):
                axis = Rw[:, k] / np.linalg.norm(Rw[:, k])
                d = (V['pos'][vids] - pivot) @ axis
                offs = [(vi, tuple(-dd * axis)) for vi, dd in zip(vids, d) if abs(dd) > 1e-7]
                morphs.append(dict(type=1, name='%s_s%s' % (bmd.joints[j]['name'], axn),
                                   name_en='%s scale %s' % (bmd.joints[j]['name'], axn), panel=4, offsets=offs))
            print('  scale morphs %s_sx/_sy/_sz (%d vertices)' % (bmd.joints[j]['name'], len(vids)))
    for ms_ in model_scale_morphs:
        # whole-model scale about the model origin: at weight 1 every vertex is scaled by `factors` (game X, Y, Z)
        f_ = np.asarray(ms_['factors'], float)
        offs = [(vi, tuple(p_ * (f_ - 1))) for vi, p_ in enumerate(V['pos']) if np.any(np.abs(p_ * (f_ - 1)) > 1e-9)]
        morphs.append(dict(type=1, name=ms_['name'], name_en=ms_.get('name_en', ms_['name']), panel=4, offsets=offs))
        print('  scale morph %s: x%s about the model origin at weight 1 (%d vertices)' % (
            ms_['name'], '/'.join('%g' % x for x in f_), len(offs)))
    model = dict(morphs=morphs, name=name, comment='Converted from %s' % os.path.basename(path) + (' + %s' % os.path.basename(bmt) if bmt else '') +
        ' by bmd2mmd. UV=TEX0, AddUV1=TEX1+LightCh0.rg, AddUV2=CLR0 vertex color, AddUV3=LightCh1, AddUV4=TEX2+LightCh0.ba (channels baked with the game sun).',
        verts=dict(pos=V['pos'], nrm=V['nrm'], uv=V['uv'], add=add, bone=V['bone']),
        n_adduv=len(add), faces=np.array(faces).reshape(-1), materials=pmx_mats, bones=bones, textures=pmx_tex)
    pmx_path = os.path.join(outdir, name + '.pmx')
    write_pmx(pmx_path, model)
    print('  PMX: %d verts, %d tris, %d materials, %d textures -> %s' % (len(V['pos']), len(faces), len(pmx_mats), len(pmx_tex), pmx_path))
    if uvm_morphs:
        vmd_path = os.path.join(outdir, name + '_btk.vmd')
        btk_morph.write_vmd(vmd_path, name, uvm_keys)
        err = btk_morph.verify(pmx_path, vmd_path, uvm_specs)
        print('  BTK -> %d UV morphs, %d keys -> %s; read-back max UV error %.1e%s' % (
            len(uvm_morphs), len(uvm_keys), vmd_path, err, '' if err < 1.5 * btk_tol else '  MISMATCH'))

    # ---- shaders
    _sd = np.array([1, 1, -1.0]) * SUN_DIR_GAME; _sd = _sd / np.linalg.norm(_sd)
    open(os.path.join(outdir, 'fx', 'sub', 'SMS_Common.fxsub'), 'w', encoding='utf-8').write(
        COMMON_FXSUB.replace('@@SUN_DIR@@', 'float3(%.6f, %.6f, %.6f)' % tuple(_sd))
                    .replace('@@SUN_COLOR@@', 'float3(%.6f, %.6f, %.6f)' % tuple(SUN_COLOR)))
    bb_file = '%s_billboard.fxsub' % name
    BL = ['// %s_billboard.fxsub - bone billboard settings for %s.pmx' % (name, name),
          '// Change a mode and reload the effect (MMEffect > reload).  Modes:',
          '//   SMS_BB_OFF, SMS_BB_STANDARD, SMS_BB_STANDARD_PERSPECTIVE, SMS_BB_ROTATION,',
          '//   SMS_BB_ROTATION_PERSPECTIVE, SMS_BB_Y, SMS_BB_Y_PERSPECTIVE',
          '// Defaults come from the BMD (SHP1 matrix type 1 = Standard, 2 = Y) or bmd2mmd --billboard.',
          '#ifndef SMS_BILLBOARD_%s' % safe_ident(name).upper(), '#define SMS_BILLBOARD_%s' % safe_ident(name).upper()]
    BL.append('// A bone\'s setting also moves its child bones (hierarchy shown by indentation).')
    order = []
    def walk(j, d):
        order.append((j, d))
        for c in range(nj):
            if bmd.joint_parent[c] == j:
                walk(c, d + 1)
    for r in range(nj):
        if bmd.joint_parent[r] < 0:
            walk(r, 0)
    for j, d in order:
        BL.append('#define %-40s %-30s // %s%s  (game: %s%s)' % (
            'SMS_BB_' + jid[j], BB_MACROS[joint_mode[j]], '  ' * d, jnames[j], BB_MODES[joint_game.get(j, 0)],
            '' if j in geom else ', no geometry'))
    for (ji, gm), (mc, mode) in shape_macros.items():
        BL.append('#define %-40s %-30s // only the SHP1-billboarded shapes of "%s" (game: %s)' % (mc, BB_MACROS[mode], jnames[ji], BB_MODES[gm]))
    if anchor:
        BL.append('')
        BL.append('// ---- placement after the billboard (SMS_ANCHOR) and code-driven tevColor[0].a (SMS_TEVREG0_ALPHA)')
        BL += anchor.splitlines()
    BL.append('#endif')
    open(os.path.join(outdir, 'fx', bb_file), 'w', encoding='utf-8').write('\n'.join(BL) + '\n')
    combined = ['// %s_all.fx - assign this ONE effect to the whole model in MMEffect.' % name,
                '// Every material gets its own technique, routed by MME "Subset" (PMX material index).',
                '#define SMS_COMBINED', '#include "sub/SMS_Common.fxsub"', '#include "%s"' % bb_file]
    disasm = ['%s - decompiled J3D materials (%s)' % (name, os.path.basename(path)), '']
    per_material_fx = []
    for pi, (mi, ji, gm) in enumerate(sub_order):
        m = bmd.materials[mi]
        bb = dict(chain=[(mc, jnames[a_], rest_axes(a_)) for mc, a_ in bb_chain(ji, gm)],
                  bone=jnames[ji], game=BB_MODES[gm], file='fx/' + bb_file)
        g = MatGen(bmd, mi, pi, tex_files, anims.get(m['name']), kalpha_morphs, prefix=sub_prefix(mi, ji, gm), bb=bb,
                   uvmorph=uvm_ks.get(m['name'], ()), hide_morphs=hide_of.get(pi, ()),
                   brk=brk_of.get(m['name']), origin=tuple(bones[ji]['pos']))
        code, used = g.fxsub('../tex/')
        base = sub_base(mi, ji, gm)
        open(os.path.join(outdir, 'fx', 'sub', base + '.fxsub'), 'w', encoding='utf-8').write(code)
        open(os.path.join(outdir, 'fx', base + '.fx'), 'w', encoding='utf-8').write(
            '// Per-material effect for "%s" (PMX material #%d, bone "%s").\n'
            '// Assign in MMEffect > Effect Assignment > (model) > subset %d.\n'
            '#include "sub/SMS_Common.fxsub"\n#include "%s"\n#include "sub/%s.fxsub"\n' % (pmx_mats[pi]['name'], pi, jnames[ji], pi, bb_file, base))
        combined.append('#include "sub/%s.fxsub"' % base)
        per_material_fx.append((pi, 'fx/%s.fx' % base))
        dis = code.split('/* GX state disassembly')[1].split('*/')[0]
        disasm.append('=== [%d] %s  (PMX #%d, bone %s, billboard %s)' % (mi, m['name'], pi, jnames[ji], bb_effective(ji, gm)) + dis)
    open(os.path.join(outdir, 'fx', name + '_all.fx'), 'w', encoding='utf-8').write('\n'.join(combined) + '\n')
    # auto-applied: one combined effect (Subset-routed techniques) for the whole model
    write_emd(os.path.join(outdir, name + '.emd'), 'fx/%s_all.fx' % name)
    # alternative: the per-material effects assigned subset by subset (load manually in MMEffect)
    write_emd(os.path.join(outdir, name + '_per_material.emd'), None, per_material_fx)
    open(os.path.join(outdir, name + '_materials_disasm.txt'), 'w', encoding='utf-8').write('\n'.join(disasm))
    return bmd, mat_order, V


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('bmd'); ap.add_argument('outdir')
    ap.add_argument('--scale', type=float, default=DEFAULT_SCALE, help='game units -> MMD units (default %g)' % DEFAULT_SCALE)
    ap.add_argument('--name')
    ap.add_argument('--tex', choices=['dds', 'png'], default='dds', help='texture output format (default dds with mipmaps)')
    ap.add_argument('--kalpha-morph', type=int, action='append', default=[], metavar='N',
                    help='add a PMX material morph "KN_Alpha_0" that fades TEV konst colour N alpha to 0 (via MME CONTROLOBJECT)')
    ap.add_argument('--brk', action='append', default=[], metavar='FILE.brk',
                    help='TEV colour register animation (TRK1), looped on the MMD timeline in the effects. Repeatable')
    ap.add_argument('--hide-morph', action='append', default=None, metavar='NAME=JOINT[,JOINT...]',
                    help='add a PMX material morph NAME that hides every material on these joints and their child joints '
                         '(weight 1 = gone; the effects read it via CONTROLOBJECT). Repeatable. Default for map: '
                         'Hide_Interiors=01house,cafe (boathouse and cafe interiors); --no-hide-morphs turns defaults off')
    ap.add_argument('--no-hide-morphs', action='store_true', help='no hide morphs, not even the model\'s defaults')
    ap.add_argument('--model-scale-morph', action='append', default=[], metavar='NAME=SX[,SY,SZ]',
                    help='vertex morph NAME scaling the whole model about its origin (weight 1 = the factors). Repeatable')
    ap.add_argument('--scale-morphs', nargs='+', default=[], metavar='JOINT',
                    help='add per-axis vertex morphs JOINT_sx/_sy/_sz (or "all") so bck2vmd can drive joint scale')
    ap.add_argument('--btk', action='append', default=[], help='.btk texture animation(s) to bake into the shaders')
    ap.add_argument('--btk-mode', choices=('shader', 'uvmorph'), default='shader',
                    help='shader: bake the .btk into the effects (default). uvmorph: PMX UV morphs + <name>_btk.vmd that plays them')
    ap.add_argument('--btk-loops', type=int, default=1, help='uvmorph: times the animation repeats in the VMD')
    ap.add_argument('--btk-tol', type=float, default=1e-4, help='uvmorph: largest UV error allowed when thinning VMD keys')
    ap.add_argument('--btk-adduv-shader', action='store_true',
                    help='uvmorph: keep animations of TEX1/TEX2 (additional UV) in the shader instead of additional-UV morphs')
    ap.add_argument('--bmt', help='optional .bmt material table that overrides the model\'s MAT3/TEX1')
    ap.add_argument('--billboard', action='append', default=[], metavar='JOINT=MODE',
                    help='bone billboard setting: Off, Standard, StandardPerspective, Rotation, RotationPerspective, '
                         'Y or YPerspective. JOINT may be "all". Default: from the BMD (SHP1 matrix type).')
    ap.add_argument('--normalize-normals', action='store_true',
                    help='store unit-length normals (default: exact GX-decoded normals, length kept)')
    ap.add_argument('--smooth-angle', type=float, default=60.0, metavar='DEG',
                    help='for shapes without BMD normals: crease angle of the generated smooth normals '
                         '(default 60: terrain and curved surfaces smooth, box corners stay crisp. '
                         '180 = blend everything)')
    ap.add_argument('--mmd-unlit', choices=('auto', 'all', 'none'), default='auto',
                    help='give materials the game never lights a white toon + emissive colour so MMD\'s own '
                         'shading does not darken them: auto = models without BMD normals (sky, sea, palms...), '
                         'all = every unlit material, none = off')
    ap.add_argument('--sky', dest='sky', action='store_true', default=None,
                    help='treat as a sky dome (no self-shadow). Default: detected automatically')
    ap.add_argument('--no-sky', dest='sky', action='store_false')
    a = ap.parse_args()
    convert(a.bmd, a.outdir, a.scale, a.name or os.path.splitext(os.path.basename(a.bmd))[0], a.bmt, a.btk, a.tex,
            a.kalpha_morph, a.scale_morphs, parse_bb_overrides(a.billboard), a.normalize_normals, a.smooth_angle,
            a.mmd_unlit, a.sky, a.btk_mode, a.btk_loops, a.btk_tol, not a.btk_adduv_shader,
            [] if a.no_hide_morphs else (parse_hide_morphs(a.hide_morph) if a.hide_morph else None), a.brk,
            model_scale_morphs=[dict(name=n_, factors=(lambda v: v * 3 if len(v) == 1 else v)(
                [float(x) for x in f_.split(',')])) for n_, f_ in (m_.split('=', 1) for m_ in a.model_scale_morph)])
