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
import j3d, gxtex, j3danim, dds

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
        sk = V['skin'][i] if 'skin' in V else None
        if sk is not None and len(sk) > 2:      # BDEF4
            sk = (sk + [(0, 0.0)] * 4)[:4]
            w.p('B', 2)
            for b_, _ in sk: w.idx(bs, int(b_))
            for _, wt in sk: w.p('f', float(wt))
        elif sk is not None and len(sk) == 2:   # BDEF2
            w.p('B', 1); w.idx(bs, int(sk[0][0])); w.idx(bs, int(sk[1][0])); w.p('f', float(sk[0][1]))
        elif 'bone2' in V and V['bone2'][i] >= 0 and V['weight'][i] < 1.0:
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
        w.p('4f', *m['diffuse']); w.p('3f', 0, 0, 0); w.p('f', 5.0); w.p('3f', *m['ambient'])
        # 0x02 = MMD ground shadow: always off (stage geometry and props shouldn't cast it)
        w.p('B', m['flags'] & ~0x02); w.p('4f', 0, 0, 0, 1); w.p('f', 0.0)
        w.idx(ts, m['tex']); w.idx(ts, -1); w.p('B', 0)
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
        if mo.get('type', 8) == 1:      # vertex morph
            w.s(mo['name']); w.s(mo.get('name_en', mo['name'])); w.p('B', mo.get('panel', 4)); w.p('B', 1)
            w.p('i', len(mo['offsets']))       # count before the offsets (PMX 2.0 layout)
            vfmt = {1: 'B', 2: 'H', 4: 'i'}[vs]
            for vi, dv in mo['offsets']:
                w.p(vfmt, int(vi)); w.p('3f', *dv)
            continue
        w.s(mo['name']); w.s(mo.get('name_en', mo['name'])); w.p('B', mo.get('panel', 4)); w.p('B', 8)
        w.p('i', len(mo['materials']))
        for mi in mo['materials']:
            w.idx(ms, mi); w.p('B', 0)
            w.p('4f', 1, 1, 1, 1); w.p('3f', 1, 1, 1); w.p('f', 1); w.p('3f', 1, 1, 1)
            w.p('4f', 1, 1, 1, 1); w.p('f', 1); w.p('4f', 1, 1, 1, 1); w.p('4f', 1, 1, 1, 1); w.p('4f', 1, 1, 1, 1)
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


SUN_DIR_GAME = np.array([200000.0, 500000.0, 200000.0])   # scene.bin 太陽（オブジェクト）
SUN_COLOR = np.array([1.0, 1.0, 1.0])
SPEC_SHININESS = 16.0   # GXInitLightShininess value assumed for the specular sun (not stored in the files)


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
                    # GX_AF_SPEC: attn = poly(N.H) with GXInitLightShininess; baked with H = L (view from the sun)
                    x = np.where(ndl[vid] >= 0, np.maximum(ndl[vid], 0), 0)
                    att = spec_attn(x, SPEC_SHININESS)
                else:
                    att = np.ones_like(d)   # spot/none: the sun is effectively at infinity
                # light slots: 0 = sun, 1 = sub-sun (black in scene.bin), 2 = specular sun
                # Slots 0 and 2 are both the sun (2 only differs by its specular attenuation, which
                # is already in `att` for SPEC channels). Summing both doubled the diffuse term and
                # blew the baked lighting out, so the sun is applied once if either is enabled.
                diff = np.zeros((len(vid), 1 if ci % 2 else 3))
                if ch['litmask'] & 0b101:
                    diff += (d * att)[:, None] * (sun_color[comp] if not ci % 2 else np.ones(1))
                val = mat * np.clip(amb + diff, 0, 1)
            else:
                val = mat
            res.append(val)
        ch0[vid] = np.column_stack([res[0], res[1]]); ch1[vid] = np.column_stack([res[2], res[3]])
    return np.clip(ch0, 0, 1), np.clip(ch1, 0, 1)


def smooth_normals(pos, nrm, crease_deg=60.0):
    """Average normals of vertices that share a position (UV/colour seams) when they are within
    the crease angle, so shading is continuous across seams but hard edges stay hard."""
    cos_c = math.cos(math.radians(crease_deg))
    key = np.round(pos / 1e-4).astype(np.int64)
    groups = {}
    for i, k in enumerate(map(tuple, key)):
        groups.setdefault(k, []).append(i)
    out = nrm.copy()
    for ids in groups.values():
        if len(ids) < 2: continue
        n = nrm[ids]; dots = n @ n.T
        for a, i in enumerate(ids):
            m = n[dots[a] >= cos_c].sum(0); L = np.linalg.norm(m)
            if L > 1e-9: out[i] = m / L
    return out


def build_geometry(bmd, scale, normals='authored'):
    vtx = bmd.vtx
    P = vtx[9]; N = vtx.get(10); C0 = vtx.get(11); C1 = vtx.get(12)
    T = [vtx.get(13 + i) for i in range(8)]
    keymap = {}
    pos, nrm, uv, uv1, clr0, clr1, bone, has_n, vshape = [], [], [], [], [], [], [], [], []
    skins = []
    shape_tris = {}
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
                    weighted, ji = bmd.drw[drw]
                    skin = None
                    if weighted:
                        # Envelope (skinned) vertex: keep every influence (up to 4 -> PMX BDEF4).
                        # In the bind pose joint_world * inverseBind = identity, so the rest
                        # position / normal are the raw model-space P / N (no joint matrix).
                        inf = sorted(bmd.evp[ji], key=lambda t: -t[1])[:4]
                        tw = sum(x[1] for x in inf) or 1.0
                        skin = [(int(j_), float(w_) / tw) for j_, w_ in inf]
                        ji = skin[0][0]
                    key = (si, v[9], v.get(10, -1), v.get(11, -1), v.get(12, -1),
                           v.get(13, -1), v.get(14, -1), v.get(15, -1), ji,
                           tuple(skin) if skin else None)   # per shape: baked lighting is per material
                    vi = keymap.get(key)
                    if vi is None:
                        vi = len(pos); keymap[key] = vi
                        M = np.eye(4) if skin else bmd.joint_world[ji]
                        p = M @ np.r_[P[v[9]], 1.0]
                        pos.append(p[:3]); skins.append(skin or [(int(ji), 1.0)])
                        if N is not None and 10 in v:
                            # Normals are covectors: under a joint transform they must
                            # use the inverse-transpose of the linear transform.  Using
                            # the position matrix directly only works for rigid/uniform
                            # scale and produces incorrect PMX lighting for scaled joints.
                            linear = M[:3, :3]
                            try:
                                normal_matrix = np.linalg.inv(linear).T
                            except np.linalg.LinAlgError:
                                # Degenerate bind transforms can occur in game assets.
                                normal_matrix = np.linalg.pinv(linear).T
                            nn = normal_matrix @ np.asarray(N[v[10]], dtype=float)
                            nn_len = np.linalg.norm(nn)
                            if np.isfinite(nn_len) and nn_len > 1e-12:
                                nn = nn / nn_len
                                nrm.append(nn); has_n.append(True)
                            else:
                                nrm.append(np.zeros(3)); has_n.append(False)
                        else:
                            nrm.append(np.zeros(3)); has_n.append(False)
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
    # fill missing normals with smooth face normals
    if not has_n.all():
        acc = np.zeros_like(pos)
        tt = np.array([t for ts in shape_tris.values() for t in ts])
        a, b, c = pos[tt[:, 0]], pos[tt[:, 1]], pos[tt[:, 2]]
        fn = np.cross(b - a, c - a)  # front-facing normal for CW-front left-handed
        for k in range(3):
            np.add.at(acc, tt[:, k], fn)
        l = np.linalg.norm(acc, axis=1, keepdims=True)
        # Vertices shared by opposing faces (double-sided planes) sum to ~0; fall back to
        # the normal of the first incident face so no vertex ends up with a zero normal.
        weak = (l[:, 0] < 1e-9 * max(l.max(), 1e-12)) & ~has_n
        if weak.any():
            first = np.zeros_like(pos); seen = np.zeros(len(pos), bool)
            for k in range(3):
                vi = tt[:, k]; new = ~seen[vi]
                first[vi[new]] = fn[new]; seen[vi[new]] = True
            acc[weak] = first[weak]; l = np.linalg.norm(acc, axis=1, keepdims=True)
        l[l == 0] = 1
        nrm[~has_n] = (acc / l)[~has_n]
    l = np.linalg.norm(nrm, axis=1, keepdims=True); l[l == 0] = 1
    nrm = nrm / l
    if normals == 'smooth':
        nrm = smooth_normals(pos, nrm)
    elif normals == 'flat':
        tt = np.array([t for ts in shape_tris.values() for t in ts])
        nrm = nrm.copy()   # per-vertex normals can't be flat when shared; weld-split is not done, use face of first use
        a, b, c = pos[tt[:, 0]], pos[tt[:, 1]], pos[tt[:, 2]]
        fn = np.cross(b - a, c - a); fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
        done = np.zeros(len(pos), bool)
        for k in range(3):
            vi = tt[:, k]; new = ~done[vi]; nrm[vi[new]] = fn[new]; done[vi[new]] = True
    return dict(pos=pos, nrm=nrm, uv=np.array(uv, float), uv1=np.array(uv1, float),
                clr0=np.array(clr0, float), clr1=np.array(clr1, float), bone=np.array(bone), shape=np.array(vshape), skin=skins,
                has_clr1=12 in vtx), shape_tris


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
    def __init__(self, bmd, mi, pmx_index, tex_files, anims=None, kalpha_morphs=()):
        self.kalpha_morphs = [(k, n) for k, n in kalpha_morphs if uses_konst_alpha(bmd.materials[mi], k)]
        self.anims = anims or {}   # texmtx index -> BTK anim
        self.uses_scene = False
        self.anim_duration = 0
        self.bmd = bmd; self.m = bmd.materials[mi]; self.mi = mi
        self.pmx_index = pmx_index; self.tex_files = tex_files
        self.P = 'M%02d_' % mi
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
        # vertex shader
        L.append('SMS_VSOUT %sVS(SMS_VSIN In)' % P)
        L.append('{')
        L.append('    SMS_VSOUT Out = (SMS_VSOUT)0;')
        L.append('    Out.Pos = mul(In.Pos, WorldViewProjMatrix);')
        L.append('    Out.WPos = mul(In.Pos, WorldMatrix).xyz;')
        L.append('    Out.ScrPos = Out.Pos;')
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
        L.append('    float4 r0 = %sTEVREG0, r1 = %sTEVREG1, r2 = %sTEVREG2, prev = %sTEVREG3;' % (P, P, P, P))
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
int    SMS_Chan1Mode    < string UIName = "Ch1 mode (0 bake,1 live,2 unlit)"; string UIWidget = "Spinner"; int UIMin = 0; int UIMax = 2; > = 0;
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

float SMS_SpecShininess < string UIName = "Specular shininess (live)"; string UIWidget = "Slider"; float UIMin = 1; float UIMax = 64; > = 16.0;

// GX diffuse function: 0 = NONE, 1 = SIGN, 2 = CLAMP. Single directional MMD light.
float3 SMS_Light(int diffuseFn, float3 n, float4 pos)
{
    float3 N = normalize(mul(n, (float3x3)WorldMatrix));
    float d = dot(N, -LightDirection);
    if (diffuseFn == 2) d = saturate(d);
    if (diffuseFn == 0) d = 1.0;
    return LightDiffuse * d;
}

// GX_AF_SPEC light (GXInitLightShininess): N.H with the real camera, x^2 / (s/2 + (1 - s/2) x^2)
float3 SMS_LightSpec(int diffuseFn, float3 n, float4 pos)
{
    float3 N = normalize(mul(n, (float3x3)WorldMatrix));
    float3 L = -LightDirection;
    float3 E = normalize(CameraPosition - mul(pos, WorldMatrix).xyz);
    float3 H = normalize(L + E);
    float x = dot(N, L) >= 0 ? saturate(dot(N, H)) : 0;
    float s = SMS_SpecShininess;
    float att = saturate(x * x / max(s * 0.5 + (1 - s * 0.5) * x * x, 1e-4));
    float d = dot(N, L);
    if (diffuseFn == 2) d = saturate(d);
    if (diffuseFn == 0) d = 1.0;
    return LightDiffuse * d * att;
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
    float3 N = normalize(mul(n, (float3x3)WorldViewMatrix));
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

float4 SMS_Output(float4 c)
{
    c = saturate(c);
    c.rgb *= SMS_Brightness;
    c.a *= SMS_MatDiffuse.a;
    return c;
}

// Stages have no MMD edge outline or ground shadow; keep default zplot (self-shadow caster).
technique SMS_EdgeTec   < string MMDPass = "edge";   > { }
technique SMS_ShadowTec < string MMDPass = "shadow"; > { }
'''


# ======================================================================= main
def convert(path, outdir, scale, name, bmt=None, btks=(), tex_format='dds', kalpha_morphs=(), scale_morphs=(), normals='authored'):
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
            an['duration'] = A['duration']
            anims.setdefault(an['material'], {})[an['texmtx']] = an
        print('  applied texture animation %s (%d frames, %d texmtx tracks)' % (os.path.basename(btk), A['duration'], len(A['anims'])))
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
    V, shape_tris = build_geometry(bmd, scale, normals)

    # ---- material order: OPA (flag 1) -> EDGE (2) -> XLU (4), INF1 order inside each
    inf_order = []
    for t, idx in bmd.hier:
        if t == 0x12 and idx not in inf_order:
            inf_order.append(idx)
    groups = {}
    for si in inf_order:
        groups.setdefault(bmd.shape_material[si], []).append(si)
    mat_order = sorted(groups, key=lambda mi: ({1: 0, 2: 1, 4: 2}.get(bmd.materials[mi]['flag'], 1), inf_order.index(groups[mi][0])))

    pmx_tex = []; pmx_tex_idx = {}
    def tex_index(fn):
        if fn not in pmx_tex_idx:
            pmx_tex_idx[fn] = len(pmx_tex); pmx_tex.append('tex\\' + fn)
        return pmx_tex_idx[fn]

    faces = []; pmx_mats = []
    for pi, mi in enumerate(mat_order):
        m = bmd.materials[mi]
        tris = [t for si in groups[mi] for t in shape_tris[si]]
        faces += tris
        ti = -1
        for st in m['stages']:
            tm = st['order']['texmap']
            if tm < 8 and m['texno'][tm] is not None:
                ti = tex_index(tex_files[m['texno'][tm]]); break
        mc = m['matcolor'][0]
        flags = 0x08 | 0x04  # receive + cast self-shadow
        if m['cull'] == 0: flags |= 0x01
        pmx_mats.append(dict(name=m['name'], name_en=m['name'], diffuse=(mc[0] / 255, mc[1] / 255, mc[2] / 255, 1.0),
                             ambient=(0.5, 0.5, 0.5), flags=flags, tex=ti,
                             memo='J3D mat %d  fx\\%02d_%s.fx' % (mi, mi, safe_ident(m['name'])), nidx=len(tris) * 3))

    bones = []
    for ji, j in enumerate(bmd.joints):
        wp = bmd.joint_world[ji][:3, 3] * np.array([1, 1, -1]) * scale
        bones.append(dict(name=j['name'], pos=wp, parent=bmd.joint_parent[ji]))

    ch0, ch1 = bake_channels(bmd, V, bmd.shape_material)
    add = [np.column_stack([V['uv1'][:, :2], ch0[:, 0:2]]),      # AddUV1: TEX1 | ch0.rg
           V['clr0'],                                               # AddUV2: CLR0 vertex colour
           ch1,                                                     # AddUV3: light channel 1
           np.column_stack([V['uv1'][:, 2:4], ch0[:, 2:4]])]       # AddUV4: TEX2 | ch0.ba
    morphs = []
    for k in kalpha_morphs:
        targets = [pi for pi, mi in enumerate(mat_order) if uses_konst_alpha(bmd.materials[mi], k)]
        if targets:
            morphs.append(dict(name='K%d_Alpha_0' % k, name_en='K%d Alpha 0' % k, panel=4, materials=targets))
            print('  morph K%d_Alpha_0 -> PMX materials %s' % (k, targets))
        else:
            print('  no material uses K%d alpha; morph skipped' % k)
    kalpha_morphs = [(k, 'K%d_Alpha_0' % k) for k in kalpha_morphs]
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
    model = dict(morphs=morphs, name=name, comment='Converted from %s' % os.path.basename(path) + (' + %s' % os.path.basename(bmt) if bmt else '') +
        ' by bmd2mmd. UV=TEX0, AddUV1=TEX1+LightCh0.rg, AddUV2=CLR0 vertex color, AddUV3=LightCh1, AddUV4=TEX2+LightCh0.ba (channels baked with the game sun).',
        verts=dict(pos=V['pos'], nrm=V['nrm'], uv=V['uv'], add=add, bone=V['bone'], skin=V['skin']),
        n_adduv=len(add), faces=np.array(faces).reshape(-1), materials=pmx_mats, bones=bones, textures=pmx_tex)
    pmx_path = os.path.join(outdir, name + '.pmx')
    write_pmx(pmx_path, model)
    print('  PMX: %d verts, %d tris, %d materials, %d textures -> %s' % (len(V['pos']), len(faces), len(pmx_mats), len(pmx_tex), pmx_path))

    # ---- shaders
    open(os.path.join(outdir, 'fx', 'sub', 'SMS_Common.fxsub'), 'w', encoding='utf-8').write(COMMON_FXSUB)
    combined = ['// %s_all.fx - assign this ONE effect to the whole model in MMEffect.' % name,
                '// Every material gets its own technique, routed by MME "Subset" (PMX material index).',
                '#define SMS_COMBINED', '#include "sub/SMS_Common.fxsub"']
    disasm = ['%s - decompiled J3D materials (%s)' % (name, os.path.basename(path)), '']
    per_material_fx = []
    for pi, mi in enumerate(mat_order):
        m = bmd.materials[mi]
        g = MatGen(bmd, mi, pi, tex_files, anims.get(m['name']), kalpha_morphs)
        code, used = g.fxsub('../tex/')
        base = '%02d_%s' % (mi, safe_ident(m['name']))
        open(os.path.join(outdir, 'fx', 'sub', base + '.fxsub'), 'w', encoding='utf-8').write(code)
        open(os.path.join(outdir, 'fx', base + '.fx'), 'w', encoding='utf-8').write(
            '// Per-material effect for "%s" (PMX material #%d).\n'
            '// Assign in MMEffect > Effect Assignment > (model) > subset %d.\n'
            '#include "sub/SMS_Common.fxsub"\n#include "sub/%s.fxsub"\n' % (m['name'], pi, pi, base))
        combined.append('#include "sub/%s.fxsub"' % base)
        per_material_fx.append((pi, 'fx/%s.fx' % base))
        dis = code.split('/* GX state disassembly')[1].split('*/')[0]
        disasm.append('=== [%d] %s  (PMX #%d)' % (mi, m['name'], pi) + dis)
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
    ap.add_argument('--scale', type=float, default=0.125, help='game units -> MMD units (default 0.125: 1 cm = 1/8 MMD unit, Mario ~ Miku height)')
    ap.add_argument('--name')
    ap.add_argument('--tex', choices=['dds', 'png'], default='dds', help='texture output format (default dds with mipmaps)')
    ap.add_argument('--kalpha-morph', type=int, action='append', default=[], metavar='N',
                    help='add a PMX material morph "KN_Alpha_0" that fades TEV konst colour N alpha to 0 (via MME CONTROLOBJECT)')
    ap.add_argument('--scale-morphs', nargs='+', default=[], metavar='JOINT',
                    help='add per-axis vertex morphs JOINT_sx/_sy/_sz (or "all") so bck2vmd can drive joint scale')
    ap.add_argument('--btk', action='append', default=[], help='.btk texture animation(s) to bake into the shaders')
    ap.add_argument('--normals', choices=['authored', 'smooth', 'flat'], default='authored',
                    help='authored = BMD normals (default); smooth = also weld normals across UV/colour seams (60deg crease); flat = face normals')
    ap.add_argument('--bmt', help='optional .bmt material table that overrides the model\'s MAT3/TEX1')
    a = ap.parse_args()
    convert(a.bmd, a.outdir, a.scale, a.name or os.path.splitext(os.path.basename(a.bmd))[0], a.bmt, a.btk, a.tex, a.kalpha_morph, a.scale_morphs, a.normals)
