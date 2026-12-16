"""btk_morph: J3D texture-matrix animation (.btk) -> PMX UV morphs + a VMD that plays them.

A BTK animates a texture matrix per material:  uv' = M * uv + t  with
    M = [[sx*cos r, -sx*sin r], [sy*sin r, sy*cos r]]   and the matrix applied about a centre c,
i.e.  uv' - uv = (m00-1)(u-cu) + m01 (v-cv) + tu   and   m10 (u-cu) + (m11-1)(v-cv) + tv.
Every term is a morph weight times a fixed per-vertex offset, so six UV morphs per animated texture matrix
reproduce it exactly (weights: m00-1, m01, m10, m11-1, tu, tv; the weights are sampled from the Hermite
curves at every frame, J3D runs at 30 fps like the MMD timeline, then thinned to the keys that matter).

Morph names (<= 15 Shift-JIS bytes, what VMD can address):  UV<mat>_<texmtx><uv channel><term><sign>
    term  a m00-1 | b m01 | c m10 | d m11-1 | u tu | v tv      sign  + / -  (weights stay in 0..1)
    uv channel  0 = TEX0 (PMX UV), 1 = TEX1 (AddUV1), 2 = TEX2 (AddUV4)
A weight that would leave 0..1 is scaled into range by scaling the morph's offsets instead.
"""
import math, struct
import numpy as np
import j3danim
from bck2vmd import sjis

CHANNEL = {'TEX0': (0, 3), 'TEX1': (1, 4), 'TEX2': (2, 7)}     # GX source -> (channel digit, PMX UV morph type)
TERMS = 'abcduv'


def hermite_arr(keys, t):
    """vectorised j3danim.hermite"""
    t = np.asarray(t, float)
    if len(keys) == 1:
        return np.full(t.shape, keys[0][1])
    ks = np.array(keys, float)
    idx = np.searchsorted(ks[:, 0], t, side='left')
    out = np.where(idx == 0, ks[0, 1], ks[-1, 1])
    mid = (idx > 0) & (idx < len(ks))
    a, b = ks[np.clip(idx - 1, 0, len(ks) - 1)], ks[np.clip(idx, 0, len(ks) - 1)]
    dt = np.where(mid, b[:, 0] - a[:, 0], 1.0)
    u = np.where(mid, (t - a[:, 0]) / dt, 0.0)
    h1 = 2 * u ** 3 - 3 * u ** 2 + 1; h2 = -2 * u ** 3 + 3 * u ** 2; h3 = u ** 3 - 2 * u ** 2 + u; h4 = u ** 3 - u ** 2
    seg = h1 * a[:, 1] + h2 * b[:, 1] + (h3 * a[:, 3] + h4 * b[:, 2]) * dt
    return np.where(mid, seg, out)


def eligible(mat, k, tg_src):
    """texture sources (TEX0/1/2) a texture matrix k is applied to, or None if the morph route can't represent it
    (env/projection mapping, a non-UV source, or unused)"""
    tm = mat['texmtx'][k] if k < len(mat['texmtx']) else None
    if tm is None or (tm['info'] & 0x3F) != 0:
        return None
    srcs = []
    for tg in mat['texgens']:
        if tg['mtx'] != 60 and 30 <= tg['mtx'] < 60 and (tg['mtx'] - 30) // 3 == k:
            s = tg_src.get(tg['src'])
            if tg['type'] == 10 or s not in CHANNEL:
                return None
            srcs.append(s)
    return srcs or None


def series(an, nframes):
    """per-frame weights of the six terms, frames 0..nframes-1 (the animation wraps like the game's does)"""
    dur = max(an['duration'], 1)
    t = np.arange(nframes) % dur
    ax = an['axes']
    sx, sy = hermite_arr(ax['U']['scale'], t), hermite_arr(ax['V']['scale'], t)
    r = hermite_arr(ax['W']['rot'], t)
    tu, tv = hermite_arr(ax['U']['trans'], t), hermite_arr(ax['V']['trans'], t)
    c, s = np.cos(r), np.sin(r)
    return dict(a=sx * c - 1, b=-sx * s, c=sy * s, d=sy * c - 1, u=tu, v=tv)


def reduce_keys(v, eps):
    """indices of the keys that keep linear interpolation within eps of the samples (Ramer-Douglas-Peucker)"""
    n = len(v)
    if n < 3 or np.ptp(v) <= eps:
        return np.array([0]) if np.ptp(v) <= eps else np.arange(n)
    keep = np.zeros(n, bool); keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        x = np.arange(i + 1, j)
        err = np.abs(v[i + 1:j] - (v[i] + (v[j] - v[i]) * (x - i) / (j - i)))
        m = int(err.argmax())
        if err[m] > eps:
            k = i + 1 + m; keep[k] = True; stack += [(i, k), (k, j)]
    return np.flatnonzero(keep)


def build(bmd, V, anims, tg_src, loops=1, tol=1e-4, adduv=True):
    """anims: {material name: {texmtx: btk anim}}.  Returns (morphs, keys, handled, specs, notes):
    morphs for write_pmx, keys [(frame, name, weight)], handled {material name: {texmtx}}, specs for verify(), notes."""
    morphs, keys, handled, specs, notes = [], [], {}, [], []
    base_uv = {0: V['uv'], 1: V['uv1'][:, :2], 2: V['uv1'][:, 2:4]}
    for mi, mat in enumerate(bmd.materials):
        for k, an in sorted(anims.get(mat['name'], {}).items()):
            srcs = eligible(mat, k, tg_src)
            if srcs is None:
                notes.append('%s TEXMTX%d: not a plain UV transform (env/projection map or unused); kept in the shader' % (mat['name'], k))
                continue
            chans = sorted({CHANNEL[s][0] for s in srcs})
            if not adduv and chans != [0]:
                notes.append('%s TEXMTX%d: drives TEX1/TEX2 (additional UV); kept in the shader' % (mat['name'], k))
                continue
            verts = np.flatnonzero(np.array([bmd.shape_material[s] == mi for s in V['shape']]))
            if not len(verts):
                continue
            nframes = max(an['duration'], 1) * loops
            ser = series(an, nframes)
            cx, cy = an['center'][:2]
            for ch in chans:
                mtype = {0: 3, 1: 4, 2: 7}[ch]
                uv = base_uv[ch][verts]; dx, dy = uv[:, 0] - cx, uv[:, 1] - cy
                zero = np.zeros(len(verts)); one = np.ones(len(verts))
                base = dict(a=(dx, zero), b=(dy, zero), c=(zero, dx), d=(zero, dy), u=(one, zero), v=(zero, one))
                for term in TERMS:
                    w = ser[term]; peak = float(np.abs(w).max())
                    if peak < 1e-9:
                        continue
                    bx, by = base[term]
                    use = np.flatnonzero((np.abs(bx) > 1e-9) | (np.abs(by) > 1e-9))
                    if not len(use):
                        continue
                    K = max(1, math.ceil(peak - 1e-9))
                    extent = max(float(np.abs(np.r_[bx, by]).max()), 1e-6)
                    for sign, sc in ((1, '+'), (-1, '-')):
                        part = np.maximum(sign * w, 0) / K
                        if part.max() < 1e-9:
                            continue
                        name = 'UV%02d_%d%d%s%s' % (mi, k, ch, term, sc)
                        idx = reduce_keys(part, tol / (6 * K * extent))      # six terms add up: total error stays within tol
                        keys += [(int(f), name, float(part[f])) for f in idx]
                        offs = [(int(verts[i]), (sign * K * bx[i], sign * K * by[i], 0.0, 0.0)) for i in use]
                        morphs.append(dict(type=mtype, panel=4, name=name, offsets=offs,
                                           name_en='%s TEXMTX%d TEX%d %s%s' % (mat['name'], k, ch, term, sc)))
                specs.append(dict(mat=mi, k=k, ch=ch, an=an, verts=verts, uv=uv, center=(cx, cy), nframes=nframes))
            handled.setdefault(mat['name'], set()).add(k)
    return morphs, sorted(keys, key=lambda x: (x[0], x[1])), handled, specs, notes


def write_vmd(path, model_name, keys):
    with open(path, 'wb') as fp:
        fp.write(sjis('Vocaloid Motion Data 0002', 30)); fp.write(sjis(model_name, 20))
        fp.write(struct.pack('<I', 0)); fp.write(struct.pack('<I', len(keys)))
        for f, name, w in keys:
            fp.write(sjis(name, 15)); fp.write(struct.pack('<If', f, w))
        fp.write(struct.pack('<III', 0, 0, 0))


def read_vmd(path):
    d = open(path, 'rb').read()
    assert struct.unpack_from('<I', d, 50)[0] == 0
    n, = struct.unpack_from('<I', d, 54); out = {}
    for i in range(n):
        o = 58 + 23 * i
        out.setdefault(d[o:o + 15].split(b'\0')[0].decode('shift_jis'), []).append(struct.unpack_from('<If', d, o + 15))
    return {k: sorted(v) for k, v in out.items()}


def verify(pmx_path, vmd_path, specs, samples=60, seed=1):
    """read the written PMX and VMD back, apply the morph weights as MMD does (linear between keys) and compare
    with J3D's own texture matrix (Hermite curves -> SRT about the centre). Returns the worst UV error."""
    import check_pmx
    pm = check_pmx.read_pmx(pmx_path)
    morphs = {m[0]: m for m in pm['morphs']}
    vmd = read_vmd(vmd_path)
    rng = np.random.default_rng(seed)
    worst = 0.0
    for sp in specs:
        an = sp['an']; verts = sp['verts']
        pre = 'UV%02d_%d%d' % (sp['mat'], sp['k'], sp['ch'])
        mine = [m for n, m in morphs.items() if n.startswith(pre) and len(n) == len(pre) + 2]
        frames = np.unique(np.r_[0, sp['nframes'] - 1, rng.integers(0, sp['nframes'], samples)])
        sel = rng.choice(len(verts), min(len(verts), 80), replace=False)
        row_of = {int(verts[j]): r for r, j in enumerate(sel)}
        for f in frames:
            uv = sp['uv'][sel].copy(); got = uv.copy()
            for m in mine:
                kf = vmd.get(m[0])
                if not kf:
                    continue
                w = float(np.interp(f, [a for a, _ in kf], [b for _, b in kf]))
                for vi, off in zip(m[2], m[4]):
                    if vi in row_of:
                        got[row_of[vi]] += w * np.array(off[:2])
            # J3D: scale/rotate about the centre, then translate
            t = f % max(an['duration'], 1); ax = an['axes']; hv = j3danim.hermite
            sx, sy = hv(ax['U']['scale'], t), hv(ax['V']['scale'], t); r = hv(ax['W']['rot'], t)
            tx, ty = hv(ax['U']['trans'], t), hv(ax['V']['trans'], t)
            cx, cy = sp['center']; c, s = math.cos(r), math.sin(r)
            m00, m01, m10, m11 = sx * c, -sx * s, sy * s, sy * c
            want = np.column_stack([m00 * uv[:, 0] + m01 * uv[:, 1] + tx + cx - (m00 * cx + m01 * cy),
                                    m10 * uv[:, 0] + m11 * uv[:, 1] + ty + cy - (m10 * cx + m11 * cy)])
            worst = max(worst, float(np.abs(want - got).max()))
    return worst
