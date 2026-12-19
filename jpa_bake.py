"""jpa_bake: bake a JParticle emitter (as jpa2pmx decodes it) into a PMX + bone VMD + morph VMD that play in plain
MikuMikuDance, no MME needed.  jpa2pmx.py --bake calls this; the generated .fx still works on the baked PMX.

The particle motion is the same math as the jpa2pmx vertex shader (ported 1:1 to numpy, same per-particle randoms),
evaluated once per MMD frame (30 game frames per second, MMD frame 0 = effect frame 0):

  <name>_baked.pmx        one bone "p###" per particle (child of "emitter") carrying crossed quads (3 for billboards,
                          2 for Y-billboards and velocity-stretched shapes), one material per particle; the quads rest
                          collapsed at the bone and get their size from morphs, so a dead particle is simply size 0
  <name>_baked.vmd        bone keys: every particle's position (and, for stretched shapes, its direction)
  <name>_baked_morph.vmd  morph keys: per-particle size (p###_size, or p###_sx/_sy when X and Y scale differently),
                          per-particle fade (p###_fade, material morph: alpha x (1 - weight)) and the texture scroll:
                          UV morphs p###_su / p###_sv per particle by its age (as the game), or one texture-wide pair
                          uv_scroll_u / uv_scroll_v by timeline frame when that would pass MMD's 255 morphs

Load the PMX, then both VMDs onto it.  With MME the .emd still applies <name>.fx, which draws the camera-facing
particles itself (one quad per particle) and ignores the bones and morphs; leave its Start frame/Speed at 0/1 and it
stays in step with the VMDs.
"""
import os, math, struct
import numpy as np

MMD_MORPH_LIMIT = 255        # MMD lists at most 255 morphs in the facial display frame (PMD heritage)
LINEAR = bytes([20, 20, 0, 0, 20, 20, 20, 20, 107, 107, 107, 107, 107, 107, 107, 107] * 4)


def _norm(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-30)


def _rand_dir(u, v):
    z = u * 2 - 1; a = v * 6.2831853; r = np.sqrt(np.clip(1 - z * z, 0, 1))
    return np.stack([r * np.cos(a), z, r * np.sin(a)], -1)


def _integrate(v0, a, d, t):
    """shader Integrate(): position after t frames with per-frame drag d and constant acceleration a"""
    k = -np.log(np.maximum(d, 1e-4))[:, None]; t_ = t[:, None]
    small = k < 1e-4
    ks = np.where(small, 1.0, k)
    e = np.exp(-ks * t_)
    out = (a / ks) * t_ + (v0 - a / ks) * (1 - e) / ks
    return np.where(small, v0 * t_ + 0.5 * a * t_ * t_, out)


def _timing(p, tin, tout, vin, vbase, vout):
    return np.where(p < tin, vin + (vbase - vin) * (p / max(tin, 1e-4)),
                    np.where(p > tout, vbase + (vout - vbase) * ((p - tout) / max(1 - tout, 1e-4)), vbase))


def key_value(keys, loop, t):
    """KFA1 Hermite keys [(frame, value, tanIn, tanOut)] at emitter time(s) t, like the shader's Key_ functions"""
    t = np.asarray(t, float)
    T = keys[-1][0]
    if loop and T > 0:
        t = np.fmod(np.maximum(t, 0), T)
    out = np.full(t.shape, keys[-1][1])
    out = np.where(t <= keys[0][0], keys[0][1], out)
    done = t <= keys[0][0]
    for a, c in zip(keys, keys[1:]):
        dt = c[0] - a[0]; u = (t - a[0]) / dt; u2 = u * u; u3 = u2 * u
        v = (2 * u3 - 3 * u2 + 1) * a[1] + (-2 * u3 + 3 * u2) * c[1] + ((u3 - 2 * u2 + u) * a[3] + (u3 - u2) * c[2]) * dt
        sel = ~done & (t <= c[0])
        out = np.where(sel, v, out); done |= sel
    return out


def simulate(P, rnd, frame):
    """The jpa2pmx vertex shader at MMD frame `frame` (Start frame 0, Speed 1, Size 1) for every particle.
    Returns dict alive, center (MMD units, emitter space), vel (emitter space), half (half sizes x/y), alpha,
    prm/env colours (0-1), age."""
    n = P['n']; i = np.arange(n, dtype=float)
    r0 = rnd[:, [0, 1, 2, 3]]; r1 = rnd[:, [4, 5, 6, 6]]
    fr = float(frame)
    if P['loop_len'] > 0 and not P['continuous']:
        fr = math.fmod(max(fr, 0.0), P['loop_len'])
    pf = P['per_frame']
    spawn = P['start'] + (np.floor(i / pf) if pf >= 1 else i / max(pf, 1e-4))
    age = fr - spawn
    if P['continuous']:
        period = n / max(pf, 1e-4)
        age = np.where(fr >= spawn, np.fmod(fr - spawn, period), -1.0)
    # KFA1 emitter keys: read at each particle's spawn on the emitter clock (as the shader does)
    t_emit = fr - age
    K = {k: (key_value(P['keys'][k][0], P['keys'][k][1], t_emit) if k in P.get('keys', {}) else P[k])
         for k in ('vsize', 'vsweep', 'vminrad', 'life', 'omni', 'axis', 'vdir', 'spread')}
    life = K['life'] * (1 - P['life_rndm'] * r0[:, 0])
    alive = (age >= 0) & (age < life)
    agec = np.clip(age, 0, None)
    p = agec / np.maximum(life, 1e-6)

    # emitter volume
    odir = _rand_dir(r0[:, 1], r0[:, 2])
    rad = K['vsize'] * (K['vminrad'] + (1 - K['vminrad']) * r0[:, 3])
    ang = ((np.fmod(i, P['divn']) / P['divn']) if P['fixed_interval'] else r0[:, 1]) * 6.2831853 * K['vsweep']
    V = P['volume']; vs = K['vsize'] * np.ones(n); zero = np.zeros(n)
    if V == 0: pos = (r1[:, :3] - 0.5) * vs[:, None]
    elif V == 1: pos = odir * rad[:, None]
    elif V == 2: pos = np.stack([np.sin(ang) * rad, (r1[:, 0] - 0.5) * vs, np.cos(ang) * rad], -1)
    elif V == 3: pos = np.stack([np.sin(ang), zero, np.cos(ang)], -1) * vs[:, None] + odir * (vs * K['vminrad'])[:, None]
    elif V == 5: pos = np.stack([np.sin(ang), zero, np.cos(ang)], -1) * rad[:, None]
    elif V == 6: pos = np.stack([(r1[:, 0] - 0.5) * vs, zero, zero], -1)
    else: pos = np.zeros((n, 3))
    plen = np.linalg.norm(pos, axis=-1)
    omni = np.where(((V == 4) | (plen < 1e-3))[:, None], odir, _norm(pos))
    flat = _norm(np.stack([pos[:, 0], zero, pos[:, 2]], -1) + 1e-5)
    if V in (5, 2):
        omni = flat
    axis_dir = flat

    # initial velocity
    cone = _norm(np.array(P['edir']) + _rand_dir(r1[:, 1], r1[:, 2]) * np.reshape(K['spread'], (-1, 1)))
    kc = lambda x: np.reshape(x, (-1, 1))
    v0 = (kc(K['omni']) * omni + kc(K['axis']) * axis_dir + kc(K['vdir']) * cone + P['vrnd'] * (r1[:, :3] * 2 - 1))
    v0 = v0 * (1 + P['vratio'] * (r0[:, 0] * 2 - 1))[:, None]

    # integrate
    drag = P['drag'] * (1 - P['drag_rndm'] * r0[:, 3])
    drift = P['rdrift'] * (r1[:, [2, 0, 1]] * 2 - 1) * 0.5
    accel = np.array(P['accel']); cvel = np.array(P['cvel'])
    ofs = _integrate(v0, accel, drag, agec) + (cvel + drift) * agec[:, None]
    vel = v0 * np.power(np.maximum(drag, 1e-4), agec)[:, None] + accel * agec[:, None] + cvel
    R = np.array(P['erot'])
    local = ((pos + ofs) * np.array(P['escale'])) @ R.T + np.array(P['etrans'])
    lvel = vel @ R.T
    center = local * np.array([1, 1, -1.0]) * P['units']
    mvel = lvel * np.array([1, 1, -1.0])
    mvel0 = ((v0 + cvel) @ R.T) * np.array([1, 1, -1.0])   # velocity at spawn (the stripe frame's start)

    # size
    sx = sy = np.ones(n)
    if P['s_en']:
        sx = _timing(p, P['s_in_t'], P['s_out_t'], P['s_in'][0], 1.0, P['s_out'][0])
        sy = _timing(p, P['s_in_t'], P['s_out_t'], P['s_in'][1], 1.0, P['s_out'][1])
    half = np.stack([P['base_size'][0] * sx, P['base_size'][1] * sy], -1) * 25.0 * P['units']

    # colour (ramp sampled like the shader's POINT lookup) and alpha
    if P['prm_anim'] is not None or P['env_anim'] is not None:
        k = np.floor(np.minimum(agec, P['ramp_len']) + 0.5).astype(int)   # the shader's POINT texel: u = (age+0.5)/(len+1)
        prm_t = np.array(P['prm_anim'] or [P['prm']] * (P['ramp_len'] + 1), float) / 255.0
        env_t = np.array(P['env_anim'] or [P['env']] * (P['ramp_len'] + 1), float) / 255.0
        prm = prm_t[np.minimum(k, len(prm_t) - 1)]; env = env_t[np.minimum(k, len(env_t) - 1)]
    else:
        prm = np.tile(np.array(P['prm'], float) / 255.0, (n, 1)); env = np.tile(np.array(P['env'], float) / 255.0, (n, 1))
    alpha = prm[:, 3].copy()
    if P['a_en']:
        alpha *= _timing(p, P['a_in_t'], P['a_out_t'], P['a_in'], P['a_base'], P['a_out'])
    return dict(alive=alive, center=center, vel=mvel, vel0=mvel0, half=half, alpha=alpha, prm=prm, env=env, age=age)


def _origin(P):
    """MMD position of the emitter (jpa2pmx placement): bones and the collapsed vertices rest there, the keys are
    relative to it, so rotating the emitter bone turns the effect about its placement"""
    return np.asarray(P.get('origin', np.zeros(3)), float).copy()


def _texmtx(P, uvc):
    """the texture matrix at time 0 (scroll keys add the motion): uv' = T/2 + S (uv - T/2 - static trans)"""
    if not P.get('scroll'):
        return uvc
    T = np.asarray(P.get('mtx_tiling', (1, 1)), float) * 0.5
    return T + np.asarray(P.get('sscale', (1, 1)), float) * (uvc - T - np.asarray(P.get('strans', (0, 0)), float))


def _quat_x_to(d):
    """quaternion (x, y, z, w) turning +X onto unit vector d"""
    x = np.array([1.0, 0, 0]); c = float(np.dot(x, d))
    if c < -0.999999:
        return (0.0, 0.0, 1.0, 0.0)
    ax = np.cross(x, d); w = 1 + c
    q = np.array([ax[0], ax[1], ax[2], w]); q /= np.linalg.norm(q)
    return tuple(q)


def _thin(vals, tol):
    """indices of the keys needed so MMD's linear interpolation reproduces vals (F x k) within tol"""
    F = len(vals)
    if F <= 2:
        return list(range(F))
    keep = [0]; a = 0
    for b in range(2, F):
        t = (np.arange(a + 1, b) - a) / (b - a)
        lerp = vals[a] + (vals[b] - vals[a]) * t[:, None]
        if np.abs(lerp - vals[a + 1:b]).max() > tol:
            keep.append(b - 1); a = b - 1
    keep.append(F - 1)
    return keep


def _thin_wrapped(w, alive):
    """keys for a sawtooth that MMD interpolates linearly: thin each run between wraps/spawns separately"""
    F = len(w); cuts = [0]
    for f in range(1, F):
        if alive[f] != alive[f - 1] or w[f] < w[f - 1] - 1e-9:
            cuts += [f - 1, f]
    cuts.append(F - 1)
    keep = set()
    for a, b in zip(cuts[0::2], cuts[1::2]):
        if b < a:
            continue
        keep |= {a + j for j in _thin(w[a:b + 1, None], 1e-4)}
    return sorted(keep)


def _sjis(s, n):
    b = s.encode('shift_jis', 'replace')[:n]
    return b + b'\0' * (n - len(b))


def _write_vmd(path, model_name, bone_keys, morph_keys):
    with open(path, 'wb') as fp:
        fp.write(_sjis('Vocaloid Motion Data 0002', 30)); fp.write(_sjis(model_name, 20))
        fp.write(struct.pack('<I', len(bone_keys)))
        for name, fr, t, q in bone_keys:
            fp.write(_sjis(name, 15)); fp.write(struct.pack('<I3f4f', fr, *t, *q)); fp.write(LINEAR)
        fp.write(struct.pack('<I', len(morph_keys)))
        for name, fr, w in morph_keys:
            fp.write(_sjis(name, 15)); fp.write(struct.pack('<If', fr, w))
        fp.write(struct.pack('<III', 0, 0, 0))


def _quat_from_matrix(R):
    """quaternion (x, y, z, w) of the rotation matrix R (columns = the local axes in world space)"""
    m = R; t = m[0, 0] + m[1, 1] + m[2, 2]
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]
    q = np.array(q); q /= np.linalg.norm(q)
    return tuple(q if q[3] >= 0 else -q)


def _rotate_between(v, a, b):
    """v turned by the smallest rotation taking unit a to unit b (Rodrigues), row-wise"""
    ax = np.cross(a, b); s = np.linalg.norm(ax, axis=-1); c = np.sum(a * b, axis=-1)
    k = np.where(s[:, None] > 1e-9, ax / np.maximum(s, 1e-30)[:, None], 0.0)
    return (v * c[:, None] + np.cross(k, v) * s[:, None] + k * np.sum(k * v, axis=-1)[:, None] * (1 - c)[:, None])


def stripe_frame(P, rnd, sim):
    """per particle (n x 3 x 3) the JPADrawExecStripe frame in MMD space, columns: ribbon-0 width axis, direction,
    ribbon-1 width axis (the particle's rotation angle already applied), as the .fx builds it"""
    n = P['n']; M = np.array([1, 1, -1.0])
    ye = (np.array(P['erot']) @ np.array([0, 1.0, 0])) * M

    def unit(v):
        l = np.linalg.norm(v, axis=-1)
        return np.where(l[:, None] > 1e-6, v / np.maximum(l, 1e-30)[:, None], [0, 1.0, 0])
    dirm = unit(sim['vel']); dir0 = unit(sim['vel0'])
    # the game seeds the frame with the emitter's Y axis at spawn and carries it along each frame
    # (params->unk0 = dir x side): here the spawn frame turned by the rotation dir0 -> dir (planar paths: exact)
    side0 = -np.cross(ye[None, :], dir0); sl = np.linalg.norm(side0, axis=-1)
    fb = np.array([0, 1.0, 0]) if P['stripe_cross'] else np.array([1.0, 0, 0])
    side0 = np.where(sl[:, None] > 1e-6, side0 / np.maximum(sl, 1e-30)[:, None], fb)
    side = _rotate_between(side0, dir0, dirm)
    up = _norm(np.cross(side, dirm))
    a = np.zeros(n)
    if P['r_en']:
        age = np.clip(sim['age'], 0, None)
        sgn = np.where(rnd[:, 3] < P.get('r_dir', 1.0), 1.0, -1.0)
        a = P['r_angle'] + P['r_angle_rndm'] * (rnd[:, 1] * 2 - 1) + sgn * P['r_speed'] * (1 + P['r_speed_rndm'] * rnd[:, 2]) * age
    ca, sa = np.cos(a)[:, None], np.sin(a)[:, None]
    w0 = ca * side + sa * up; w1 = -sa * side + ca * up
    return np.stack([w0, dirm, w1], -1)


def stripe_ranks(P, sim):
    """rank (0 = newest) of each live particle among the live ones in creation order, and the live count"""
    alive = sim['alive']; age = np.where(alive, sim['age'], np.inf); n = len(age); i = np.arange(n)
    younger = (age[None, :] < age[:, None]) | ((age[None, :] == age[:, None]) & (i[None, :] > i[:, None]))
    rank = np.sum(younger & alive[None, :], axis=1)
    return np.where(alive, rank, 0), int(alive.sum())


def bake_stripe(P, rnd, d, name, frames, tex_rel, write_pmx, notes, segments):
    """Stripe / StripeCross: one bone per particle slot; each ribbon segment between two consecutively created
    slots is its own material (hidden by its s###_hide morph unless both ends live); the width comes from the
    p###_size morphs, the position along the ribbon (texture v) from the p###_v UV morphs."""
    n = P['n']
    sims = [simulate(P, rnd, f) for f in range(frames)]
    alive = np.array([s['alive'] for s in sims])
    half = np.where(alive[..., None], np.abs(np.array([s['half'] for s in sims])), 0.0)
    HX = max(float(half[..., 0].max()), 1e-6); HY = max(float(half[..., 1].max()), 1e-6)
    aniso = bool(P['s_en']) and (abs(P['s_in'][0] - P['s_in'][1]) > 1e-6 or abs(P['s_out'][0] - P['s_out'][1]) > 1e-6)
    ribbons = (0, 1) if P['stripe_cross'] else (0,)
    ranks = [stripe_ranks(P, s) for s in sims]
    vw = np.zeros((frames, n))
    for f, (rk, cnt) in enumerate(ranks):
        vw[f] = np.where(alive[f], rk / max(cnt - 1, 1), 0.0)
    per = (2 if aniso else 1) + 1
    total = n * per + len(segments)
    if total > MMD_MORPH_LIMIT:
        notes.append('baked: %d morphs is more than MikuMikuDance lists (%d); use --max-particles %d or fewer' % (
            total, MMD_MORPH_LIMIT, (MMD_MORPH_LIMIT + 1) // (per + 1)))

    pos, nrm, uv, a1, a2, a3, a4, vb, faces, off = [], [], [], [], [], [], [], [], [], []
    for (sa_, sb_) in segments:
        for rib in ribbons:
            base = len(pos)
            for me, other in ((sa_, sb_), (sb_, sa_)):
                for u in (0, 1):
                    if rib == 0:
                        o = np.array([(-1.0 if u == 0 else 1.0) * HX, 0, 0])
                    else:
                        o = np.array([0, 0, (1.0 if u == 0 else -1.0) * HY])
                    pos.append(_origin(P)); nrm.append(np.array([0, 0, -1.0]) if rib == 0 else np.array([1.0, 0, 0]))
                    uv.append(_texmtx(P, np.array([u, 0.0]))); off.append((rib, o))
                    a1.append([me, rnd[me, 0], rnd[me, 1], rnd[me, 2]]); a2.append([other, rnd[other, 0], u, rib])
                    a3.append([rnd[me, 3], rnd[me, 4], rnd[me, 5], rnd[me, 6]]); a4.append([0, u, 0, 1.0])
                    vb.append(2 + me)
            faces += [base, base + 1, base + 2, base + 1, base + 3, base + 2]
    V = len(pos)
    bones = [dict(name='センター', name_en='center', pos=np.zeros(3), parent=-1),
             dict(name='emitter', name_en='emitter', pos=_origin(P), parent=0, tail=(0, 2, 0))]
    bones += [dict(name='p%03d' % k, name_en='particle %d' % k, pos=_origin(P), parent=1, tail=(0, 0.5, 0)) for k in range(n)]
    prm0 = sims[0]['prm'][0] if n else np.ones(4)
    col = np.clip(prm0[:3] if P['color_in'] != 0 else np.ones(3), 0, 1)
    A0 = max(float(prm0[3]), 1e-6)
    nq = len(ribbons) * 6
    mats = [dict(name='s%03d' % g, name_en='segment %d' % g, diffuse=(0, 0, 0, A0), ambient=tuple(col), flags=0x01,
                 tex=0 if tex_rel else -1, memo='baked JPA ribbon segment p%03d-p%03d (%s_baked.vmd + %s_baked_morph.vmd)' % (
                     a_, b_, name, name), nidx=nq) for g, (a_, b_) in enumerate(segments)]
    vstep = float(P.get('sscale', (1, 1))[1]) if P['scroll'] else 1.0   # v 0..1 through the texture matrix
    morphs = []
    for k in range(n):
        vs_ = [i for i in range(V) if vb[i] == 2 + k]
        if aniso:
            morphs.append(dict(type=1, name='p%03d_sx' % k, name_en='particle %d size x' % k, panel=4,
                               offsets=[(i, off[i][1]) for i in vs_ if off[i][0] == 0]))
            morphs.append(dict(type=1, name='p%03d_sy' % k, name_en='particle %d size y' % k, panel=4,
                               offsets=[(i, off[i][1]) for i in vs_ if off[i][0] == 1]))
        else:
            morphs.append(dict(type=1, name='p%03d_size' % k, name_en='particle %d size' % k, panel=4,
                               offsets=[(i, off[i][1]) for i in vs_]))
        morphs.append(dict(type=3, name='p%03d_v' % k, name_en='particle %d ribbon v' % k, panel=4,
                           offsets=[(i, (0, vstep, 0, 0)) for i in vs_]))
    for g in range(len(segments)):
        morphs.append(dict(type=8, name='s%03d_hide' % g, name_en='segment %d hide' % g, panel=4, materials=[g],
                           diffuse_mul=(1, 1, 1, 0)))
    model = dict(name=name + '_baked',
                 comment='JParticle effect %s baked by jpa2pmx --bake: %s ribbon through %d particles, %d frames. Load '
                         '%s_baked.vmd and %s_baked_morph.vmd. Move the "emitter" bone to place it.' % (
                             P['src'], 'crossed' if P['stripe_cross'] else 'one', n, frames, name, name),
                 verts=dict(pos=np.array(pos), nrm=np.array(nrm), uv=np.array(uv),
                            add=[np.array(a1), np.array(a2), np.array(a3), np.array(a4)], bone=np.array(vb)),
                 n_adduv=4, faces=np.array(faces), materials=mats, bones=bones, morphs=morphs,
                 frames=[('Particles', 'Particles', [1] + list(range(2, 2 + n)))], textures=[tex_rel] if tex_rel else [])
    pmx_path = os.path.join(d, name + '_baked.pmx')
    write_pmx(pmx_path, model)

    frames_R = [stripe_frame(P, rnd, s) for s in sims]
    bone_keys = []
    for k in range(n):
        ch = np.zeros((frames, 7))
        prev = int(np.argmax(alive[:, k])) if alive[:, k].any() else 0
        for f in range(frames):
            if alive[f, k]:
                prev = f
            ch[f] = [*sims[prev]['center'][k], *_quat_from_matrix(frames_R[prev][k])]
        for f in range(1, frames):                      # keep quaternion signs continuous for MMD's slerp
            if np.dot(ch[f, 3:], ch[f - 1, 3:]) < 0:
                ch[f, 3:] *= -1
        for f in _thin(ch, 1e-4):
            bone_keys.append(('p%03d' % k, f, tuple(ch[f, :3]), tuple(ch[f, 3:])))
    morph_keys = []
    for k in range(n):
        series = ([('p%03d_sx' % k, half[:, k, 0] / HX), ('p%03d_sy' % k, half[:, k, 1] / HY)] if aniso
                  else [('p%03d_size' % k, half[:, k, 0] / HX)])
        for nm, w in series:
            w = np.clip(w, 0, 1)
            for f in _thin(w[:, None], 1e-4):
                morph_keys.append((nm, f, float(w[f])))
        w = vw[:, k]                                    # steps at every spawn: a key on both sides of each step
        keep = {0, frames - 1}
        for f in range(1, frames):
            if abs(w[f] - w[f - 1]) > 1e-9:
                keep |= {f - 1, f}
        for f in sorted(keep):
            morph_keys.append(('p%03d_v' % k, f, float(w[f])))
    for g, (a_, b_) in enumerate(segments):
        hid = ~(alive[:, a_] & alive[:, b_]) | np.array([c < 2 for _, c in ranks])
        w = hid.astype(float)
        keep = {0, frames - 1}
        for f in range(1, frames):
            if w[f] != w[f - 1]:
                keep |= {f - 1, f}
        for f in sorted(keep):
            morph_keys.append(('s%03d_hide' % g, f, float(w[f])))
    _write_vmd(os.path.join(d, name + '_baked.vmd'), name + '_baked', bone_keys, [])
    _write_vmd(os.path.join(d, name + '_baked_morph.vmd'), name + '_baked', [], morph_keys)
    return dict(pmx=pmx_path, particles=n, frames=frames, morphs=len(morphs), bone_keys=len(bone_keys), scroll_pp=False,
                morph_keys=len(morph_keys), quads=len(ribbons), HX=HX, HY=HY, A0=A0, fades=False, aniso=aniso, scroll=[],
                sims=sims, alive=alive, segments=segments, vw=vw, frames_R=frames_R, stripe=True)


def bake(P, rnd, d, name, frames, tex_rel, write_pmx, notes, segments=None):
    """P: numeric emitter parameters (jpa2pmx), rnd: per-particle randoms (n x 8) shared with the .fx.
    Writes <name>_baked.pmx / _baked.vmd / _baked_morph.vmd into d. Returns a summary dict."""
    if P.get('stripe'):
        if P['scroll']:
            notes.append('baked: no texture scroll on the ribbon (plain MMD; the .fx scrolls it)')
        return bake_stripe(P, rnd, d, name, frames, tex_rel, write_pmx, notes, segments)
    n = P['n']
    sims = [simulate(P, rnd, f) for f in range(frames)]
    alive = np.array([s['alive'] for s in sims])                       # F x n
    half = np.array([s['half'] for s in sims])                          # F x n x 2
    half = np.where(alive[..., None], np.abs(half), 0.0)
    HX = max(float(half[..., 0].max()), 1e-6); HY = max(float(half[..., 1].max()), 1e-6)
    aniso = bool(P['s_en']) and (abs(P['s_in'][0] - P['s_in'][1]) > 1e-6 or abs(P['s_out'][0] - P['s_out'][1]) > 1e-6)
    alpha = np.array([s['alpha'] for s in sims])
    A0 = max(float(alpha[alive].max()) if alive.any() else 1.0, 1e-6)
    fades = bool(alive.any()) and float(np.abs(alpha[alive] - A0).max()) > 1e-3
    axial = bool(P['axial'])
    yonly = bool(P['yonly'])
    scroll = [k for k in (0, 1) if P['scroll'] and abs(P['inc'][k]) > 1e-9]

    # ---- morph budget (MMD's facial frame tops out at 255)
    # texture scroll: per particle by its age (as the game and the .fx), else one texture-wide pair by timeline frame
    scroll_pp = bool(scroll)
    per = (2 if aniso else 1) + (1 if fades else 0) + (len(scroll) if scroll_pp else 0)
    total = n * per + (0 if scroll_pp else len(scroll))
    if total > MMD_MORPH_LIMIT and scroll_pp:
        notes.append('baked: per-particle scroll morphs would exceed %d morphs; the whole texture scrolls by timeline frame '
                     'instead (uv_scroll_u/_v)' % MMD_MORPH_LIMIT)
        scroll_pp = False; per -= len(scroll); total = n * per + len(scroll)
    if total > MMD_MORPH_LIMIT and fades:
        notes.append('baked: %d particles x %d morphs > %d; the fade morphs are left out (fade only in the .fx)' % (
            n, per, MMD_MORPH_LIMIT))
        fades = False; per -= 1; total = n * per + len(scroll)
    if total > MMD_MORPH_LIMIT:
        notes.append('baked: %d morphs is more than MikuMikuDance lists (%d); use --max-particles %d or fewer' % (
            total, MMD_MORPH_LIMIT, (MMD_MORPH_LIMIT - len(scroll)) // per))

    # ---- geometry: crossed quads per particle, collapsed at the particle bone; sizes come from the morphs
    X, Y, Z = np.eye(3)
    if axial:
        planes = [(X, Y), (X, Z)]                    # stretched along +X (turned onto the velocity by the bone)
    elif yonly:
        planes = [(X, Y), (Z, Y)]                    # upright quads
    else:
        planes = [(X, Y), (Z, Y), (X, Z)]
    corners = [(0, 0), (1, 0), (0, 1), (1, 1)]
    tiling = np.array(P['tiling'])
    pos, nrm, uv, a1, a2, a3, a4, vb, faces = [], [], [], [], [], [], [], [], []
    size_off = {}                                    # vertex -> (x part, y part)
    for k in range(n):
        for qi, (ex, ey) in enumerate(planes):
            base = len(pos)
            for (u, v) in corners:
                cx = u * 2.0 if axial else u * 2.0 - 1.0
                cy = v * 2.0 - 1.0
                pos.append(_origin(P)); nrm.append(np.cross(ex, ey)); uv.append(_texmtx(P, np.array([u, v]) * tiling))
                a1.append([k, rnd[k, 0], rnd[k, 1], rnd[k, 2]]); a2.append([1, 1, 1, 1])
                a3.append([rnd[k, 3], rnd[k, 4], rnd[k, 5], rnd[k, 6]]); a4.append([qi, u, v, 1.0])
                vb.append(2 + k)
                size_off[len(pos) - 1] = (cx * HX * ex, cy * HY * ey)
            faces += [base, base + 1, base + 2, base + 1, base + 3, base + 2]
    V = len(pos)
    bones = [dict(name='センター', name_en='center', pos=np.zeros(3), parent=-1),
             dict(name='emitter', name_en='emitter', pos=_origin(P), parent=0, tail=(0, 2, 0))]
    bones += [dict(name='p%03d' % k, name_en='particle %d' % k, pos=_origin(P), parent=1, tail=(0, 0.5, 0)) for k in range(n)]
    prm0 = sims[0]['prm'][0] if n else np.ones(4)
    col = np.clip(prm0[:3] if P['color_in'] != 0 else np.ones(3), 0, 1)
    nq = len(planes) * 6
    mats = [dict(name='p%03d' % k, name_en='particle %d' % k, diffuse=(0, 0, 0, A0), ambient=tuple(col), flags=0x01,
                 tex=0 if tex_rel else -1, memo='baked JPA particle %d (%s_baked.vmd + %s_baked_morph.vmd)' % (k, name, name),
                 nidx=nq) for k in range(n)]
    morphs = []
    for k in range(n):
        vs_ = [i for i in range(V) if vb[i] == 2 + k]
        if aniso:
            morphs.append(dict(type=1, name='p%03d_sx' % k, name_en='particle %d size x' % k, panel=4,
                               offsets=[(i, size_off[i][0]) for i in vs_]))
            morphs.append(dict(type=1, name='p%03d_sy' % k, name_en='particle %d size y' % k, panel=4,
                               offsets=[(i, size_off[i][1]) for i in vs_]))
        else:
            morphs.append(dict(type=1, name='p%03d_size' % k, name_en='particle %d size' % k, panel=4,
                               offsets=[(i, size_off[i][0] + size_off[i][1]) for i in vs_]))
        if fades:
            morphs.append(dict(type=8, name='p%03d_fade' % k, name_en='particle %d fade' % k, panel=4, materials=[k],
                               diffuse_mul=(1, 1, 1, 0)))
    if scroll_pp:            # per particle: offset one full tile at weight 1 (the sampler wraps)
        for k in range(n):
            vs_ = [i for i in range(V) if vb[i] == 2 + k]
            for ax in scroll:
                morphs.append(dict(type=3, name='p%03d_s%s' % (k, 'uv'[ax]), name_en='particle %d scroll %s' % (k, 'uv'[ax]),
                                   panel=4, offsets=[(i, (-1.0, 0, 0, 0) if ax == 0 else (0, -1.0, 0, 0)) for i in vs_]))
    for ax in ([] if scroll_pp else scroll):
        morphs.append(dict(type=3, name='uv_scroll_' + 'uv'[ax], name_en='uv scroll ' + 'uv'[ax], panel=4,
                           offsets=[(i, (-1.0, 0, 0, 0) if ax == 0 else (0, -1.0, 0, 0)) for i in range(V)]))
    frames_disp = [('Particles', 'Particles', [1] + list(range(2, 2 + n)))]
    model = dict(name=name + '_baked',
                 comment='JParticle effect %s baked by jpa2pmx --bake: %d particles, %d frames. Load %s_baked.vmd and '
                         '%s_baked_morph.vmd. Move the "emitter" bone to place it.' % (P['src'], n, frames, name, name),
                 verts=dict(pos=np.array(pos), nrm=np.array(nrm), uv=np.array(uv),
                            add=[np.array(a1), np.array(a2), np.array(a3), np.array(a4)], bone=np.array(vb)),
                 n_adduv=4, faces=np.array(faces), materials=mats, bones=bones, morphs=morphs, frames=frames_disp,
                 textures=[tex_rel] if tex_rel else [])
    pmx_path = os.path.join(d, name + '_baked.pmx')
    write_pmx(pmx_path, model)

    # ---- bone keys: position (+ direction for stretched shapes); dead particles hold still at size 0
    bone_keys = []
    tol = 1e-4
    for k in range(n):
        ch = np.zeros((frames, 7)); lastq = (0.0, 0.0, 0.0, 1.0)
        prev = int(np.argmax(alive[:, k])) if alive[:, k].any() else 0   # before its first spawn: wait there
        for f in range(frames):
            if alive[f, k]:
                prev = f
            src = prev                                  # dead: hold the last live position (size is 0 anyway)
            c = sims[src]['center'][k]
            if axial:
                v = sims[src]['vel'][k]
                if np.linalg.norm(v) > 1e-5:
                    lastq = _quat_x_to(v / np.linalg.norm(v))
            ch[f] = [*c, *lastq]
        for f in _thin(ch, tol):
            bone_keys.append(('p%03d' % k, f, tuple(ch[f, :3]), tuple(ch[f, 3:])))

    # ---- morph keys: size, fade, scroll
    morph_keys = []
    for k in range(n):
        wx = half[:, k, 0] / HX; wy = half[:, k, 1] / HY
        series = [('p%03d_sx' % k, wx), ('p%03d_sy' % k, wy)] if aniso else [('p%03d_size' % k, wx)]
        if fades:
            series.append(('p%03d_fade' % k, np.where(alive[:, k], 1 - alpha[:, k] / A0, 0.0)))
        for nm, w in series:
            w = np.clip(w, 0, 1)
            for f in _thin(w[:, None], 1e-4):
                morph_keys.append((nm, f, float(w[f])))
    if scroll_pp:              # each particle's texture scrolls by its own age, wrapped to one tile (sawtooth keys)
        ages = np.array([s['age'] for s in sims])                        # F x n
        for k in range(n):
            for ax in scroll:
                w = np.where(alive[:, k], np.mod(np.clip(ages[:, k], 0, None) * P['inc'][ax] * P.get('sscale', (1, 1))[ax], 1.0), 0.0)
                nm = 'p%03d_s%s' % (k, 'uv'[ax])
                # a key every frame where the value wraps or the particle (re)spawns; linear runs are thinned
                for f in _thin_wrapped(w, alive[:, k]):
                    morph_keys.append((nm, f, float(w[f])))
    for ax in ([] if scroll_pp else scroll):   # whole-texture scroll by timeline frame
        w = np.mod(np.arange(frames) * P['inc'][ax] * P.get('sscale', (1, 1))[ax], 1.0)
        for f in range(frames):
            morph_keys.append(('uv_scroll_' + 'uv'[ax], f, float(w[f])))
    _write_vmd(os.path.join(d, name + '_baked.vmd'), name + '_baked', bone_keys, [])
    _write_vmd(os.path.join(d, name + '_baked_morph.vmd'), name + '_baked', [], morph_keys)
    return dict(pmx=pmx_path, particles=n, frames=frames, morphs=len(morphs), bone_keys=len(bone_keys), scroll_pp=scroll_pp,
                morph_keys=len(morph_keys), quads=len(planes), HX=HX, HY=HY, A0=A0, fades=fades, aniso=aniso,
                scroll=scroll, sims=sims, alive=alive)
