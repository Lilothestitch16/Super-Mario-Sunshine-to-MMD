"""jpa2pmx: Super Mario Sunshine JParticle effect (.jpa, JEFFjpa1) -> PMX particle carrier + MME .fx

The PMX holds N camera-facing quads (N = the most particles the emitter can have alive),
all weighted to an "emitter" bone.  Each quad's AddUV1/AddUV3 carry its particle index and
random seeds; the generated .fx runs the JPA emitter on the GPU from the decoded parameters:
spawn timing, emitter volume, initial velocity, drag, fields, alpha/scale timing, colour
tables, the JPA TEV colour combine, blending and alpha test.  Move/rotate the emitter bone
(or give it an outside parent) to place the effect.

With --bake it also writes <name>_baked.pmx + <name>_baked.vmd (bone keys) + <name>_baked_morph.vmd (size,
fade and UV-scroll morph keys): the same particles simulated ahead of time, as crossed quads that play in plain
MikuMikuDance without MME (see jpa_bake.py).  The .fx still works on the baked PMX.

usage: jpa2pmx.py effect.jpa [...] -o outdir [--scale 0.125] [--max-particles 1024] [--bake [--bake-frames N]]
"""
import os, math, struct, argparse, zlib
import numpy as np
import jpa, gxtex, dds, jpa_bake
from bmd2mmd import write_pmx, write_emd, safe_ident

ST_BF = ['ZERO', 'ONE', 'SRCCOLOR', 'INVSRCCOLOR', 'SRCCOLOR', 'INVSRCCOLOR', 'SRCALPHA', 'INVSRCALPHA', 'DESTALPHA', 'INVDESTALPHA']
ST_C = ['false', '<', '<=', '==', '!=', '>=', '>', 'true']      # JPA compare order
ST_Z = ['NEVER', 'LESS', 'LESSEQUAL', 'EQUAL', 'NOTEQUAL', 'GREATEREQUAL', 'GREATER', 'ALWAYS']
# colorInSelect -> TEV d + lerp(a, b, c) with C0 = prm colour, C1 = env colour
COLOR_IN = {0: 'tex.rgb', 1: 'prm.rgb * tex.rgb', 2: 'lerp(prm.rgb, 1.0, tex.rgb)', 3: 'lerp(env.rgb, prm.rgb, tex.rgb)',
            4: 'tex.rgb * prm.rgb + env.rgb', 5: 'prm.rgb'}
AXIAL_SHAPES = {1, 3, 4}              # Line, Direction(Cross): quads stretched along the velocity
STRIPE_SHAPES = {5, 6}                # Stripe(Cross): one ribbon (two crossed) through all live particles


def f(v): return ('%.6g' % v)


def acmp_expr(cmp, ref):
    op = ST_C[cmp]
    return op if op in ('true', 'false') else '(A %s %d.0)' % (op, ref)
def fv(vals): return 'float%d(%s)' % (len(vals), ', '.join(f(x) for x in vals))


def bti_from_bytes(data, off):
    b = struct.unpack_from('>BBHHBBBBHI', data, off)
    mipcnt = data[off + 0x18]
    data_off, = struct.unpack_from('>I', data, off + 0x1C)
    return dict(fmt=b[0], w=b[2], h=b[3], wrap_s=b[4], wrap_t=b[5], pal_fmt=b[7], pal_cnt=b[8],
                pal_off=off + b[9], data_off=off + data_off, mips=mipcnt)


def write_ramp_dds(path, rows):
    """rows: list of colour lists (RGBA 0-255) -> single-mip A8R8G8B8 DDS, one row each."""
    w = max(len(r) for r in rows); h = len(rows)
    img = np.zeros((h, w, 4), np.uint8)
    for y, r in enumerate(rows):
        a = np.array(r, np.uint8); img[y, :len(a)] = a; img[y, len(a):] = a[-1]
    with open(path, 'wb') as fp:
        fp.write(dds._header(w, h, 1, w * 4, dds.PF_ARGB)); fp.write(img[..., [2, 1, 0, 3]].tobytes())
    return w


def particle_budget(b):
    life_max = b['life_time']
    per_frame = b['div_number'] if (b['flags'] & 2 and b['div_number']) else b['rate']
    if b['max_frame'] > 0:
        n = per_frame * b['max_frame']
    else:
        n = per_frame * life_max + 1
    return max(1, int(math.ceil(n))), per_frame


def _decode_bti(data, bt):
    pal = gxtex.read_palette(data, bt['pal_off'], bt['pal_fmt'], bt['pal_cnt']) if bt['fmt'] in (8, 9, 10) else None
    return gxtex.decode(data, bt['data_off'], bt['fmt'], bt['w'], bt['h'], pal).astype(np.float32)


def stripe_segments(n, continuous):
    """ribbon segments between consecutively created particle slots (a continuous emitter reuses slot 0 after n-1)"""
    return [(k, (k + 1) % n) for k in range(n if continuous and n > 2 else n - 1)]


def tex_mtx(uvc, tiling, sscale, strans, shift=(0.0, 0.0)):
    """JPADrawExecSetTexMtx without rotation: uv' = T/2 + S (uv - T/2 - (static trans + scroll))"""
    T = np.asarray(tiling, float) * 0.5
    return T + np.asarray(sscale, float) * (np.asarray(uvc, float) - T - np.asarray(strans, float) - np.asarray(shift, float))


def composite_mask(data, main_bt, mask_bt, mainuv, path):
    """main texture (wrapped, at mainuv(mask uv), as the .fx at time 0) x mask texture (clamped, at the mask uv)."""
    main, mask = _decode_bti(data, main_bt), _decode_bti(data, mask_bt)
    w = max(main.shape[1], mask.shape[1]); h = max(main.shape[0], mask.shape[0])
    u = (np.arange(w) + 0.5) / w; v = (np.arange(h) + 0.5) / h

    def sample(img, uu, vv, wrap):
        ih, iw = img.shape[:2]
        x = uu * iw - 0.5; y = vv * ih - 0.5
        x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int); fx = (x - x0)[None, :, None]; fy = (y - y0)[:, None, None]
        def ix(a, n): return np.mod(a, n) if wrap else np.clip(a, 0, n - 1)
        xa, xb, ya, yb = ix(x0, iw), ix(x0 + 1, iw), ix(y0, ih), ix(y0 + 1, ih)
        top = img[ya][:, xa] * (1 - fx) + img[ya][:, xb] * fx
        bot = img[yb][:, xa] * (1 - fx) + img[yb][:, xb] * fx
        return top * (1 - fy) + bot * fy
    mu = mainuv(np.stack([u, np.full_like(u, 0.5)], -1))[:, 0]; mv = mainuv(np.stack([np.full_like(v, 0.5), v], -1))[:, 1]
    out = sample(main, mu, mv, True) * sample(mask, u, v, False) / 255.0
    dds.rgba_to_dds(path, np.clip(out + 0.5, 0, 255).astype(np.uint8))
    return os.path.basename(path)


def place_matrix(place):
    """scene.bin placement -> (A, origin): A = R x diag(scale) in game axes (MsMtxSetXYZRPH: Rz Ry Rx, degrees);
    the game's TEffectPinnaFunsui/TEffectBiancoFunsui build their matrix from position and rotation only, so the scale
    is applied here on request (it is (1, 1, 1) in the stock scene.bin)"""
    rx, ry, rz = [math.radians(a) for a in place['rot']]
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    R = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ \
        np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    sc = np.asarray(place.get('scale', (1, 1, 1)), float) if place.get('apply_scale', True) else np.ones(3)
    return R @ np.diag(sc), sc


def convert(path, outdir, scale=0.125, max_particles=1024, bake=False, bake_frames=None, place=None, stem=None):
    """place: dict(pos, rot (degrees), scale) of a scene.bin placement, built into the files (emitter bone at the
    position, the rotation and scale inside the emitter); stem: output file name (default: the effect name)"""
    r = jpa.parse(path)
    import re
    name = safe_ident(re.sub(r'^[0-9a-f]{8}-', '', os.path.splitext(os.path.basename(path))[0]))
    base_name, name = name, (stem or name)          # folder, textures and colour ramp keep the effect name
    d = os.path.join(outdir, base_name); os.makedirs(os.path.join(d, 'tex'), exist_ok=True)
    b, s, e = r['bem'], r['bsp'], r['esp']
    notes = []
    A = np.eye(3); origin = np.zeros(3); size_mul = 1.0
    if place:
        A, sc = place_matrix(place)
        origin = np.array([place['pos'][0], place['pos'][1], -place['pos'][2]]) * scale
        size_mul = float(abs(np.prod(sc))) ** (1 / 3.0)
        # emitter overrides an object sets after emitting (TMapObjWaterSpray::initMapObj: setRate,
        # setGlobalParticleScale, setGlobalPrmColor / setGlobalAlpha)
        if place.get('particle_scale') is not None:
            size_mul = float(place['particle_scale'])
        if place.get('rate') is not None:
            b = r['bem'] = dict(b, rate=float(place['rate']))
            notes.append('placement: emit rate %g per frame (set by the object)' % b['rate'])
        if place.get('prm_color') is not None:
            m = [c / 255.0 for c in place['prm_color']]
            mul = lambda c: [min(255, round(c[i] * m[i])) for i in range(4)]
            s = r['bsp'] = dict(s, color_prm=mul(s['color_prm']),
                                prm_anim=[mul(c) for c in s['prm_anim']] if s['prm_anim'] else s['prm_anim'])
            notes.append('placement: global PRM colour x (%s)' % ', '.join('%d' % c for c in place['prm_color']))
        notes.append('placement: game position (%s), rotation (%s) deg, scale (%s) -> emitter bone at MMD (%s)%s' % (
            ', '.join('%g' % v for v in place['pos']), ', '.join('%g' % v for v in place['rot']),
            ', '.join('%g' % v for v in sc), ', '.join('%.3f' % v for v in origin),
            '; particle size x %.3g' % size_mul if abs(size_mul - 1) > 1e-6 else ''))

    # ---- textures
    tex_files = []
    for t in r['textures']:
        bt = bti_from_bytes(r['data'], t['offset'])
        pal = gxtex.read_palette(r['data'], bt['pal_off'], bt['pal_fmt'], bt['pal_cnt']) if bt['fmt'] in (8, 9, 10) else None
        fn = safe_ident(t['name']) + '.dds'
        # exactly the levels the game has: GX never samples below the texture's last stored level, so a chain
        # generated down to 1x1 would wash the particle textures (noise, masks) out to grey at a distance
        dds.gx_to_dds(os.path.join(d, 'tex', fn), r['data'], bt, pal, game_mips_only=True)
        tex_files.append((fn, bt))
    main_tex = tex_files[min(s['tex_idx'], len(tex_files) - 1)] if tex_files else None
    second = None
    if r['etx'] and r['etx']['second_tex'] >= 0 and r['etx']['second_tex'] < len(tex_files):
        second = tex_files[r['etx']['second_tex']]
    # Plain MMD materials hold one texture. The game multiplies the main texture by the ETX1 second texture
    # (a mask: TEV stage 1, colour x TEXC, alpha x TEXA), so the PMX materials get the product of the two; the
    # .fx still samples both separately (the mask stays put while the main texture scrolls).
    stripe = s['shape'] in STRIPE_SHAPES
    tiling = s['tiling'] if all(s['tiling']) else (1.0, 1.0)
    sscale, strans = (s['tex_static_scale'], s['tex_static_trans']) if s['tex_scroll'] else ((1.0, 1.0), (0.0, 0.0))
    if s['tex_scroll'] and abs(s['tex_scroll_rot']) > 1e-9:
        notes.append('texture scroll rotation not emulated')
    uv_tiling = (1.0, 1.0) if stripe else tiling          # stripes draw u 0..1 across, v 0..1 along (no tiling)

    def mainuv(c):                                         # mask uv (= vertex uv) -> main texture uv at time 0
        uvc = np.asarray(c, float) * np.asarray(uv_tiling)
        return tex_mtx(uvc, tiling, sscale, strans) if s['tex_scroll'] else uvc
    pmx_tex = main_tex
    if main_tex and second:
        pmx_tex = (composite_mask(r['data'], main_tex[1], second[1], mainuv, os.path.join(d, 'tex', base_name + '_masked.dds')), None)
        notes.append('PMX material texture %s = %s x mask %s (MMD draws one texture; the .fx samples both)' % (
            pmx_tex[0], main_tex[0], second[0]))
    if r['etx'] and r['etx']['ind_mode']:
        notes.append('ETX1 indirect distortion not emulated')
    if s['tex_idx_anim']:
        notes.append('texture index animation uses frame 0 only')

    # ---- colour tables
    has_ramp = bool(s['prm_anim'] or s['env_anim'])
    ramp_len = 1
    if has_ramp:
        prm_rows = s['prm_anim'] or [s['color_prm']]
        env_rows = s['env_anim'] or [s['color_env']]
        ramp_len = write_ramp_dds(os.path.join(d, 'tex', base_name + '_colorramp.dds'), [prm_rows, env_rows])

    # ---- particle budget & per-particle randoms
    n, per_frame = particle_budget(b)
    if n > max_particles:
        notes.append('particle budget %d clamped to %d' % (n, max_particles)); n = max_particles
    rng = np.random.default_rng(zlib.crc32(name.encode()))   # fixed per effect: the .fx and a baked VMD agree
    rnd = rng.random((n, 8))

    if stripe:
        # ---- geometry: per ribbon segment (slot s -> the next-created slot), 2 ribbons x 2 ends x 2 sides
        segs = stripe_segments(n, b['max_frame'] <= 0)
        sv = []
        for sg, (a_, b_) in enumerate(segs):
            for rib in (0, 1):
                for end, (me, other) in enumerate(((a_, b_), (b_, a_))):
                    for u in (0, 1):
                        sv.append((me, other, u, rib))
        sv = np.array(sv, float); V = len(sv); idx = sv[:, 0].astype(int); oth = sv[:, 1].astype(int)
        pos = np.zeros((V, 3)); nrm = np.tile([0, 0, -1.0], (V, 1))
        uv = np.column_stack([sv[:, 2], np.zeros(V)])
        add1 = np.column_stack([idx, rnd[idx, 0], rnd[idx, 1], rnd[idx, 2]])
        add2 = np.column_stack([oth, rnd[oth, 0], sv[:, 2], sv[:, 3]])     # (other end slot, its life random, u, ribbon)
        add3 = np.column_stack([rnd[idx, 3], rnd[idx, 4], rnd[idx, 5], rnd[idx, 6]])
        faces = []
        for a in range(0, V, 4):
            faces += [a, a + 1, a + 2, a + 1, a + 3, a + 2]
    else:
        # ---- geometry: 4 verts per particle, all at the emitter origin
        corners = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], float)
        V = n * 4
        pos = np.zeros((V, 3)); nrm = np.tile([0, 0, -1.0], (V, 1))
        uv = np.tile(corners, (n, 1))
        idx = np.repeat(np.arange(n), 4)
        add1 = np.column_stack([idx, rnd[idx, 0], rnd[idx, 1], rnd[idx, 2]])
        add2 = np.ones((V, 4))
        add3 = np.column_stack([rnd[idx, 3], rnd[idx, 4], rnd[idx, 5], rnd[idx, 6]])
        faces = []
        for p in range(n):
            a = p * 4; faces += [a, a + 1, a + 2, a + 1, a + 3, a + 2]
    bones = [dict(name='センター', name_en='center', pos=np.zeros(3), parent=-1),
             dict(name='emitter', name_en='emitter', pos=origin.copy(), parent=0, tail=(0, 2, 0))]
    mat = dict(name=name, name_en=name, diffuse=(1, 1, 1, 1), ambient=(0, 0, 0), flags=0x01, tex=0 if pmx_tex else -1,
               memo='JPA particle carrier: %d particles; requires %s.fx (MME)' % (n, name), nidx=len(faces))
    model = dict(name=name, comment='JParticle effect %s converted by jpa2pmx (%d particles). Move the "emitter" bone to place it.' % (
                 os.path.basename(path), n), verts=dict(pos=pos, nrm=nrm, uv=uv, add=[add1, add2, add3, np.zeros((V, 4))], bone=np.ones(V, int)),
                 n_adduv=4, faces=np.array(faces), materials=[mat], bones=bones,
                 textures=['tex\\' + pmx_tex[0]] if pmx_tex else [])
    write_pmx(os.path.join(d, name + '.pmx'), model)

    # ---- fields -> constant acceleration / constant velocity / random drift
    accel = np.zeros(3); const_vel = np.zeros(3); rand_drift = 0.0
    for fl in r['fields']:
        vec = np.array(fl['dir'], float) * fl['mag']
        if fl['type'] in (0, 1):      # Gravity, Air
            if fl['vel_type'] == 2: const_vel += vec
            else: accel += vec
        elif fl['type'] == 5:         # Random
            rand_drift += fl['mag']
        elif fl['type'] == 6:         # Drag handled by air resistance approximation
            notes.append('Drag field folded into air resistance')
        else:
            notes.append('%s field not emulated' % jpa.FIELD_NAMES[fl['type']])
    vel_dir = b['vel_dir']
    keyed = {}                       # template name -> (KFA1 keys, loop)
    for k in r['keys']:
        kn = jpa.KEY_NAMES[k['type']] if k['type'] < len(jpa.KEY_NAMES) else 'type %d' % k['type']
        if kn in KEYABLE:
            keyed[KEYABLE[kn][1]] = ([tuple(map(float, v)) for v in k['keys']], k['loop'])
            notes.append('KFA1 %s: %d Hermite keys %s, read at each particle\'s spawn on the emitter clock%s' % (
                kn, len(k['keys']), ' -> '.join('%g@%g' % (v[1], v[0]) for v in k['keys']), ', looped' if k['loop'] else ''))
        else:
            notes.append('KFA1 %s keyframes not emulated' % kn)

    life = b['life_time']; drag = b['air_resist'] if b['air_resist'] > 0 else 1.0
    loop_len = (b['start_frame'] + (b['max_frame'] if b['max_frame'] > 0 else 0) + life + 30)
    em_rot = b['rot']
    # emitter local frame: Rz*Ry*Rx like J3D
    cx, sx, cy, sy, cz, sz = math.cos(em_rot[0]), math.sin(em_rot[0]), math.cos(em_rot[1]), math.sin(em_rot[1]), math.cos(em_rot[2]), math.sin(em_rot[2])
    Rm = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    # fields act in the emitter's global frame (JPAGravityField::set: dir x info->unk6C = mGlobalRotation, the bind /
    # placement rotation), not turned by the emitter's own BEM1 rotation: undo that rotation in emitter space
    accel = Rm.T @ accel; const_vel = Rm.T @ const_vel
    Rm = A @ Rm                                       # placement rotation/scale outside the emitter's own
    etrans_p = A @ np.asarray(b['trans'], float)
    shape_axial = s['shape'] in AXIAL_SHAPES
    if stripe:
        notes.append('%s: ribbon through the live particles in creation order (v 0 = newest .. 1 = oldest), texture '
                     'scroll on the emitter clock' % jpa.SHAPE_NAMES[s['shape']])
        if s['dir_type'] != 0:
            notes.append('stripe direction type %d drawn along the velocity' % s['dir_type'])
        if b['life_time_rndm'] > 0:
            notes.append('stripe with random life: a particle that dies before an older one leaves a gap in the ribbon')
    blend_mode, bsrc, bdst = s['blend']
    acmp0, aref0, aop, acmp1, aref1 = s['alpha_cmp']
    ztest, zcmp, zwrite = s['z']

    esp = e or dict(alpha_enable=False, scale_enable=False, rot_enable=False, alpha_in_timing=0, alpha_out_timing=1,
                    alpha_in=1, alpha_base=1, alpha_out=1, scale_in_timing=0, scale_out_timing=1, scale_in=(1, 1),
                    scale_out=(1, 1), rot_angle=0, rot_speed=0, rot_angle_rndm=0, rot_speed_rndm=0, scale_out_rndm=0)
    S = {}
    S['P'] = dict(
        name=name, ramp=base_name, src=os.path.basename(path), n=n, per_frame=f(per_frame), rate=f(b['rate']),
        continuous=1 if b['max_frame'] <= 0 else 0, max_frame=b['max_frame'], start=b['start_frame'], life=life,
        life_rndm=f(b['life_time_rndm']), volume=b['volume_type'], vsize=f(b['volume_size']), vsweep=f(b['volume_sweep'] or 1.0),
        vminrad=f(b['volume_min_rad']), fixed_interval=1 if (b['flags'] & 2) else 0, divn=max(1, b['div_number']),
        omni=f(b['vel_omni']), axis=f(b['vel_axis']), vrnd=f(b['vel_rndm']), vdir=f(vel_dir), spread=f(b['spread']),
        vratio=f(b['init_vel_ratio']), edir=fv(b['dir']), etrans=fv(etrans_p), escale=fv(b['scale']),
        erot0=fv(Rm[0]), erot1=fv(Rm[1]), erot2=fv(Rm[2]),
        drag=f(drag), drag_rndm=f(b['air_resist_rndm']), accel=fv(accel), cvel=fv(const_vel), rdrift=f(rand_drift),
        base_size=fv(np.asarray(s['base_size']) * size_mul), axial=1 if shape_axial else 0, yonly=1 if s['shape'] == 10 else 0,
        prm=fv([c / 255 for c in s['color_prm']]), env=fv([c / 255 for c in s['color_env']]),
        has_ramp=1 if has_ramp else 0, ramp_len=f(max(1, (s['color_anim_max'] or 1))),
        color_in=COLOR_IN.get(s['color_in_select'], 'tex.rgb * prm.rgb'),
        a_en=1 if esp['alpha_enable'] else 0, a_in_t=f(esp['alpha_in_timing']), a_out_t=f(esp['alpha_out_timing']),
        a_in=f(esp['alpha_in']), a_base=f(esp['alpha_base']), a_out=f(esp['alpha_out']),
        s_en=1 if esp['scale_enable'] else 0, s_in_t=f(esp['scale_in_timing']), s_out_t=f(esp['scale_out_timing']),
        s_in=fv(esp['scale_in']), s_out=fv(esp['scale_out']),
        r_en=1 if esp['rot_enable'] else 0, r_angle=f(esp['rot_angle']), r_speed=f(esp['rot_speed']),
        r_angle_rndm=f(esp['rot_angle_rndm']), r_speed_rndm=f(esp['rot_speed_rndm']), r_dir=f(esp.get('rot_direction', 1.0)),
        units=f(scale), loop_len=loop_len,
        tex=main_tex[0] if main_tex else '', wrap='WRAP' if (main_tex and main_tex[1]['wrap_s']) else 'CLAMP',
        has_tex=1 if main_tex else 0, second=second[0] if second else '', has_second=1 if second else 0,
        tiling=fv(tiling), tex_mtx=1 if s['tex_scroll'] else 0, tscale=fv(sscale), strans=fv(strans),
        scroll=fv(s['tex_inc_trans']) if s['tex_scroll'] else 'float2(0, 0)',
        stripe=1 if stripe else 0, stripe_cross=1 if s['shape'] == 6 else 0, dir_vel=1 if s['dir_type'] == 0 else 0,
        life_at=('Key_LIFE(t)' if 'LIFE' in keyed else 'LIFE'),
        keyfuncs='\n'.join(key_hlsl('Key_' + t, *keyed[t]) for t in sorted(keyed)),
        keyblock='\n'.join('    float K_%s = %s;' % (t, ('Key_%s(tEmit)' % t) if t in keyed else t)
                            for t in ('VSIZE', 'VSWEEP', 'VMINRAD', 'LIFE', 'OMNI', 'AXIS', 'VDIR', 'SPREAD')),
        acond='%s %s %s' % (acmp_expr(acmp0, aref0), ['&&', '||', '!=', '=='][aop], acmp_expr(acmp1, aref1)),
        aref0=aref0, aref1=aref1,
        states=('AlphaBlendEnable = %s; SrcBlend = %s; DestBlend = %s; ZEnable = %s; ZFunc = %s; ZWriteEnable = %s; CullMode = NONE;' % (
            'TRUE' if blend_mode == 1 else 'FALSE', ST_BF[bsrc], ST_BF[bdst], 'TRUE' if ztest else 'FALSE', ST_Z[zcmp], 'TRUE' if zwrite else 'FALSE')),
        notes='\n'.join('//   NOTE: ' + x for x in notes) or '//   (no approximations)',
        summary='//   emitter %s size %d, %s, rate %.3g/frame, life %d, max %d, start %d; shape %s %s; blend %s/%s' % (
            jpa.VOLUME_NAMES[b['volume_type']], b['volume_size'], 'continuous' if b['max_frame'] <= 0 else 'burst',
            b['rate'], life, b['max_frame'], b['start_frame'], jpa.SHAPE_NAMES[s['shape']], tuple(round(x, 2) for x in s['base_size']),
            ST_BF[bsrc], ST_BF[bdst]))
    fx = FX_TEMPLATE % S['P']
    fx = fx.replace('ACOND', S['P']['acond'])
    open(os.path.join(d, name + '.fx'), 'w', encoding='utf-8').write(fx)
    write_emd(os.path.join(d, name + '.emd'), name + '.fx')
    baked = None
    if bake:
        BP = dict(keys={next(v[0] for v in KEYABLE.values() if v[1] == t): kv for t, kv in keyed.items()},
                  src=os.path.basename(path), n=n, per_frame=float(per_frame), continuous=b['max_frame'] <= 0,
                  start=b['start_frame'], life=float(life), life_rndm=b['life_time_rndm'], volume=b['volume_type'],
                  vsize=float(b['volume_size']), vsweep=b['volume_sweep'] or 1.0, vminrad=b['volume_min_rad'],
                  fixed_interval=bool(b['flags'] & 2), divn=float(max(1, b['div_number'])), omni=b['vel_omni'],
                  axis=b['vel_axis'], vrnd=b['vel_rndm'], vdir=vel_dir, spread=b['spread'], vratio=b['init_vel_ratio'],
                  edir=b['dir'], etrans=etrans_p.tolist(), escale=b['scale'], erot=Rm.tolist(), drag=drag,
                  drag_rndm=b['air_resist_rndm'], accel=accel.tolist(), cvel=const_vel.tolist(), rdrift=rand_drift,
                  base_size=tuple(np.asarray(s['base_size']) * size_mul), axial=shape_axial, origin=origin, yonly=s['shape'] == 10,
                  prm=s['color_prm'], env=s['color_env'], prm_anim=s['prm_anim'], env_anim=s['env_anim'],
                  ramp_len=max(1, s['color_anim_max'] or 1), color_in=s['color_in_select'],
                  a_en=esp['alpha_enable'], a_in_t=esp['alpha_in_timing'], a_out_t=esp['alpha_out_timing'],
                  a_in=esp['alpha_in'], a_base=esp['alpha_base'], a_out=esp['alpha_out'],
                  s_en=esp['scale_enable'], s_in_t=esp['scale_in_timing'], s_out_t=esp['scale_out_timing'],
                  s_in=esp['scale_in'], s_out=esp['scale_out'], units=scale, loop_len=loop_len,
                  tiling=uv_tiling, mtx_tiling=tiling, sscale=sscale, strans=strans,
                  scroll=s['tex_scroll'], inc=s['tex_inc_trans'],
                  stripe=stripe, stripe_cross=s['shape'] == 6, r_en=esp['rot_enable'], r_angle=esp['rot_angle'],
                  r_angle_rndm=esp['rot_angle_rndm'], r_speed=esp['rot_speed'], r_speed_rndm=esp['rot_speed_rndm'],
                  r_dir=esp.get('rot_direction', 1.0))
        frames = bake_frames or (loop_len if b['max_frame'] > 0 else 300)
        if esp['rot_enable'] and not shape_axial and not stripe:
            notes.append('baked: particle spin is drawn by the .fx only (crossed quads have no screen plane)')
        if blend_mode == 1 and bdst == 1:
            notes.append('baked: additive blending needs the .fx; plain MMD draws the baked quads alpha-blended')
        if has_ramp:
            notes.append('baked: plain MMD uses the first colour of the colour ramp (its alpha is in the fade keys)')
        if pmx_tex is not main_tex:
            BP['tiling'] = (1.0, 1.0)        # the tiling and the texture matrix are in the masked texture
            BP['sscale'], BP['strans'], BP['mtx_tiling'] = (1.0, 1.0), (0.0, 0.0), (1.0, 1.0)
            if BP['scroll']:
                BP['scroll'] = False
                notes.append('baked: no texture scroll (the masked texture would slide the mask with it; the .fx scrolls)')
        baked = jpa_bake.bake(BP, rnd, d, name, frames, 'tex\\' + pmx_tex[0] if pmx_tex else None, write_pmx, notes,
                              stripe_segments(n, b['max_frame'] <= 0) if stripe else None)
        write_emd(os.path.join(d, name + '_baked.emd'), name + '.fx')
    print('%s: %s %d particles, %s, texture %s%s -> %s' % (
        os.path.basename(path), jpa.SHAPE_NAMES[s['shape']], n, 'continuous' if b['max_frame'] <= 0 else 'burst',
        pmx_tex[0] if pmx_tex else '-', ' + ramp' if has_ramp else '', os.path.join(d, name + '.pmx')))
    if baked:
        print('   baked: %d particles x %d %s, %d frames -> %s_baked.pmx (%d morphs), %s_baked.vmd (%d bone keys), '
              '%s_baked_morph.vmd (%d morph keys)' % (baked['particles'], baked['quads'],
                                                     'ribbon(s)' if baked.get('stripe') else 'crossed quads', baked['frames'], name, baked['morphs'],
                                                     name, baked['bone_keys'], name, baked['morph_keys']))
    for x in notes:
        print('   note:', x)
    return (d, baked) if bake else d


# KFA1 key types that act on a particle at its spawn: JPA name -> (BP dict key for jpa_bake, template name)
KEYABLE = {'VolumeSize': ('vsize', 'VSIZE'), 'VolumeSweep': ('vsweep', 'VSWEEP'), 'VolumeMinRad': ('vminrad', 'VMINRAD'),
           'LifeTime': ('life', 'LIFE'), 'InitialVelOmni': ('omni', 'OMNI'), 'InitialVelAxis': ('axis', 'AXIS'),
           'InitialVelDir': ('vdir', 'VDIR'), 'Spread': ('spread', 'SPREAD')}


def key_hlsl(name, keys, loop):
    """HLSL Hermite curve for KFA1 keys [(frame, value, tanIn, tanOut)] (looped over the last key's frame)"""
    T = keys[-1][0]
    L = ['float %s(float t)' % name, '{']
    if loop and T > 0:
        L.append('    t = fmod(max(t, 0), %r);' % T)
    L.append('    if (t <= %r) return %r;' % (keys[0][0], keys[0][1]))
    for a, c in zip(keys, keys[1:]):
        dt = c[0] - a[0]
        L.append('    if (t <= %r) { float u = (t - %r) / %r, u2 = u * u, u3 = u2 * u;' % (c[0], a[0], dt))
        L.append('        return (2*u3 - 3*u2 + 1) * %r + (-2*u3 + 3*u2) * %r + ((u3 - 2*u2 + u) * %r + (u3 - u2) * %r) * %r; }' % (
            a[1], c[1], a[3], c[2], dt))
    L.append('    return %r;' % keys[-1][1])
    L.append('}')
    return '\n'.join(L)


FX_TEMPLATE = r'''// %(name)s.fx - JParticle emitter %(src)s, generated by jpa2pmx
%(summary)s
%(notes)s
// Vertex layout (4 AddUV slots like every converted PMX; particle carriers reuse them for particle data):
// UV = quad corner, AddUV1 = (particle index, rnd0, rnd1, rnd2), AddUV2 = white, AddUV3 = (rnd3..rnd6), AddUV4 = 0
// Stripe shapes: 8 vertices per ribbon segment, AddUV2 = (slot at the segment's other end, its rnd0, u, ribbon 0/1)
// On <name>_baked.pmx (jpa2pmx --bake) AddUV4 = (crossed-quad slot, corner u, corner v, 1): the effect draws slot 0
// only, as one camera-facing quad, and ignores the baked bones/morphs (its own fade replaces the fade morphs).
// The emitter follows the PMX bone "emitter". Time follows the MMD timeline (30 game frames per second).

float4x4 ViewProjMatrix : VIEWPROJECTION;
float4x4 ViewMatrixInverse : VIEWINVERSE;
float    Time : TIME < bool SyncInEditMode = true; >;
float4   MatDiffuse : DIFFUSE < string Object = "Geometry"; >;
float4x4 EmitterMatrix : CONTROLOBJECT < string name = "(self)"; string item = "emitter"; >;

float StartFrame < string UIName = "Start frame"; string UIWidget = "Spinner"; float UIStep = 1; > = 0;
float LoopLength < string UIName = "Loop length (0=off)"; string UIWidget = "Spinner"; float UIStep = 1; > = %(loop_len)d;
float SpeedScale < string UIName = "Speed"; string UIWidget = "Slider"; float UIMin = 0; float UIMax = 4; > = 1.0;
float SizeScale  < string UIName = "Size"; string UIWidget = "Slider"; float UIMin = 0; float UIMax = 4; > = 1.0;

static const float  UNITS = %(units)s;           // game units -> MMD units
static const float  N = %(n)d;
static const float  PER_FRAME = %(per_frame)s;
static const bool   CONTINUOUS = %(continuous)d;
static const float  MAX_FRAME = %(max_frame)d, START = %(start)d, LIFE = %(life)d, LIFE_RNDM = %(life_rndm)s;
static const int    VOLUME = %(volume)d;
static const float  VSIZE = %(vsize)s, VSWEEP = %(vsweep)s, VMINRAD = %(vminrad)s;
static const bool   FIXED_INTERVAL = %(fixed_interval)d;
static const float  DIVN = %(divn)d;
static const float  OMNI = %(omni)s, AXIS = %(axis)s, VRND = %(vrnd)s, VDIR = %(vdir)s, SPREAD = %(spread)s, VRATIO = %(vratio)s;
static const float3 EDIR = %(edir)s, ETRANS = %(etrans)s, ESCALE = %(escale)s;
static const float3x3 EROT = { %(erot0)s, %(erot1)s, %(erot2)s };
static const float  DRAG = %(drag)s, DRAG_RNDM = %(drag_rndm)s, RAND_DRIFT = %(rdrift)s;
static const float3 ACCEL = %(accel)s, CONST_VEL = %(cvel)s;
static const float2 BASE_SIZE = %(base_size)s;
static const bool   AXIAL = %(axial)d, Y_BILLBOARD = %(yonly)d;
static const float4 PRM = %(prm)s, ENV = %(env)s;
static const bool   HAS_RAMP = %(has_ramp)d;
static const float  RAMP_LEN = %(ramp_len)s;
static const bool   A_EN = %(a_en)d, S_EN = %(s_en)d, R_EN = %(r_en)d;
static const float  A_IN_T = %(a_in_t)s, A_OUT_T = %(a_out_t)s, A_IN = %(a_in)s, A_BASE = %(a_base)s, A_OUT = %(a_out)s;
static const float  S_IN_T = %(s_in_t)s, S_OUT_T = %(s_out_t)s;
static const float2 S_IN = %(s_in)s, S_OUT = %(s_out)s;
static const float  R_ANGLE = %(r_angle)s, R_SPEED = %(r_speed)s, R_ANGLE_RNDM = %(r_angle_rndm)s, R_SPEED_RNDM = %(r_speed_rndm)s;
static const float  R_DIR = %(r_dir)s;   // probability of the + spin direction
static const float2 TILING = %(tiling)s;
static const float2 SCROLL = %(scroll)s;          // BSP1 texture scroll per frame (particle age; stripes: emitter clock)
static const bool   TEX_MTX = %(tex_mtx)d;               // texture matrix on (JPADrawExecSetTexMtx)
static const float2 TSCALE = %(tscale)s, STRANS = %(strans)s;   // its static scale / translation
static const bool   STRIPE = %(stripe)d, STRIPE_CROSS = %(stripe_cross)d, DIR_VEL = %(dir_vel)d;
static const float  AREF0 = %(aref0)d, AREF1 = %(aref1)d;

#if %(has_tex)d
texture2D Tex < string ResourceName = "tex/%(tex)s"; >;
sampler2D TexSamp = sampler_state { texture = <Tex>; MINFILTER = LINEAR; MAGFILTER = LINEAR; MIPFILTER = LINEAR; ADDRESSU = %(wrap)s; ADDRESSV = %(wrap)s; };
#endif
#if %(has_second)d
texture2D Tex2 < string ResourceName = "tex/%(second)s"; >;
sampler2D Tex2Samp = sampler_state { texture = <Tex2>; MINFILTER = LINEAR; MAGFILTER = LINEAR; MIPFILTER = LINEAR; ADDRESSU = CLAMP; ADDRESSV = CLAMP; };
#endif
#if %(has_ramp)d
texture2D Ramp < string ResourceName = "tex/%(ramp)s_colorramp.dds"; >;
sampler2D RampSamp = sampler_state { texture = <Ramp>; MINFILTER = POINT; MAGFILTER = POINT; MIPFILTER = NONE; ADDRESSU = CLAMP; ADDRESSV = CLAMP; };
#endif

struct VS_IN  { float4 Pos : POSITION; float2 Tex : TEXCOORD0; float4 Add1 : TEXCOORD1; float4 Add2 : TEXCOORD2; float4 Add3 : TEXCOORD3;
                float4 Add4 : TEXCOORD4; };
struct VS_OUT { float4 Pos : POSITION; float2 Tex : TEXCOORD0; float4 Prm : COLOR0; float4 Env : COLOR1; float Baked : TEXCOORD1;
                float2 Tex2 : TEXCOORD2; };

// KFA1 emitter keys (Hermite: frame, value, tanIn, tanOut), read at each particle's spawn
%(keyfuncs)s

float3 RandDir(float u, float v)
{
    float z = u * 2 - 1, a = v * 6.2831853, r = sqrt(saturate(1 - z * z));
    return float3(r * cos(a), z, r * sin(a));
}

// position after t frames with per-frame drag d and constant acceleration a (closed form)
float3 Integrate(float3 v0, float3 a, float d, float t)
{
    float k = -log(max(d, 1e-4));
    if (k < 1e-4) return v0 * t + 0.5 * a * t * t;
    float e = exp(-k * t);
    return (a / k) * t + (v0 - a / k) * (1 - e) / k;
}

// spawn frame and age of particle slot i at emitter frame `frame` (age < 0: not spawned yet)
float AgeOf(float i, float frame)
{
    float spawn = START + ((PER_FRAME >= 1) ? floor(i / PER_FRAME) : i / max(PER_FRAME, 1e-4));
    float age = frame - spawn;
    if (CONTINUOUS) {
        float period = N / max(PER_FRAME, 1e-4);
        age = (frame >= spawn) ? fmod(frame - spawn, period) : -1;
    }
    return age;
}

float LifeAt(float t) { return %(life_at)s; }

// particles emitted up to emitter frame t (stripe ranks)
float EmitCount(float t)
{
    if (t < START) return 0;
    float c = (PER_FRAME >= 1) ? ceil((floor(t - START) + 1) * PER_FRAME - 1e-3) : floor((t - START) * PER_FRAME + 1e-3) + 1;
    return CONTINUOUS ? c : min(c, N);
}

// JPADrawExecSetTexMtx (no rotation): uv' = T/2 + S (uv - T/2 - (static trans + scroll x tick))
float2 TexMtx(float2 uv, float tick)
{
    if (!TEX_MTX) return uv;
    float2 h = TILING * 0.5;
    return h + TSCALE * (uv - h - (STRANS + SCROLL * tick));
}

float Timing(float p, float tin, float tout, float vin, float vbase, float vout)
{
    if (p < tin)  return lerp(vin, vbase, p / max(tin, 1e-4));
    if (p > tout) return lerp(vbase, vout, (p - tout) / max(1 - tout, 1e-4));
    return vbase;
}

VS_OUT VS(VS_IN In)
{
    VS_OUT Out = (VS_OUT)0;
    float i = In.Add1.x;
    float4 r0 = float4(In.Add1.yzw, In.Add3.x), r1 = In.Add3.yzww;
    bool baked = In.Add4.w > 0.5;                       // jpa2pmx --bake PMX
    if (baked && In.Add4.x > 0.5) { Out.Pos = float4(0, 0, 0, 0); return Out; }   // crossed-quad slots 1, 2: unused here
    float2 corner = baked ? In.Add4.yz : In.Tex;
    Out.Baked = baked ? 1 : 0;

    // ---- spawn time and age (game frames)
    float frame = (Time * 30.0 - StartFrame) * SpeedScale;
    if (LoopLength > 0 && !CONTINUOUS) frame = fmod(max(frame, 0), LoopLength);
    float age = AgeOf(i, frame);
    // ---- emitter key animation (KFA1): read on the emitter clock at this particle's spawn
    float tEmit = frame - age;
%(keyblock)s
    float life = K_LIFE * (1 - LIFE_RNDM * r0.x);
    if (age < 0 || age >= life) { Out.Pos = float4(0, 0, 0, 0); return Out; }
    float p = age / life;
    float rank = 0, elems = 0;
    if (STRIPE) {
        // a ribbon segment is drawn while the particles at both its ends live; v = rank / (live count - 1)
        float j = In.Add2.x, ageJ = AgeOf(j, frame);
        float lifeJ = LifeAt(frame - ageJ) * (1 - LIFE_RNDM * In.Add2.y);
        if (ageJ < 0 || ageJ >= lifeJ || (STRIPE_CROSS == 0 && In.Add2.w > 0.5)) { Out.Pos = float4(0, 0, 0, 0); return Out; }
        float after = (PER_FRAME >= 1) ? ceil((floor(i / PER_FRAME) + 1) * PER_FRAME - 1e-3) - 1 - i : 0;
        rank = EmitCount(frame) - EmitCount(frame - age) + after;
        elems = EmitCount(frame) - EmitCount(frame - LifeAt(frame));
        if (elems < 2) { Out.Pos = float4(0, 0, 0, 0); return Out; }
    }

    // ---- emitter volume (game units, emitter space)
    float3 pos = 0, odir = RandDir(r0.y, r0.z);
    float rad = K_VSIZE * lerp(K_VMINRAD, 1, r0.w);
    float ang = (FIXED_INTERVAL ? (fmod(i, DIVN) / DIVN) : r0.y) * 6.2831853 * K_VSWEEP;
    if (VOLUME == 0) pos = (r1.xyz - 0.5) * K_VSIZE;                                 // cube
    else if (VOLUME == 1) { pos = odir * rad; }                                       // sphere
    else if (VOLUME == 2) { pos = float3(sin(ang) * rad, (r1.x - 0.5) * K_VSIZE, cos(ang) * rad); }   // cylinder
    else if (VOLUME == 3) { pos = float3(sin(ang), 0, cos(ang)) * K_VSIZE + odir * K_VSIZE * K_VMINRAD; } // torus
    else if (VOLUME == 5) { pos = float3(sin(ang), 0, cos(ang)) * rad; }              // circle
    else if (VOLUME == 6) { pos = float3((r1.x - 0.5) * K_VSIZE, 0, 0); }             // line
    float3 omniDir = (VOLUME == 4 || length(pos) < 1e-3) ? odir : normalize(pos);
    if (VOLUME == 5 || VOLUME == 2) omniDir = normalize(float3(pos.x, 0, pos.z) + 1e-5);
    float3 axisDir = normalize(float3(pos.x, 0, pos.z) + 1e-5);

    // ---- initial velocity
    float3 cone = normalize(EDIR + (RandDir(r1.y, r1.z) * K_SPREAD));
    float3 v0 = K_OMNI * omniDir + K_AXIS * axisDir + K_VDIR * cone + VRND * (r1.xyz * 2 - 1);
    v0 *= 1 + VRATIO * (r0.x * 2 - 1);

    // ---- integrate: drag, field acceleration, field velocity, random drift
    float drag = DRAG * (1 - DRAG_RNDM * r0.w);
    float3 drift = RAND_DRIFT * (float3(r1.z, r1.x, r1.y) * 2 - 1) * 0.5;
    float3 ofs = Integrate(v0, ACCEL, drag, age) + (CONST_VEL + drift) * age;
    float3 vel = v0 * pow(max(drag, 1e-4), age) + ACCEL * age + CONST_VEL;
    float3 local = mul(EROT, (pos + ofs) * ESCALE) + ETRANS;
    float3 lvel  = mul(EROT, vel);

    // ---- to MMD space (Z mirror, units) and through the emitter bone
    float3 mmdLocal = float3(local.x, local.y, -local.z) * UNITS;
    float3 mmdVel   = float3(lvel.x, lvel.y, -lvel.z);
    float3 center = mul(float4(mmdLocal, 1), EmitterMatrix).xyz;
    float3 wvel = mul(mmdVel, (float3x3)EmitterMatrix);

    // ---- size, rotation, billboard
    float2 scl = 1;
    if (S_EN) scl = float2(Timing(p, S_IN_T, S_OUT_T, S_IN.x, 1, S_OUT.x), Timing(p, S_IN_T, S_OUT_T, S_IN.y, 1, S_OUT.y));
    float2 halfSize = BASE_SIZE * scl * 25.0 * UNITS * SizeScale;
    float4 prm = PRM, env = ENV;
    float tick = STRIPE ? frame : age;                 // stripes animate texture and colour on the emitter clock
#if %(has_ramp)d
    float u = (min(tick, RAMP_LEN) + 0.5) / (RAMP_LEN + 1);
    prm = tex2Dlod(RampSamp, float4(u, 0.25, 0, 0));
    env = tex2Dlod(RampSamp, float4(u, 0.75, 0, 0));
#endif
    if (A_EN && !STRIPE) prm.a *= Timing(p, A_IN_T, A_OUT_T, A_IN, A_BASE, A_OUT);
    Out.Prm = prm; Out.Env = env;

    if (STRIPE) {
        // JPADrawExecStripe(Cross): frame X = side, Y = direction, Z = up carried from the emitter's Y axis
        // the game seeds the frame with the emitter's Y axis at spawn and carries it along every frame
        // (params->unk0 = dir x side, per particle): the spawn frame turned by the rotation dir0 -> dir
        float3 dirG = (length(lvel) > 1e-6) ? normalize(lvel) : float3(0, 1, 0);
        float3 lvel0 = mul(EROT, v0 + CONST_VEL);
        float3 dir0 = (length(lvel0) > 1e-6) ? normalize(lvel0) : float3(0, 1, 0);
        float3 side = cross(mul(EROT, float3(0, 1, 0)), dir0);
        side = (length(side) > 1e-6) ? normalize(side) : (STRIPE_CROSS ? float3(0, 1, 0) : float3(1, 0, 0));
        float3 rax = cross(dir0, dirG); float rs = length(rax), rc = dot(dir0, dirG);
        if (rs > 1e-6) { rax /= rs; side = side * rc + cross(rax, side) * rs + rax * dot(rax, side) * (1 - rc); }
        float3 upG = normalize(cross(dirG, side));
        float a = R_EN ? R_ANGLE + R_ANGLE_RNDM * (r0.y * 2 - 1) + ((r0.w < R_DIR) ? 1 : -1) * R_SPEED * (1 + R_SPEED_RNDM * r0.z) * age : 0;
        float sa = sin(a), ca = cos(a), su = In.Add2.z, v = rank / (elems - 1);
        float3 o = (In.Add2.w < 0.5) ? (su < 0.5 ? -1 : 1) * halfSize.x * (ca * side + sa * upG)
                                     : (su < 0.5 ? 1 : -1) * halfSize.y * (-sa * side + ca * upG);
        float3 wpos = center + mul(float3(o.x, o.y, -o.z), (float3x3)EmitterMatrix);
        Out.Pos = mul(float4(wpos, 1), ViewProjMatrix);
        Out.Tex = TexMtx(float2(su, v), frame);
        Out.Tex2 = float2(su, v);
        return Out;
    }

    float2 c = corner * 2 - 1;
    float3 right = ViewMatrixInverse[0].xyz, up = ViewMatrixInverse[1].xyz;
    if (Y_BILLBOARD) up = float3(0, 1, 0);
    if (AXIAL && length(wvel) > 1e-5) {
        float3 dir = normalize(wvel);
        float3 side = normalize(cross(dir, ViewMatrixInverse[2].xyz) + 1e-6);
        right = dir; up = side;
        c.x = corner.x;                 // anchored at the particle, extending along the velocity
        halfSize.x *= 2;
    }
    if (R_EN && !AXIAL) {
        float a = R_ANGLE + R_ANGLE_RNDM * (r0.y * 2 - 1) + ((r0.w < R_DIR) ? 1 : -1) * R_SPEED * (1 + R_SPEED_RNDM * r0.z) * age;
        float sa = sin(a), ca = cos(a);
        c = float2(c.x * ca - c.y * sa, c.x * sa + c.y * ca);
    }
    float3 wpos = center + right * c.x * halfSize.x + up * c.y * halfSize.y;
    Out.Pos = mul(float4(wpos, 1), ViewProjMatrix);
    Out.Tex = TexMtx(corner * TILING, age);          // BSP1 texture matrix, scrolled by the particle's age
    Out.Tex2 = corner;                                // the mask (second texture) doesn't scroll
    return Out;
}

float4 PS(VS_OUT In) : COLOR0
{
    float4 prm = In.Prm, env = In.Env;
    float4 tex = 1;
#if %(has_tex)d
    tex = tex2D(TexSamp, In.Tex);
#endif
    float4 c;
    c.rgb = %(color_in)s;
    c.a = tex.a * prm.a;
#if %(has_second)d
    c *= tex2D(Tex2Samp, In.Tex2);
#endif
    float A = round(saturate(c.a) * 255);
    clip((ACOND) ? 1 : -1);
    c.a *= (In.Baked > 0.5) ? 1.0 : MatDiffuse.a;      // baked PMX: its fade morphs are for plain MMD
    return saturate(c);
}

#define STATES %(states)s
technique MainTec   < string MMDPass = "object";    > { pass P { STATES VertexShader = compile vs_3_0 VS(); PixelShader = compile ps_3_0 PS(); } }
technique MainTecSS < string MMDPass = "object_ss"; > { pass P { STATES VertexShader = compile vs_3_0 VS(); PixelShader = compile ps_3_0 PS(); } }
technique EdgeTec   < string MMDPass = "edge";      > { }
technique ShadowTec < string MMDPass = "shadow";    > { }
technique ZplotTec  < string MMDPass = "zplot";     > { }
'''


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('files', nargs='+'); ap.add_argument('-o', '--outdir', default='.')
    ap.add_argument('--scale', type=float, default=0.125)
    ap.add_argument('--max-particles', type=int, default=1024)
    ap.add_argument('--bake', action='store_true',
                    help='also write <name>_baked.pmx + _baked.vmd (bones) + _baked_morph.vmd (size/fade/UV morphs) '
                         'for plain MMD')
    ap.add_argument('--bake-frames', type=int, default=None,
                    help='frames to bake (default: one cycle for bursts, 300 = 10 s for continuous emitters)')
    a = ap.parse_args()
    for fn in a.files:
        convert(fn, a.outdir, a.scale, a.max_particles, a.bake, a.bake_frames)
