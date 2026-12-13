"""scene2pmm: Super Mario Sunshine scene.bin -> MikuMikuDance project (.pmm, "Polygon Movie maker 0002")

Loads every converted PMX that a scene object links to (see scene2pmx --models) plus the stage
models, and places each one with an initial keyframe on its root bone: translation and rotation
from scene.bin (Z mirrored, game cm -> MMD units), pivot-corrected so the object's origin lands
on the placement.  Camera starts on Mario's spawn point; the light uses the game's object sun.

With --morph-motion a .vmd is written beside the .pmm (same base name) that places every model
through the scene rig's transform morphs instead of the bone poses: the rig (scene/scene.pmx,
built with scene2pmx --transform-morphs) is loaded into the project too, each model's root bone
is keyed at rest and its "<object>" morph is keyed 1, so the placement comes from the morph
weight.  The rig's own helper vertices carry the translation; each model's root bone gets the
placement's rotation/scale and the pivot correction, so the morph keys are safe to copy onto a
model whose morph names differ.  Objects with no rig morph (lights, Mario spawn points, models
without a placement) keep their bone keys.

PMM layout written from the public nanoem PMM reader/writer documentation (MPL project).
MMD stores model paths as given: pass --root with the folder this package lives in on the
Windows machine (e.g. --root "C:\\MMD\\UserFile\\SMS") to get absolute paths MMD can open
directly; without it paths are relative to the .pmm.

usage: scene2pmm.py scene.bin package_dir out.pmm [--root WINPATH] [--scale 0.125]
                   [--no-stage] [--with-rig] [--max-models 255] [--morph-motion]
"""
import os, sys, math, struct, argparse, csv
import numpy as np
import sms_scene, scene2pmx

DEFAULT_INTERP = bytes([20, 20, 107, 107])
S = np.diag([1.0, 1.0, -1.0])


# ------------------------------------------------------------------ PMX name reader
def pmx_info(path):
    """Bone names (+ positions) and morph names of a PMX 2.0 file, in file order."""
    d = open(path, 'rb').read(); o = 9 + d[8]
    g = d[9:9 + d[8]]; enc, nadd, vs, ts, ms, bs, mos = g[0], g[1], g[2], g[3], g[4], g[5], g[6]

    def s():
        nonlocal o
        l, = struct.unpack_from('<i', d, o); raw = d[o + 4:o + 4 + l]; o += 4 + l
        return raw.decode('utf-16-le' if enc == 0 else 'utf-8')

    def idx(sz):
        nonlocal o
        v, = struct.unpack_from('<' + {1: 'b', 2: 'h', 4: 'i'}[sz], d, o); o += sz; return v
    name = s(); s(); s(); s()
    nv, = struct.unpack_from('<i', d, o); o += 4
    for _ in range(nv):
        o += 32 + 16 * nadd
        wt = d[o]; o += 1
        o += {0: bs, 1: 2 * bs + 4, 2: 4 * bs + 16, 3: 2 * bs + 4 + 36, 4: 4 * bs + 16}[wt] + 4
    nf, = struct.unpack_from('<i', d, o); o += 4 + nf * vs
    nt, = struct.unpack_from('<i', d, o); o += 4
    for _ in range(nt): s()
    nm, = struct.unpack_from('<i', d, o); o += 4
    for _ in range(nm):
        s(); s(); o += 16 + 12 + 4 + 12 + 1 + 16 + 4; idx(ts); idx(ts); o += 1
        shared = d[o]; o += 1
        if shared: o += 1
        else: idx(ts)
        s(); o += 4
    nb, = struct.unpack_from('<i', d, o); o += 4
    bones = []
    for _ in range(nb):
        bn = s(); s(); pos = struct.unpack_from('<3f', d, o); o += 12; idx(bs); o += 4
        fl, = struct.unpack_from('<H', d, o); o += 2
        o += bs if fl & 1 else 12
        if fl & 0x0300: o += bs + 4
        if fl & 0x0400: o += 12
        if fl & 0x0800: o += 24
        if fl & 0x2000: o += 4
        if fl & 0x0020:
            idx(bs); o += 8; nl, = struct.unpack_from('<i', d, o); o += 4
            for _ in range(nl):
                idx(bs); lim = d[o]; o += 1 + (24 if lim else 0)
        bones.append((bn, np.array(pos)))
    nmo, = struct.unpack_from('<i', d, o); o += 4
    morphs = []
    for _ in range(nmo):
        mn = s(); s(); o += 1; typ = d[o]; o += 1
        cnt, = struct.unpack_from('<i', d, o); o += 4
        size = {0: mos + 4, 1: vs + 12, 2: bs + 28, 3: vs + 16, 4: vs + 16, 5: vs + 16, 6: vs + 16, 7: vs + 16,
                8: ms + 1 + 112, 9: mos + 4, 10: 0}[typ]
        o += cnt * size
        morphs.append(mn)
    return dict(name=name, bones=bones, morphs=morphs)


# ------------------------------------------------------------------ binary helpers
class W:
    def __init__(self): self.b = bytearray()
    def u8(self, v): self.b += struct.pack('<B', v & 0xFF)
    def i32(self, v): self.b += struct.pack('<i', v)
    def f32(self, *v): self.b += struct.pack('<%df' % len(v), *v)
    def fixed(self, s, n):
        e = s.encode('shift_jis', 'replace')[:n - 1]; self.b += e + b'\0' * (n - len(e))
    def var(self, s):
        e = s.encode('shift_jis', 'replace')[:255]; self.u8(len(e)); self.b += e
    def base(self, frame=0, prev=0, nxt=0, index=None):
        if index is not None: self.i32(index)
        self.i32(frame); self.i32(prev); self.i32(nxt)


def quat_from_matrix(R):
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1) * 2; q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1 + R[0, 0] - R[1, 1] - R[2, 2]) * 2; q = [0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s]
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1 + R[1, 1] - R[0, 0] - R[2, 2]) * 2; q = [(R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s]
    else:
        s = math.sqrt(1 + R[2, 2] - R[0, 0] - R[1, 1]) * 2; q = [(R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s, (R[1, 0] - R[0, 1]) / s]
    q = np.array(q); return q / np.linalg.norm(q)


# ------------------------------------------------------------------ motion (.vmd)
def sjis(s, n):
    b = s.encode('shift_jis', 'replace')[:n]
    return b + b'\0' * (n - len(b))


def write_vmd_file(path, model_name, bone, morphs):
    """A one-frame VMD: bone keys (bone index or name, frame, t, q) and morph keys (name, frame, weight)."""
    bone = [(inst['info']['bones'][bn][0] if inst['info']['bones'] else 'center', fr, t, q)
            for inst, bn, fr, t, q in bone]
    interp = bytes([20, 20, 0, 0, 20, 20, 20, 20, 107, 107, 107, 107, 107, 107, 107, 107] * 4)
    with open(path, 'wb') as fp:
        fp.write(sjis('Vocaloid Motion Data 0002', 30)); fp.write(sjis(model_name, 20))
        fp.write(struct.pack('<I', len(bone)))
        for name, fr, tt, qq in bone:
            fp.write(sjis(name, 15))
            fp.write(struct.pack('<I3f4f', fr, *tt, *qq)); fp.write(interp)
        fp.write(struct.pack('<I', len(morphs)))
        for mn, fr, wgt in morphs:
            fp.write(sjis(mn, 15)); fp.write(struct.pack('<If', fr, wgt))
        fp.write(struct.pack('<III', 0, 0, 0))   # camera, light, self-shadow
    return len(morphs)


def write_morph_vmd(path, model_name, inst):
    """One-model VMD: the placement carried by a morph weight instead of the bone pose.

    Bone keys hold what a vertex morph cannot (rotation, scale) plus the pivot correction;
    the morph key is the placement itself, at weight 1 from frame 0.
    """
    pose = inst.get('bone_pose', {})
    t, q = pose.get(0, ((0, 0, 0), (0, 0, 0, 1)))
    # only a morph on the placed model itself can be keyed here; a rig morph belongs to the rig
    morphs = [(inst['morph'], 0, 1.0)] if inst.get('morph') and inst.get('morph_source') == 'model' else []
    return write_vmd_file(path, model_name, [(inst, 0, 0, t, q)], morphs)


def write_rig_vmd(path, model_name, inst, morphs):
    """One VMD for the whole rig: every transform morph keyed at weight 1, root bone at rest.

    Applied to the rig model (scene.pmx) in MMD, the rig's helper vertices move to the scene
    positions, so the placements sit in the rig itself rather than on each placed model.
    """
    t, q = inst.get('bone_pose', {}).get(0, ((0, 0, 0), (0, 0, 0, 1)))
    return write_vmd_file(path, model_name, [(inst, 0, 0, t, q)], [(mn, 0, 1.0) for mn in morphs])


# ------------------------------------------------------------------ document
def write_model(w, idx, inst):
    info = inst['info']; nb = len(info['bones']); nm = len(info['morphs'])
    w.u8(idx); w.var(inst['name']); w.var(inst['name_en']); w.fixed(inst['path'], 256)
    w.u8(0)                                    # fixed tracks
    w.i32(nb)
    for bn, _ in info['bones']: w.var(bn)
    w.i32(nm)
    for mn in info['morphs']: w.var(mn)
    w.i32(0)                                   # IK bones
    w.i32(0)                                   # outside-parent subject bones
    w.u8(inst['draw_order'] + 1); w.u8(1)      # draw order (1-based), visible
    w.i32(0); w.i32(-1); w.i32(-1); w.i32(-1); w.i32(-1)   # selected bone / morphs
    w.u8(0)                                    # expansion states
    w.i32(0); w.i32(0)                         # vertical scroll, last frame
    for bi in range(nb):                       # initial bone keyframes
        t, q = inst['bone_pose'].get(bi, ((0, 0, 0), (0, 0, 0, 1)))
        w.base(); w.b += DEFAULT_INTERP * 4; w.f32(*t); w.f32(*q); w.u8(0); w.u8(0)
    w.i32(0)                                   # bone keyframes
    for _ in range(nm):                        # initial morph keyframes
        w.base(); w.f32(0.0); w.u8(0)
    w.i32(0)                                   # morph keyframes
    w.base(); w.u8(1); w.u8(0)                 # initial model keyframe: visible, (no IK), selected
    w.i32(0)                                   # model keyframes
    for bi in range(nb):                       # bone states (current pose = initial pose)
        t, q = inst['bone_pose'].get(bi, ((0, 0, 0), (0, 0, 0, 1)))
        w.f32(*t); w.f32(*q); w.u8(0); w.u8(0); w.u8(0)
    for _ in range(nm): w.f32(0.0)             # morph states
    w.u8(0); w.f32(1.0); w.u8(1); w.u8(inst['draw_order'] + 1)   # add-blend, edge width, self-shadow, transform order


def write_pmm(path, instances, camera, light):
    w = W()
    sig = b'Polygon Movie maker 0002'; w.b += sig + b'\0' * (30 - len(sig))
    w.i32(1920); w.i32(1080); w.i32(250); w.f32(30.0)
    w.u8(1)                                    # editing CLA
    for _ in range(6): w.u8(1)                 # camera, light, accessory, bone, morph, self-shadow panels
    w.u8(0); w.u8(len(instances))              # selected model, model count
    for i, inst in enumerate(instances):
        write_model(w, i, inst)
    # camera: initial keyframe, keyframes, current state
    def cam_kf():
        w.base(); w.f32(camera['distance']); w.f32(*camera['look_at']); w.f32(*camera['angle'])
        w.i32(-1); w.i32(-1); w.b += DEFAULT_INTERP * 6; w.u8(0); w.i32(30); w.u8(0)
    cam_kf(); w.i32(0)
    w.f32(*camera['look_at']); w.f32(*camera['position']); w.f32(*camera['angle']); w.u8(0)
    # light
    w.base(); w.f32(*light['color']); w.f32(*light['direction']); w.u8(0); w.i32(0)
    w.f32(*light['color']); w.f32(*light['direction'])
    # accessories: none
    w.u8(0); w.i32(0); w.u8(0)
    # playback / view
    w.i32(0); w.i32(0); w.i32(735); w.i32(0)   # current frame, h-scroll, thumb, editing mode
    w.u8(0); w.u8(0); w.u8(0); w.u8(0); w.i32(0); w.i32(0)   # look mode, loop, begin/end enabled, begin, end
    w.u8(0); w.fixed('', 256)                  # audio
    w.i32(0); w.i32(0); w.f32(1.0); w.fixed('', 256); w.i32(0)  # background video
    w.i32(0); w.i32(0); w.f32(1.0); w.fixed('', 256); w.u8(0)   # background image
    w.u8(1); w.u8(1); w.u8(0)                  # info shown, grid/axis, ground shadow (off: stages)
    w.f32(30.0); w.i32(2); w.i32(-1); w.f32(1.0)   # fps, capture mode, accessory-after-models, ground shadow brightness
    w.u8(0); w.u8(1)                           # translucent ground shadow, physics mode
    # gravity
    w.f32(9.8); w.i32(10); w.f32(0, -1, 0); w.u8(0)
    w.base(); w.u8(0); w.i32(10); w.f32(9.8); w.f32(0, -1, 0); w.u8(0); w.i32(0)
    # self shadow
    w.u8(1); w.f32(0.01125); w.base(); w.u8(1); w.f32(0.01125); w.u8(0); w.i32(0)
    w.f32(0, 0, 0)                             # edge colour
    w.u8(0)                                    # black background
    w.i32(-1); w.i32(-1)                       # camera look-at model / bone
    for i in range(16): w.f32(1.0 if i % 5 == 0 else 0.0)
    w.u8(0); w.u8(0); w.u8(1); w.i32(0)        # follow look-at, (unknown), physics ground, frame in text field
    if instances:
        w.u8(1)
        for i, inst in enumerate(instances):
            w.u8(i); w.i32(0)
    else:
        w.u8(0)
    open(path, 'wb').write(w.b)
    return len(w.b)


def build(scene_path, pkg, out_pmm, root=None, scale=0.125, stage=True, with_rig=False, max_models=255,
          morph_motion=False, morph_source=None):
    """morph_source: 'rig' (default for --morph-motion) moves the scene rig's transform morphs; 'model'
    moves a morph on the placed models themselves (stub in code: those models get no motion)."""
    rig_dir = os.path.join(os.path.dirname(os.path.abspath(out_pmm)) or '.', '_scene_rig')
    rows, _ = scene2pmx.convert(scene_path, rig_dir, scale, 'scene', pkg, transform_morphs=morph_motion)
    out_dir = os.path.dirname(os.path.abspath(out_pmm))

    def model_path(rel):
        full = os.path.join(pkg, rel)
        if root:
            return root.rstrip('\\/') + '\\' + os.path.relpath(full, pkg).replace('/', '\\')
        return os.path.relpath(full, out_dir).replace('/', '\\')

    cache = {}
    def info(rel):
        if rel not in cache:
            cache[rel] = pmx_info(os.path.join(pkg, rel))
        return cache[rel]

    instances = []
    def add(rel, label, label_en, pos=(0, 0, 0), rot=(0, 0, 0), scl=(1, 1, 1), morph=None, bone_pos=None,
            source=None):
        """One placed model.  morph = the rig's transform morph carrying this placement;
        bone_pos = where the morph puts the object's origin (its MMD position), used for the
        pivot correction and the rotation/scale keys when the morph does the translating."""
        inf = info(rel)
        R = S @ scene2pmx.rot_matrix(rot) @ S
        T = S @ np.asarray(pos, float) * scale
        p0 = inf['bones'][0][1] if inf['bones'] else np.zeros(3)
        t = T + R @ p0 - p0                   # bone 0 rotates about its rest position
        if morph:
            # the rig's helper vertex already translates by T, so the bone must not add T again:
            # it only rotates the model about its rest position, and MMD applies that rotation
            # about p0, which keeps the origin where the morph put it
            t = R @ p0 - p0
        pose = {0: (tuple(t), tuple(quat_from_matrix(R)))}
        instances.append(dict(name=label, name_en=label_en, path=model_path(rel), info=inf, bone_pose=pose,
                              draw_order=len(instances), scale=scl, morph=morph, morph_source=source))

    if stage:
        for rel in ('sky/sky.pmx', 'map/map.pmx', 'sea/sea.pmx', 'seaindirect/seaindirect.pmx'):
            if os.path.exists(os.path.join(pkg, rel)):
                sky = next((r for r in rows if r['type'] == 'Sky'), None)
                pos = sky['pos'] if (rel.startswith('sky') and sky) else (0, 0, 0)
                add(rel, os.path.basename(rel)[:-4], os.path.basename(rel)[:-4], pos)
    if stage and os.path.exists(os.path.join(pkg, 'sun/sun.pmx')):
        # SunModel billboard: its "sun" bone already rests at the scene position; drawn right
        # after the sky so the stage occludes it
        inst_sun = info('sun/sun.pmx')
        instances.insert(1 if instances and instances[0]['name'] == 'sky' else 0,
                         dict(name='sun', name_en='SunModel', path=model_path('sun/sun.pmx'), info=inst_sun,
                              bone_pose={}, draw_order=0, scale=(1, 1, 1)))
        for k, inst in enumerate(instances):
            inst['draw_order'] = k
    rig_pmx = os.path.join(pkg, 'scene/scene.pmx')
    if morph_motion:
        # the rig itself has to be in the project: its helper vertices carry the translations
        rig_rel = os.path.join(rig_dir, 'scene.pmx').replace(os.sep, '/')
        add(rig_rel, 'scene', 'scene')
        inst_rig = instances[-1]
        rig_morphs = set(inst_rig['info']['morphs'])
    elif with_rig and os.path.exists(rig_pmx):
        add('scene/scene.pmx', 'scene', 'scene')
    skipped = 0
    morph_placed = 0
    for r in rows:
        if not r['converted_model']:
            continue
        if len(instances) >= max_models:
            skipped += 1; continue
        mm = S @ np.asarray(r['pos'], float) * scale if morph_motion else None
        mname = r['bone'] if morph_motion and r['bone'] in rig_morphs else None
        if mname:
            morph_placed += 1
        add(r['converted_model'], r['desc'] or r['type'], r['type'], r['pos'], r['rot'], r['scale'],
            morph=mname, bone_pos=mm, source='rig' if mname else None)
    # light from the game's object sun (scene.bin), MMD light direction points from the light
    sun = np.array([200000.0, 500000.0, -200000.0]); direction = -sun / np.linalg.norm(sun)
    light = dict(color=(154 / 255,) * 3, direction=tuple(direction))
    mario = next((r for r in rows if r['type'] == 'Mario'), None)
    la = (S @ np.asarray(mario['pos'] if mario else (0, 300, 7400), float) * scale) + np.array([0, 15.0, 0])
    camera = dict(look_at=tuple(la), distance=-120.0, angle=(math.radians(10), 0.0, 0.0),
                  position=tuple(la + np.array([0, 0, -120.0])))
    size = write_pmm(out_pmm, instances, camera, light)
    nonunit = sum(1 for i in instances if any(abs(s - 1) > 1e-3 for s in i['scale']))
    extra = ''
    if morph_motion:
        # per-model motions beside the .pmm: <pmm>_motion/NN_<model>.vmd, morph weight = placement
        mdir = os.path.splitext(out_pmm)[0] + '_motion'
        os.makedirs(mdir, exist_ok=True)
        vmd_rows = []
        for inst in instances:
            if not inst.get('morph'):
                continue
            fn = '%02d_%s.vmd' % (inst['draw_order'], ''.join(c if c not in '\\/:*?\"<>|' else '_' for c in inst['name'])[:40])
            if write_morph_vmd(os.path.join(mdir, fn), inst['name'], inst):
                vmd_rows.append((inst['name'], inst['morph'], fn))
        extra = '; %d models placed by morph (%s)' % (morph_placed, mdir)
        if morph_motion == 'rig':
            rig_vmd = os.path.join(mdir, '00_scene_rig.vmd')
            nrig = write_rig_vmd(rig_vmd, 'scene', inst_rig, sorted(rig_morphs))
            vmd_rows.insert(0, ('scene', '* (%d rig morphs)' % nrig, os.path.basename(rig_vmd)))
            extra += '; rig motion %s (%d morph keys)' % (rig_vmd, nrig)
        with open(os.path.splitext(out_pmm)[0] + '_motion.csv', 'w', encoding='utf-8-sig', newline='') as fp:
            wr = csv.writer(fp)
            wr.writerow(['model', 'morph', 'vmd'])
            wr.writerows(vmd_rows)
    print('%s: %d models placed (%d stage), %d bytes -> %s%s%s%s' % (
        os.path.basename(scene_path), len(instances), sum(1 for i in instances if i['path'].split('\\')[-1] in
        ('sky.pmx', 'sun.pmx', 'map.pmx', 'sea.pmx', 'seaindirect.pmx')), size, out_pmm,
        '; %d placements over the %d-model limit skipped' % (skipped, max_models) if skipped else '',
        '; %d objects have non-unit scale (not representable on bones)' % nonunit if nonunit else '', extra))
    return instances


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('scene'); ap.add_argument('package'); ap.add_argument('pmm')
    ap.add_argument('--root', help='Windows folder of the package, for absolute model paths')
    ap.add_argument('--scale', type=float, default=0.125)
    ap.add_argument('--no-stage', action='store_true'); ap.add_argument('--with-rig', action='store_true')
    ap.add_argument('--max-models', type=int, default=255)
    ap.add_argument('--morph-motion', nargs='?', const='rig', choices=('rig', 'model'), default=False,
                    metavar='TARGET',
                    help='place models through morph weights instead of bone poses: TARGET=rig (default) also writes '
                         'one VMD for the whole rig (all transform morphs), TARGET=model keys a morph on the placed '
                         'models themselves; either way one .vmd per model is written beside the .pmm')
    a = ap.parse_args()
    build(a.scene, a.package, a.pmm, a.root, a.scale, not a.no_stage, a.with_rig, a.max_models, a.morph_motion)
