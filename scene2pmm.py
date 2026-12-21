"""scene2pmm: Super Mario Sunshine scene.bin -> MikuMikuDance project (.pmm, "Polygon Movie maker 0002")

Loads every converted PMX that a scene object links to (see scene2pmx --models) plus the stage
models, and places each one with an initial keyframe on its root bone: translation and rotation
from scene.bin (Z mirrored, game cm -> MMD units), pivot-corrected so the object's origin lands
on the placement.  Camera starts on Mario's spawn point; the light uses the game's object sun.

PMM layout written from the public nanoem PMM reader/writer documentation (MPL project).
MMD stores model paths as given: pass --root with the folder this package lives in on the
Windows machine (e.g. --root "C:\\MMD\\UserFile\\SMS") to get absolute paths MMD can open
directly; without it paths are relative to the .pmm.

usage: scene2pmm.py scene.bin package_dir out.pmm [--root WINPATH] [--scale 0.05]
                   [--no-stage] [--with-rig] [--max-models 255]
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


def build(scene_path, pkg, out_pmm, root=None, scale=0.05, stage=True, with_rig=False, max_models=255):
    rows, _ = scene2pmx.convert(scene_path, '/tmp/_scene2pmm_rig', scale, 'scene', pkg, exclude=())   # the project keeps every model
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
    def add(rel, label, label_en, pos=(0, 0, 0), rot=(0, 0, 0), scl=(1, 1, 1)):
        inf = info(rel)
        R = S @ scene2pmx.rot_matrix(rot) @ S
        T = S @ np.asarray(pos, float) * scale
        p0 = inf['bones'][0][1] if inf['bones'] else np.zeros(3)
        t = T + R @ p0 - p0                   # bone 0 rotates about its rest position
        pose = {0: (tuple(t), tuple(quat_from_matrix(R)))}
        instances.append(dict(name=label, name_en=label_en, path=model_path(rel), info=inf, bone_pose=pose,
                              draw_order=len(instances), scale=scl))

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
        at = 1 if instances and instances[0]['name'] == 'sky' else 0
        instances.insert(at, dict(name='sun', name_en='SunModel', path=model_path('sun/sun.pmx'), info=inst_sun,
                                  bone_pose={}, draw_order=0, scale=(1, 1, 1)))
        # the game's sun model (sun2pmx --sun-dir) is drawn with the sky, behind the stage
        if os.path.exists(os.path.join(pkg, 'sun/sun_model/sun_model.pmx')):
            instances.insert(at + 1, dict(name='sun model', name_en='TSunModel', path=model_path('sun/sun_model/sun_model.pmx'),
                                          info=info('sun/sun_model/sun_model.pmx'), bone_pose={}, draw_order=0, scale=(1, 1, 1)))
        for k, inst in enumerate(instances):
            inst['draw_order'] = k
    if with_rig and os.path.exists(os.path.join(pkg, 'scene/scene.pmx')):
        add('scene/scene.pmx', 'scene', 'scene')
    skipped = 0
    for r in rows:
        if not r['converted_model']:
            continue
        if len(instances) >= max_models:
            skipped += 1; continue
        if scene2pmx.placement_in_model(r):        # flags2pmx placed flag: position, rotation and scale are in the model
            add(r['converted_model'], r['desc'] or r['type'], r['type'], (0, 0, 0), (0, 0, 0), (1, 1, 1))
        else:
            add(r['converted_model'], r['desc'] or r['type'], r['type'], r['pos'], r['rot'],
                (1, 1, 1) if scene2pmx.scale_in_model(r) else r['scale'])      # sized flags: scale is in the model
    # the sea sparkle (wave2pmx: additive, no depth write) after the stage; the game's lens glow and flare last
    if stage:
        for rel, nm, en in (('bti_pmx/wave/wave.pmx', 'wave', 'TMapObjWave'),
                            ('sun/sun_glow/sun_glow.pmx', 'sun glow', 'TLensGlow'),
                            ('sun/sun_lensfx/sun_lensfx.pmx', 'lens flare', 'TLensFlare')):
            if os.path.exists(os.path.join(pkg, rel)) and len(instances) < max_models:
                instances.append(dict(name=nm, name_en=en, path=model_path(rel), info=info(rel), bone_pose={},
                                      draw_order=len(instances), scale=(1, 1, 1)))
    # light from the game's object sun (scene.bin), MMD light direction points from the light
    sun = np.array([200000.0, 500000.0, -200000.0]); direction = -sun / np.linalg.norm(sun)
    light = dict(color=(154 / 255,) * 3, direction=tuple(direction))
    mario = next((r for r in rows if r['type'] == 'Mario'), None)
    # camera behind Mario's spawn: 120 game units up, 960 back (6 / 48 MMD units at scale 0.05)
    la = (S @ np.asarray(mario['pos'] if mario else (0, 300, 7400), float) * scale) + np.array([0, 120.0 * scale, 0])
    camera = dict(look_at=tuple(la), distance=-960.0 * scale, angle=(math.radians(10), 0.0, 0.0),
                  position=tuple(la + np.array([0, 0, -960.0 * scale])))
    size = write_pmm(out_pmm, instances, camera, light)
    nonunit = sum(1 for i in instances if any(abs(s - 1) > 1e-3 for s in i['scale']))
    print('%s: %d models placed (%d stage), %d bytes -> %s%s%s' % (
        os.path.basename(scene_path), len(instances), sum(1 for i in instances if i['path'].split('\\')[-1] in
        ('sky.pmx', 'sun.pmx', 'map.pmx', 'sea.pmx', 'seaindirect.pmx')), size, out_pmm,
        '; %d placements over the %d-model limit skipped' % (skipped, max_models) if skipped else '',
        '; %d objects have non-unit scale (not representable on bones)' % nonunit if nonunit else ''))
    return instances


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('scene'); ap.add_argument('package'); ap.add_argument('pmm')
    ap.add_argument('--root', help='Windows folder of the package, for absolute model paths')
    ap.add_argument('--scale', type=float, default=0.05)
    ap.add_argument('--no-stage', action='store_true'); ap.add_argument('--with-rig', action='store_true')
    ap.add_argument('--max-models', type=int, default=255)
    a = ap.parse_args()
    build(a.scene, a.package, a.pmm, a.root, a.scale, not a.no_stage, a.with_rig, a.max_models)
