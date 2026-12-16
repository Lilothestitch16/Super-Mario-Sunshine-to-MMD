"""scene2morph: Super Mario Sunshine scene.bin -> PMX whose placements are MORPHS, plus a VMD that applies them.

Every placed object gets a bone at the origin, a small arrow-shaped marker mesh on that bone, and three morphs:
  T###_<desc>  Translation  bone morph: moves the bone to the object's position
  R###_<desc>  Rotation     bone morph: rotates it by the object's rotation
  S###_<desc>  Scale        vertex morph on the marker: stretches it by the object's scale (PMX bone morphs can't scale)
Weight 1.0 is the game value, 0 is the neutral pose and values in between blend. Same conversion as scene2pmx
(Z mirrored, default scale 0.125, rotation S*R*S).  The VMD keys every morph that differs from neutral to 1.0 at
frame 0, so loading it puts every object where the game does.  Morph names are at most 15 Shift-JIS bytes
because VMD cannot address longer ones; the CSV maps each name to its object.

Not placements and skipped: manager nodes whose payload is text, not a transform (tiny scale).

usage: scene2morph.py scene.bin outdir [--scale 0.125] [--name scene] [--marker 0.5] [--models DIR] [--frame 0]
"""
import os, sys, csv, struct, argparse
import numpy as np
import scene2pmx
from bmd2mmd import write_pmx
from bck2vmd import mat_to_quat, sjis

S = np.diag([1.0, 1.0, -1.0])
FACES = [(sx, sy, sz) for sx in (0, 1) for sy in (2, 3) for sz in (4, 5)]   # one triangle per octant


def is_placement(r):
    return min(abs(x) for x in r['scale']) > 1e-3


def short(prefix, i, desc, limit=15):
    """prefix + 3-digit index + as much of the description as fits in `limit` Shift-JIS bytes"""
    out = '%s%03d' % (prefix, i)
    for ch in '_' + desc:
        try:
            if len((out + ch).encode('shift_jis')) > limit:
                break
        except UnicodeEncodeError:
            continue
        out += ch
    return out.rstrip('_')


def marker(size):
    """+X -X +Y -Y +Z -Z tips; the long +Y tip shows the object's up/rotation"""
    return np.array([[size, 0, 0], [-size, 0, 0], [0, 2 * size, 0], [0, -size, 0], [0, 0, size], [0, 0, -size]], float)


def build(rows, scale, size):
    base = marker(size)
    bones = [dict(name='センター', name_en='center', pos=np.zeros(3), parent=-1)]
    pos, bone, faces, morphs, info = [], [], [], [], []
    for i, r in enumerate(rows, 1):
        bi = len(bones)
        bones.append(dict(name=r['bone'], name_en=r['type'], pos=np.zeros(3), parent=0))
        v0 = len(pos); pos += list(base); bone += [bi] * 6
        for f in FACES:
            faces += [v0 + k for k in f]
        t = S @ np.asarray(r['pos'], float) * scale
        R = S @ scene2pmx.rot_matrix(r['rot']) @ S
        q = mat_to_quat(R)
        s = np.asarray(r['scale'], float)
        names = [short(p, i, r['desc']) for p in 'TRS']
        en = '%s %03d %s'
        morphs.append(dict(name=names[0], name_en=en % ('Translation', i, r['type']), type=2,
                           offsets=[(bi, tuple(t), (0, 0, 0, 1))]))
        morphs.append(dict(name=names[1], name_en=en % ('Rotation', i, r['type']), type=2,
                           offsets=[(bi, (0, 0, 0), tuple(q))]))
        morphs.append(dict(name=names[2], name_en=en % ('Scale', i, r['type']), type=1,
                           offsets=[(v0 + k, tuple((s - 1) * base[k])) for k in range(6) if np.any(s != 1)]))
        info.append(dict(index=i, bone=r['bone'], type=r['type'], desc=r['desc'], names=names,
                         active=[bool(np.any(np.abs(t) > 1e-9)), bool(abs(q[3]) < 1 - 1e-9), bool(np.any(np.abs(s - 1) > 1e-9))]))
    pos = np.array(pos); n = len(pos)
    nrm = pos / np.linalg.norm(pos, axis=1)[:, None]
    V = dict(pos=pos, nrm=nrm, uv=np.zeros((n, 2)), add=[np.ones((n, 4)) for _ in range(4)], bone=np.array(bone))   # package-wide 4 AddUV layout
    mat = dict(name='marker', name_en='marker', diffuse=(0.95, 0.55, 0.1, 1), ambient=(0.5, 0.3, 0.05), flags=0x01,
               tex=-1, memo='arrow marker per object: carries the Scale morph', nidx=len(faces))
    for bo in bones:
        bo.setdefault('name_en', bo['name'])
    return dict(name='', comment='', verts=V, n_adduv=4, faces=np.array(faces), materials=[mat], bones=bones,
                textures=[], morphs=morphs, frames=[('Objects', 'Objects', list(range(1, len(bones))))]), info


# ---------------------------------------------------------------- read-back check
def read_pmx(path):
    """rest vertices, their bones and the morphs, straight from the written file"""
    d = open(path, 'rb').read()
    nadd, vs, ts, bs = d[10], d[11], d[12], d[14]          # globals: enc, add-UVs, vertex/texture/material/bone/morph sizes
    o = 17

    def ri(sz, o):
        return int.from_bytes(d[o:o + sz], 'little', signed=True), o + sz

    def rs(o):
        n, = struct.unpack_from('<i', d, o)
        return d[o + 4:o + 4 + n].decode('utf-16-le'), o + 4 + n

    def count(o):
        return struct.unpack_from('<i', d, o)[0], o + 4
    for _ in range(4):
        _, o = rs(o)
    n, o = count(o)
    pos = np.empty((n, 3)); vb = np.empty(n, int)
    for k in range(n):
        pos[k] = struct.unpack_from('<3f', d, o); o += 32 + 16 * nadd
        assert d[o] == 0, 'expected BDEF1 vertices'
        vb[k], o = ri(bs, o + 1); o += 4                    # bone, edge scale
    nf, o = count(o); o += nf * vs
    nt, o = count(o)
    for _ in range(nt):
        _, o = rs(o)
    nm, o = count(o)
    for _ in range(nm):
        _, o = rs(o); _, o = rs(o)
        o += 16 + 12 + 4 + 12 + 1 + 16 + 4 + ts + ts + 1    # colours, flags, edge, textures, sphere mode
        o += 1 + (1 if d[o] else ts)                        # toon
        _, o = rs(o); o += 4
    nb, o = count(o)
    for _ in range(nb):
        _, o = rs(o); _, o = rs(o); o += 12; _, o = ri(bs, o); o += 4
        fl, = struct.unpack_from('<H', d, o); o += 2
        assert fl & 0x2F01 == 0, 'unexpected bone flags'
        o += 12                                             # tail offset
    nmo, o = count(o)
    morphs = {}
    for _ in range(nmo):
        name, o = rs(o); _, o = rs(o)
        typ = d[o + 1]; o += 2
        cnt, o = count(o); offs = []
        for _ in range(cnt):
            if typ == 1:
                vi = int.from_bytes(d[o:o + vs], 'little'); o += vs
                offs.append((vi, struct.unpack_from('<3f', d, o))); o += 12
            else:
                bi, o = ri(bs, o)
                offs.append((bi, struct.unpack_from('<3f', d, o), struct.unpack_from('<4f', d, o + 12))); o += 28
        morphs[name] = (typ, offs)
    return pos, vb, morphs


def read_vmd(path):
    d = open(path, 'rb').read()
    nb, = struct.unpack_from('<I', d, 50); assert nb == 0
    n, = struct.unpack_from('<I', d, 54); keys = {}
    for k in range(n):
        raw = d[58 + 23 * k:58 + 23 * k + 15].split(b'\0')[0].decode('shift_jis')
        fr, w = struct.unpack_from('<If', d, 58 + 23 * k + 15)
        keys[raw] = (fr, w)
    return keys


def slerp0(q, w):
    """identity -> q (xyzw) by weight w"""
    q = np.asarray(q, float)
    if q[3] < 0: q = -q
    ang = 2 * np.arccos(min(1.0, q[3])); ax = q[:3] / (np.linalg.norm(q[:3]) or 1)
    return np.r_[ax * np.sin(ang * w / 2), np.cos(ang * w / 2)]


def qmat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def check(pmx, vmd, rows, scale):
    """apply the VMD's morph weights to the written PMX the way MMD does, compare with the game transform"""
    pos, vb, morphs = read_pmx(pmx)
    keys = read_vmd(vmd)
    nb = int(vb.max()) + 1
    t = np.zeros((nb, 3)); q = np.tile([0, 0, 0, 1.0], (nb, 1)); dv = np.zeros_like(pos)
    for name, (typ, offs) in morphs.items():
        w = keys.get(name, (0, 0.0))[1]
        if not w:
            continue
        for off in offs:
            if typ == 1:
                dv[off[0]] += w * np.array(off[1])
            else:
                t[off[0]] += w * np.array(off[1])
                a, b = slerp0(off[2], w), q[off[0]]
                q[off[0]] = [a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
                             a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]]
    got = np.array([qmat(q[b]) @ (p + d) + t[b] for p, d, b in zip(pos, dv, vb)])
    worst = 0.0
    for i, r in enumerate(rows, 1):
        # the game's own way: local game-unit vertex -> scale -> rotate -> translate, then convert to MMD
        Rg, sg, pg = scene2pmx.rot_matrix(r['rot']), np.asarray(r['scale'], float), np.asarray(r['pos'], float)
        for v in np.flatnonzero(vb == i):
            local = S @ pos[v] / scale
            world = Rg @ (sg * local) + pg
            worst = max(worst, float(np.abs(S @ world * scale - got[v]).max()))
    return worst


def convert(path, outdir, scale=0.125, name='scene', marker_size=0.5, models_dir=None, frame=0):
    rows, _ = scene2pmx.convert(path, outdir, scale, name, models_dir)        # also writes the bone rig + CSV/JSON
    skipped = [r for r in rows if not is_placement(r)]
    rows = [r for r in rows if is_placement(r)]
    mname = name + '_morph'
    model, info = build(rows, scale, marker_size)
    model['name'] = mname
    model['comment'] = ('Placements from %s as morphs (%d objects). T### = translation, R### = rotation, S### = scale; '
                        'weight 1 = game value. Load %s.vmd to place everything.' % (os.path.basename(path), len(rows), mname))
    pmx_path = os.path.join(outdir, mname + '.pmx'); vmd_path = os.path.join(outdir, mname + '.vmd')
    write_pmx(pmx_path, model)
    keys = [nm for i in info for nm, on in zip(i['names'], i['active']) if on]
    with open(vmd_path, 'wb') as fp:
        fp.write(sjis('Vocaloid Motion Data 0002', 30)); fp.write(sjis(mname, 20))
        fp.write(struct.pack('<I', 0)); fp.write(struct.pack('<I', len(keys)))
        for nm in keys:
            fp.write(sjis(nm, 15)); fp.write(struct.pack('<If', frame, 1.0))
        fp.write(struct.pack('<III', 0, 0, 0))
    with open(os.path.join(outdir, mname + '_map.csv'), 'w', encoding='utf-8-sig', newline='') as fp:
        wr = csv.writer(fp)
        wr.writerow(['index', 'bone', 'type', 'desc', 'translation_morph', 'rotation_morph', 'scale_morph',
                     'translation_keyed', 'rotation_keyed', 'scale_keyed'])
        for i in info:
            wr.writerow([i['index'], i['bone'], i['type'], i['desc'], *i['names'], *i['active']])
    err = check(pmx_path, vmd_path, rows, scale)
    print('%s: %d objects -> %d morphs (T/R/S), %d keyed in %s; read-back max error %.1e%s' % (
        os.path.basename(path), len(rows), len(model['morphs']), len(keys), vmd_path, err,
        '' if err < 1e-4 else '  MISMATCH'))
    if skipped:
        print('  skipped %d non-placement nodes: %s' % (len(skipped), ', '.join(sorted({r['type'] for r in skipped}))))
    return err


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('scene'); ap.add_argument('outdir')
    ap.add_argument('--scale', type=float, default=0.125)
    ap.add_argument('--name', default='scene')
    ap.add_argument('--marker', type=float, default=0.5, help='marker size in MMD units (carries the Scale morph)')
    ap.add_argument('--models', help='folder of converted models, to link objects to their PMX (as scene2pmx)')
    ap.add_argument('--frame', type=int, default=0, help='VMD frame the placement keys go on')
    a = ap.parse_args()
    sys.exit(1 if convert(a.scene, a.outdir, a.scale, a.name, a.marker, a.models, a.frame) >= 1e-4 else 0)
