"""scene2pmx: Super Mario Sunshine scene.bin -> PMX "placement rig".

Every placed object in the JDrama scene tree becomes a bone at its position
(same coordinate conversion as bmd2mmd: Z mirrored, default scale 0.125), with
its rotation stored as the bone's local axes and its tail pointing along the
object's local +Y.  Groups become parent bones, so the tree is preserved and
each IdxGroup gets its own display frame.  Mario spawn points and lights are
included.  A CSV/JSON sidecar lists type, description, model name, position,
rotation (degrees) and scale for every object, plus which converted model
folder (if any) the object uses.

With --transform-morphs the rig gets one vertex morph per placed object (named after
its bone) on a dedicated helper vertex, so an object's placement can also be carried
by a morph weight instead of a bone: position, rotation and scale at once (see
scene_transform_morphs.csv).  Lights get none: they have no payload placement, and a
rig without morphs would otherwise get one all-zero morph.

usage: scene2pmx.py scene.bin outdir [--scale 0.125] [--name scene] [--models DIR]
                      [--transform-morphs]
"""
import os, sys, math, json, csv, struct, argparse
import numpy as np
import sms_scene
from bmd2mmd import write_pmx

S = np.diag([1.0, 1.0, -1.0])
TYPE_LINKS = {'effectpinnafunsui': 'ms_pinna_funsui'}   # objects without a model name -> converted asset
ALIASES = {'woodbox': 'kibako', 'belldolpictv': 'belldolpic', 'belldolpicpolice': 'belldolpic',
           'billboard_sun': 'billboardsun', 'chipshine': 'chip_shine_model1'}


def lstr(p, o):
    n, = struct.unpack_from('>H', p, o)
    return p[o + 2:o + 2 + n].decode('shift_jis', 'replace'), o + 2 + n


def clean(s):
    """Character names are null-padded, so drop the padding and anything non-printable."""
    return ''.join(c for c in s if c.isprintable()).strip()


def plausible(f):
    return (all(math.isfinite(x) for x in f) and all(abs(x) < 1e6 for x in f[:3])
            and all(abs(x) <= 720 for x in f[3:6]) and all(0 < abs(x) < 1000 for x in f[6:9]))


def placement(n):
    """pos/rot/scale + character & model names for TActor-style payloads."""
    p = n['payload']
    if len(p) < 38:
        return None
    f = struct.unpack_from('>9f', p, 0)
    if not plausible(f):
        return None
    try:
        char, o = lstr(p, 36)
    except Exception:
        return None
    model = ''
    if o + 6 <= len(p):
        try:
            s, _ = lstr(p, o + 4)
            if s and all(31 < ord(c) < 127 for c in s):
                model = s
        except Exception:
            pass
    return dict(pos=f[:3], rot=f[3:6], scale=f[6:9], character=clean(char.replace(' キャラ', '')), model=model)


def mario_positions(n):
    p = n['payload']; o = 0; out = []
    while o + 2 < len(p):
        try:
            name, o2 = lstr(p, o)
        except Exception:
            break
        if o2 + 36 > len(p):
            break
        f = struct.unpack_from('>9f', p, o2)
        if not plausible(f):
            break
        out.append(dict(name=name, pos=f[:3], rot=f[3:6], scale=f[6:9])); o = o2 + 36
    return out


def rot_matrix(deg):
    rx, ry, rz = [math.radians(a) for a in deg]
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def transform_rotation(rot_deg):
    """The placement's rotation in MMD space, as the bone stores it (Z mirrored)."""
    return S @ rot_matrix(rot_deg) @ S


def transform_morph_delta(pos, rot_deg, scl, scale):
    """Vertex-morph offset that carries a placement's position, rotation and scale.

    A bone can hold a placement's position and rotation but not its non-uniform scale
    (flags are 1x8x2 and similar), so the same placement is also written as a vertex
    morph: the offset is the object's translation in MMD space (S*p*scale), and the
    morph's rest shape is the object's contents in its local axes, scaled by scl.  A
    vertex at rest u therefore ends at S*p*scale + R*scl*u with the morph at weight 1,
    and at the rig origin at weight 0.  The rig itself uses the bone pose, so nothing
    in the scene moves while the weights are 0.

    Returns (translation, R) with R = S*rot(rot_deg)*S in MMD space; scl is written
    beside the morph, for the object's own model to be scaled by.
    """
    return S @ np.asarray(pos, float) * scale, transform_rotation(rot_deg)


def convert(path, outdir, scale=0.125, name='scene', models_dir=None, transform_morphs=False):
    root = sms_scene.load(path)
    os.makedirs(outdir, exist_ok=True)
    known_models = {}
    if models_dir and os.path.isdir(models_dir):
        for root_, dirs, files in os.walk(models_dir):
            for fn in files:
                if fn.endswith('.pmx'):
                    rel = os.path.relpath(os.path.join(root_, fn), models_dir).replace(os.sep, '/')
                    known_models.setdefault(fn[:-4].lower(), rel)
        # scene model names that differ from the converted file names
        for alias, target in ALIASES.items():
            if target in known_models:
                known_models.setdefault(alias, known_models[target])

    bones = [dict(name='センター', name_en='center', pos=np.zeros(3), parent=-1)]
    used = {'センター': 1}
    rows = []
    frames = {}
    morphs, morph_verts, morph_rows = [], [], {}

    def uniq(s):
        s = s or 'obj'
        if s in used:
            used[s] += 1; s = '%s_%d' % (s, used[s])
        else:
            used[s] = 1
        return s

    def add_bone(label, en, pos_game, rot_deg, parent, frame, scl_game=None, morph=True):
        pos = S @ np.asarray(pos_game, float) * scale
        R = S @ rot_matrix(rot_deg) @ S
        bi = len(bones)
        bones.append(dict(name=uniq(label), name_en=en, pos=pos, parent=parent,
                          tail=tuple(R @ np.array([0, 2.0, 0])),
                          local_axis=(tuple(R[:, 0]), tuple(R[:, 2]))))
        frames.setdefault(frame, []).append(bi)
        if transform_morphs and morph and scl_game is not None:
            # one vertex morph per placement: the whole pos/rot/scale of the object
            add_morph(bones[bi]['name'], pos_game, rot_deg, scl_game, bi)
        return bi

    def add_morph(bname, pos_game, rot_deg, scl, bi):
        """Vertex morph "<bone>" that carries one object's position, rotation and scale.

        The morph owns a helper vertex of its own, skinned to the object's bone, so the
        morphs are independent and none of them moves the rig.  Its offset is the
        object's translation in MMD space; the rotation and the non-uniform scale are
        recorded beside the rig in <name>_transform_morphs.csv/.json, which is what a
        user applies to the object's own model (a PMX vertex morph has no rest shape to
        rotate or scale, and a bone cannot hold a non-uniform scale).
        """
        t, R = transform_morph_delta(pos_game, rot_deg, scl, scale)
        vi = len(morph_verts)
        morph_verts.append((t, bi))
        morphs.append(dict(type=1, panel=4, name=bname, name_en=bname, offsets=[(vi, tuple(t))]))
        r4 = lambda v: [round(float(x), 4) + 0.0 for x in v]      # + 0.0 turns -0.0 into 0.0
        morph_rows[bname] = dict(pos=r4(t), rot=r4(R.ravel()), scale=r4(scl))

    def visit(n, parent, frame, path_desc):
        if n['children']:
            bi = len(bones)
            bones.append(dict(name=uniq(n['desc'] or n['type']), name_en=n['type'],
                              pos=np.zeros(3) if parent < 0 else bones[parent]['pos'], parent=parent))
            fr = n['desc'] if n['type'] == 'IdxGroup' else frame
            frames.setdefault(fr, []).append(bi)
            for c in n['children']:
                visit(c, bi, fr, path_desc + [n['desc']])
            return
        if n['type'] == 'MarioPositionObj':
            for e in mario_positions(n):
                bi = add_bone(e['name'], 'MarioPos', e['pos'], e['rot'], parent, frame, e['scale'])
                rows.append(dict(bone=bones[bi]['name'], type='MarioPosition', desc=e['name'], character='', model='',
                                 group='/'.join(path_desc), pos=e['pos'], rot=e['rot'], scale=e['scale'], converted_model=''))
            return
        if n['type'] == 'Light' and len(n['payload']) >= 12:
            pos = struct.unpack_from('>3f', n['payload'], 0)
            bi = add_bone(n['desc'], 'Light', pos, (0, 0, 0), parent, frame, morph=False)
            rows.append(dict(bone=bones[bi]['name'], type='Light', desc=n['desc'], character='', model='',
                             group='/'.join(path_desc), pos=pos, rot=(0, 0, 0), scale=(1, 1, 1), converted_model=''))
            return
        pl = placement(n)
        if pl is None:
            return
        bi = add_bone(n['desc'], n['type'], pl['pos'], pl['rot'], parent, frame, pl['scale'])
        conv = known_models.get(pl['model'].lower(), '') if pl['model'] else ''
        if not conv and n['type'].lower() in TYPE_LINKS:
            conv = known_models.get(TYPE_LINKS[n['type'].lower()], '')
        rows.append(dict(bone=bones[bi]['name'], type=n['type'], desc=n['desc'], character=pl['character'],
                         model=pl['model'], group='/'.join(path_desc), pos=pl['pos'], rot=pl['rot'],
                         scale=pl['scale'], converted_model=conv))

    visit(root, 0, 'その他', [])

    # PMX needs geometry to load reliably: one invisible triangle on the centre bone
    mv = [v for v, _ in morph_verts]     # one helper vertex per transform morph
    V = dict(pos=np.array([[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0]] + mv, float),
             nrm=np.tile([0, 0, -1.0], (3 + len(mv), 1)), uv=np.zeros((3 + len(mv), 2)),
             add=[np.ones((3 + len(mv), 4)) for _ in range(4)],
             bone=np.array([0, 0, 0] + [b_ for _, b_ in morph_verts], int))
    mat = dict(name='dummy', name_en='dummy', diffuse=(1, 1, 1, 0), ambient=(0, 0, 0), flags=0, tex=-1,
               memo='invisible placeholder so the bone-only rig loads', nidx=3)
    for bo in bones:
        bo.setdefault('name_en', bo['name'])
    fr_list = [(k, k, v) for k, v in frames.items() if v]
    model = dict(name=name, comment='Object placements from %s (%d objects). Bones = positions; local axes = rotation.' % (
        os.path.basename(path), len(rows)) + (' %d transform morphs carry position, rotation and scale.' % len(morphs) if morphs else ''),
        verts=V, n_adduv=4, faces=np.array([0, 1, 2]), materials=[mat],
        bones=bones, textures=[], frames=fr_list, morphs=morphs)
    # write_pmx uses bone['name'] for both names; patch English names in
    pmx_path = os.path.join(outdir, name + '.pmx')
    write_pmx(pmx_path, model)

    def ser(r):
        return {**r, 'pos': [round(x, 3) for x in r['pos']], 'rot': [round(x, 3) for x in r['rot']],
                'scale': [round(x, 4) for x in r['scale']]}
    json.dump([ser(r) for r in rows], open(os.path.join(outdir, name + '_objects.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    with open(os.path.join(outdir, name + '_objects.csv'), 'w', encoding='utf-8-sig', newline='') as fp:
        wr = csv.writer(fp)
        wr.writerow(['bone', 'type', 'desc', 'character', 'model', 'converted_model', 'group',
                     'x', 'y', 'z', 'rot_x', 'rot_y', 'rot_z', 'scale_x', 'scale_y', 'scale_z',
                     'mmd_x', 'mmd_y', 'mmd_z'])
        for r in rows:
            m = S @ np.asarray(r['pos']) * scale
            wr.writerow([r['bone'], r['type'], r['desc'], r['character'], r['model'], r['converted_model'], r['group'],
                         *[round(x, 3) for x in r['pos']], *[round(x, 3) for x in r['rot']],
                         *[round(x, 4) for x in r['scale']], *[round(x, 3) for x in m]])
    if morphs:
        json.dump(morph_rows, open(os.path.join(outdir, name + '_transform_morphs.json'), 'w', encoding='utf-8'),
                  ensure_ascii=False, indent=1)
        with open(os.path.join(outdir, name + '_transform_morphs.csv'), 'w', encoding='utf-8-sig', newline='') as fp:
            wr = csv.writer(fp)
            wr.writerow(['morph', 'mmd_x', 'mmd_y', 'mmd_z', 'scale_x', 'scale_y', 'scale_z'] +
                        ['rot_r%d%d' % (r, c) for r in range(3) for c in range(3)])
            for bn, d in morph_rows.items():
                wr.writerow([bn, *d['pos'], *d['scale'], *d['rot']])
    print('%s: %d objects -> %d bones, %d display frames, %d transform morphs -> %s' % (
        os.path.basename(path), len(rows), len(bones), len(fr_list), len(morphs), pmx_path))
    return rows, bones


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('scene'); ap.add_argument('outdir')
    ap.add_argument('--scale', type=float, default=0.125)
    ap.add_argument('--name', default='scene')
    ap.add_argument('--models', help='folder of converted models, to link objects to their PMX')
    ap.add_argument('--transform-morphs', action='store_true',
                    help='also write one vertex morph per object (named after its bone) carrying its position, '
                         'rotation and scale, so a placement can be driven by a morph weight')
    a = ap.parse_args()
    convert(a.scene, a.outdir, a.scale, a.name, a.models, a.transform_morphs)
