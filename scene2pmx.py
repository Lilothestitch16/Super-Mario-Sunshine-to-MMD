"""scene2pmx: Super Mario Sunshine scene.bin -> PMX "placement rig".

Every placed object in the JDrama scene tree becomes a bone at its position
(same coordinate conversion as bmd2mmd: Z mirrored, default scale 0.125), with
its rotation stored as the bone's local axes and its tail pointing along the
object's local +Y.  Groups become parent bones, so the tree is preserved and
each IdxGroup gets its own display frame.  Mario spawn points and lights are
included.  Coins, water-hit coins, lights, Shine Sprites and the Ambient Group are left out by default (see EXCLUDE / --exclude).  A CSV/JSON sidecar lists type, description, model name, position,
rotation (degrees) and scale for every object, plus which converted model
folder (if any) the object uses.

usage: scene2pmx.py scene.bin outdir [--scale 0.125] [--name scene] [--models DIR] [--exclude coins,lights,shines,ambient,watercoins|none]
"""
import os, re, sys, math, json, csv, struct, argparse
import numpy as np
import sms_scene
from bmd2mmd import write_pmx

S = np.diag([1.0, 1.0, -1.0])
TYPE_LINKS = {'effectpinnafunsui': 'ms_pinna_funsui',   # objects without a model name -> converted asset
              'effectbiancofunsui': 'ms_bia_funsui'}   # (TEffectPinnaFunsui / TEffectBiancoFunsui particle effects)
ALIASES = {'woodbox': 'kibako', 'belldolpictv': 'belldolpic', 'belldolpicpolice': 'belldolpic',
           'billboard_sun': 'billboardsun', 'chipshine': 'chip_shine_model1'}


# Object categories that can be left out of the rig (and of scene2morph's morph files), by scene.bin object type.
EXCLUDE_TYPES = {
    'coins': {'Coin', 'CoinBlue', 'CoinRed'},     # yellow (incl. invisible_coin), blue and red coins
    'lights': {'Light'},                           # the Light Group's light positions
    'shines': {'Shine'},                           # Shine Sprites (not MonumentShine / the ChipShine picture)
    'ambient': {'AmbAry', 'AmbColor'},             # the Ambient Group (AmbAry) and its ambient colours: no transform
    'watercoins': {'WaterHitHideObj'},             # 水ヒットコイン: hidden spots that drop a coin when sprayed
}
DEFAULT_EXCLUDE = ('coins', 'lights', 'shines', 'ambient', 'watercoins')


def flag_variant(tex, sy, sz):
    """name of the flags2pmx PMX for a MapObjFlag of this texture and scale: flagwhite_8x2, flagredsun_4p3x7.
    The game builds each flag's cloth grid from its scale (TMapObjFlag::init), so every size is its own model."""
    f = lambda v: ('%g' % v).replace('.', 'p').replace('-', 'm')
    return '%s_%sx%s' % (tex.lower(), f(float(sy)), f(float(sz)))


def flag_placed_name(desc):
    """flags2pmx's per-placement PMX name: "flagWhite 0" -> flagwhite_0"""
    return re.sub(r'[^0-9a-z]+', '_', desc.lower()).strip('_')


def effect_of(typ, model=None):
    """the .jpa a placed object plays: TYPE_LINKS, or TMapObjWaterSpray's by its model name
    ("WaterSprayCylinder" -> ms_shib_cyl1, otherwise ms_shib_cub1)"""
    if (typ or '').lower() == 'mapobjwaterspray':
        return 'ms_shib_cyl1' if (model or '') == 'WaterSprayCylinder' else 'ms_shib_cub1'
    return TYPE_LINKS.get((typ or '').lower())


def effect_placed_name(typ, desc, fallback=0, model=None):
    """jpaplace's per-placement effect name: EffectPinnaFunsui "ピンナ噴水エフェクト 1" -> ms_pinna_funsui_1"""
    eff = effect_of(typ, model)
    if not eff:
        return None
    m = re.search(r'(\d+)\s*$', desc or '')
    return '%s_%s' % (eff, m.group(1) if m else fallback)


def placement_in_model(row):
    """True when the row's converted model already has the placement's position, rotation and scale built in
    (flags2pmx's placed flags, jpaplace's placed effects): the PMM then loads it at the origin"""
    cm = row.get('converted_model') or ''
    stem = os.path.splitext(os.path.basename(cm))[0]
    if row.get('type') == 'MapObjFlag':
        return bool(cm) and stem == flag_placed_name(row.get('desc') or '')
    return bool(cm) and stem == effect_placed_name(row.get('type'), row.get('desc'), model=row.get('model'))


def scale_in_model(row):
    """True when the row's converted model already has the placement's scale built in (flags2pmx flags)"""
    cm = row.get('converted_model') or ''
    return row.get('type') == 'MapObjFlag' and bool(cm) and \
        os.path.basename(os.path.dirname(cm)) == flag_variant(row['model'], row['scale'][1], row['scale'][2])


def parse_exclude(txt):
    """'coins,lights' / 'none' / 'all' -> tuple of category names"""
    txt = (txt or '').strip().lower()
    if txt in ('', 'none'):
        return ()
    if txt == 'all':
        return tuple(EXCLUDE_TYPES)
    cats = tuple(c.strip() for c in txt.split(',') if c.strip())
    bad = [c for c in cats if c not in EXCLUDE_TYPES]
    if bad:
        raise SystemExit('--exclude: unknown categor%s %s (choose from %s, or none/all)' % (
            'y' if len(bad) == 1 else 'ies', ', '.join(bad), ', '.join(EXCLUDE_TYPES)))
    return cats


def lstr(p, o):
    n, = struct.unpack_from('>H', p, o)
    return p[o + 2:o + 2 + n].decode('shift_jis', 'replace').replace('\0', ''), o + 2 + n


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
    return dict(pos=f[:3], rot=f[3:6], scale=f[6:9], character=char.replace(' キャラ', '').strip(), model=model)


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


def convert(path, outdir, scale=0.125, name='scene', models_dir=None, exclude=DEFAULT_EXCLUDE):
    """exclude: categories of EXCLUDE_TYPES to leave out (default coins, lights, Shine Sprites; () keeps everything).
    Groups that only held excluded objects are dropped too."""
    root = sms_scene.load(path)
    skip_types = set().union(*(EXCLUDE_TYPES[c] for c in exclude)) if exclude else set()
    excluded = {}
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

    def uniq(s):
        s = s or 'obj'
        if s in used:
            used[s] += 1; s = '%s_%d' % (s, used[s])
        else:
            used[s] = 1
        return s

    def add_bone(label, en, pos_game, rot_deg, parent, frame):
        pos = S @ np.asarray(pos_game, float) * scale
        R = S @ rot_matrix(rot_deg) @ S
        bi = len(bones)
        bones.append(dict(name=uniq(label), name_en=en, pos=pos, parent=parent,
                          tail=tuple(R @ np.array([0, 2.0, 0])),
                          local_axis=(tuple(R[:, 0]), tuple(R[:, 2]))))
        frames.setdefault(frame, []).append(bi)
        return bi

    def visit(n, parent, frame, path_desc):
        if n['type'] in skip_types:              # an excluded group goes with everything in it
            for c, _ in sms_scene.walk(n):
                excluded[c['type']] = excluded.get(c['type'], 0) + 1
            return
        if n['children']:
            bi = len(bones); nrows = len(rows); nexcl = sum(excluded.values()); used0 = dict(used)
            bones.append(dict(name=uniq(n['desc'] or n['type']), name_en=n['type'],
                              pos=np.zeros(3) if parent < 0 else bones[parent]['pos'], parent=parent))
            fr = n['desc'] if n['type'] == 'IdxGroup' else frame
            frames.setdefault(fr, []).append(bi)
            for c in n['children']:
                visit(c, bi, fr, path_desc + [n['desc']])
            if parent >= 0 and len(rows) == nrows and sum(excluded.values()) > nexcl:
                # the group held only excluded objects: drop its bone(s) as well
                del bones[bi:]
                for k in frames:
                    frames[k] = [b for b in frames[k] if b < bi]
                used.clear(); used.update(used0)
            return
        if n['type'] == 'MarioPositionObj':
            for e in mario_positions(n):
                bi = add_bone(e['name'], 'MarioPos', e['pos'], e['rot'], parent, frame)
                rows.append(dict(bone=bones[bi]['name'], type='MarioPosition', desc=e['name'], character='', model='',
                                 group='/'.join(path_desc), pos=e['pos'], rot=e['rot'], scale=e['scale'], converted_model=''))
            return
        if n['type'] == 'Light' and len(n['payload']) >= 12:
            pos = struct.unpack_from('>3f', n['payload'], 0)
            bi = add_bone(n['desc'], 'Light', pos, (0, 0, 0), parent, frame)
            rows.append(dict(bone=bones[bi]['name'], type='Light', desc=n['desc'], character='', model='',
                             group='/'.join(path_desc), pos=pos, rot=(0, 0, 0), scale=(1, 1, 1), converted_model=''))
            return
        pl = placement(n)
        if pl is None:
            return
        bi = add_bone(n['desc'], n['type'], pl['pos'], pl['rot'], parent, frame)
        conv = known_models.get(pl['model'].lower(), '') if pl['model'] else ''
        if n['type'] == 'MapObjFlag' and pl['model']:      # the flag built at this placement (flags2pmx)
            conv = known_models.get(flag_placed_name(n['desc'] or ''),
                                    known_models.get(flag_variant(pl['model'], pl['scale'][1], pl['scale'][2]), conv))
        model = pl['model']
        eff_ = effect_of(n['type'], model)
        if not conv and eff_:     # the effect built at this placement (jpaplace), else the effect itself
            conv = known_models.get(effect_placed_name(n['type'], n['desc'], model=model) or '', known_models.get(eff_, ''))
        rows.append(dict(bone=bones[bi]['name'], type=n['type'], desc=n['desc'], character=pl['character'],
                         model=pl['model'], group='/'.join(path_desc), pos=pl['pos'], rot=pl['rot'],
                         scale=pl['scale'], converted_model=conv))

    visit(root, 0, 'その他', [])

    # PMX needs geometry to load reliably: one invisible triangle on the centre bone
    V = dict(pos=np.array([[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0]]), nrm=np.tile([0, 0, -1.0], (3, 1)),
             uv=np.zeros((3, 2)), add=[], bone=np.zeros(3, int))
    mat = dict(name='dummy', name_en='dummy', diffuse=(1, 1, 1, 0), ambient=(0, 0, 0), flags=0, tex=-1,
               memo='invisible placeholder so the bone-only rig loads', nidx=3)
    for bo in bones:
        bo.setdefault('name_en', bo['name'])
    fr_list = [(k, k, v) for k, v in frames.items() if v]
    model = dict(name=name, comment='Object placements from %s (%d objects). Bones = positions; local axes = rotation.' % (
        os.path.basename(path), len(rows)), verts=V, n_adduv=0, faces=np.array([0, 1, 2]), materials=[mat],
        bones=bones, textures=[], frames=fr_list)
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
    print('%s: %d objects -> %d bones, %d display frames -> %s' % (os.path.basename(path), len(rows), len(bones), len(fr_list), pmx_path))
    if excluded:
        print('  left out %d objects (%s): %s' % (sum(excluded.values()), ', '.join(exclude),
                                                  ', '.join('%d %s' % (v, k) for k, v in sorted(excluded.items()))))
    return rows, bones


def strip_additional_uv(path, out=None):
    """Rewrite a PMX 2.0 without its additional UV channels (header count -> 0, 16 bytes per channel dropped from every
    vertex). Nothing else changes. For scene rigs/markers made before those files stopped carrying the 4 package-wide
    channels, which they never use. Returns how many channels were removed."""
    d = bytearray(open(path, 'rb').read())
    assert d[:4] == b'PMX ' and d[8] == 8, 'not a PMX 2.0 file'
    nadd, bs = d[10], d[14]
    if not nadd:
        return 0
    o = 9 + d[8]
    for _ in range(4):
        o += 4 + struct.unpack_from('<i', d, o)[0]
    nv, = struct.unpack_from('<i', d, o); o += 4
    w = bytearray(d[:o])
    for _ in range(nv):
        w += d[o:o + 32]; o += 32 + 16 * nadd
        t = d[o]; n = {0: bs, 1: 2 * bs + 4, 2: 4 * bs + 16, 3: 2 * bs + 4 + 36, 4: 4 * bs + 16}[t]
        w += d[o:o + 1 + n + 4]; o += 1 + n + 4          # deform, its bones/weights, edge scale
    w += d[o:]
    w[10] = 0
    open(out or path, 'wb').write(w)
    return nadd


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('scene'); ap.add_argument('outdir')
    ap.add_argument('--scale', type=float, default=0.125)
    ap.add_argument('--name', default='scene')
    ap.add_argument('--models', help='folder of converted models, to link objects to their PMX')
    ap.add_argument('--exclude', default=','.join(DEFAULT_EXCLUDE), metavar='CATS',
                    help='object categories to leave out: comma list of %s, or none / all (default: %s)' % (
                        ', '.join(EXCLUDE_TYPES), ','.join(DEFAULT_EXCLUDE)))
    a = ap.parse_args()
    convert(a.scene, a.outdir, a.scale, a.name, a.models, parse_exclude(a.exclude))
