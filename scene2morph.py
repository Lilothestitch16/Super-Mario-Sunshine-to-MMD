"""scene2morph: Super Mario Sunshine scene.bin -> PMX whose placements are MORPHS, plus a VMD that applies them.

Every placed object gets a bone at the origin, a small arrow-shaped marker mesh on that bone, and up to three morphs
(only the ones that change something; empty or identity morphs are not written):
  T###_<desc>  Translation  bone morph: moves the bone to the object's position
  R###_<desc>  Rotation     bone morph: rotates it by the object's rotation
  S###_<desc>  Scale        vertex morph on the marker: stretches it by the object's scale (PMX bone morphs can't scale)
Weight 1.0 is the game value, 0 is the neutral pose and values in between blend. Same conversion as scene2pmx
(Z mirrored, default scale 0.125, rotation S*R*S).  The VMD keys every morph that differs from neutral to 1.0 at
frame 0, so loading it puts every object where the game does.  Bone and morph names are unique within their
first 15 Shift-JIS bytes (what MMD and VMD address); the CSV maps each name to its object.

Layout: bones are grouped into display frames of FRAME_OBJECTS (50) and the morphs spread over the four facial panels in
blocks of PANEL_OBJECTS (100) objects, so no UI list in MikuMikuDance grows with the scene (one 398-bone frame and 556 morphs
in one panel made the merged file crash MMD on load). Numbers are global, so chunk files and a merged file agree.

Not placements and skipped: manager nodes whose payload is text, not a transform (tiny scale).
Left out by default (as in scene2pmx): coins, water-hit coins, lights, Shine Sprites and the Ambient Group; --exclude none keeps them.

usage: scene2morph.py scene.bin outdir [--scale 0.125] [--name scene] [--marker 0.5] [--models DIR] [--frame 0] [--chunk 50] [--merge]
                      [--exclude coins,lights,shines,ambient,watercoins|none]
       scene2morph.py --merge-only DIR [--name scene]

Merging: --merge also joins the chunk files just written into one <name>_morph.pmx/.vmd (+ <name>_morph_merged_map.csv),
--merge-only DIR does that for chunk files already in DIR. The merge works on the files themselves (no scene.bin needed) and
the result equals a --chunk 0 conversion. One big file may hang MikuMikuDance; the chunk files are left in place.
"""
import os, sys, re, csv, glob, struct, argparse
import numpy as np
import scene2pmx
from bmd2mmd import write_pmx, idx_size
from bck2vmd import mat_to_quat, sjis

S = np.diag([1.0, 1.0, -1.0])
FACES = [(sx, sy, sz) for sx in (0, 1) for sy in (2, 3) for sz in (4, 5)]   # one triangle per octant


FRAME_OBJECTS = 50      # bones per display frame: one 398-bone frame is not something MMD's bone list copes with
PANEL_OBJECTS = 100     # objects per facial-panel group; the 556 morphs used to sit in ONE panel list (see panel_of)


def panel_of(i):
    """Facial panel (1 eyebrow, 2 eye, 3 lip, 4 other) of object i (1-based). Consecutive blocks of PANEL_OBJECTS objects share
    a panel, so one object's T/R/S morphs stay together and no panel list holds more than ~150 morphs."""
    return 1 + ((i - 1) // PANEL_OBJECTS) % 4


def frame_name(i):
    """Display frame of object i: blocks of FRAME_OBJECTS by global number, so chunk files and a merged file agree"""
    g = (i - 1) // FRAME_OBJECTS
    return 'Objects %03d-%03d' % (g * FRAME_OBJECTS + 1, (g + 1) * FRAME_OBJECTS)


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


def build(rows, scale, size, start=1):
    """rows -> model dict. Object numbers run from `start`. A morph is only made where it changes something:
    an empty or identity morph does nothing and is a hazard for MMD."""
    base = marker(size)
    bones = [dict(name='センター', name_en='center', pos=np.zeros(3), parent=-1)]
    pos, bone, faces, morphs, info = [], [], [], [], []
    frames = {}
    for k, r in enumerate(rows):
        i = start + k
        bi = len(bones)
        # MMD addresses bones and morphs by their first 15 Shift-JIS bytes, so every name is short and unique
        bones.append(dict(name=short('B', i, r['desc']), name_en='B%03d %s' % (i, r['type']), pos=np.zeros(3), parent=0))
        frames.setdefault(frame_name(i), []).append(bi)
        pan = panel_of(i)
        v0 = len(pos); pos += list(base); bone += [bi] * 6
        for f in FACES:
            faces += [v0 + j for j in f]
        t = S @ np.asarray(r['pos'], float) * scale
        q = mat_to_quat(S @ scene2pmx.rot_matrix(r['rot']) @ S)
        s = np.asarray(r['scale'], float)
        names = [short(p, i, r['desc']) for p in 'TRS']
        active = [bool(np.any(np.abs(t) > 1e-9)), bool(abs(q[3]) < 1 - 1e-9), bool(np.any(np.abs(s - 1) > 1e-9))]
        en = '%s %03d %s'
        if active[0]:
            morphs.append(dict(name=names[0], name_en=en % ('Translation', i, r['type']), type=2, panel=pan,
                               offsets=[(bi, tuple(t), (0, 0, 0, 1))]))
        if active[1]:
            morphs.append(dict(name=names[1], name_en=en % ('Rotation', i, r['type']), type=2, panel=pan,
                               offsets=[(bi, (0, 0, 0), tuple(q))]))
        if active[2]:
            morphs.append(dict(name=names[2], name_en=en % ('Scale', i, r['type']), type=1, panel=pan,
                               offsets=[(v0 + j, tuple((s - 1) * base[j])) for j in range(6)]))
        info.append(dict(index=i, bone=r['bone'], type=r['type'], desc=r['desc'], names=names, active=active,
                         bone_name=bones[-1]['name']))
    pos = np.array(pos); n = len(pos)
    nrm = pos / np.linalg.norm(pos, axis=1)[:, None]
    V = dict(pos=pos, nrm=nrm, uv=np.zeros((n, 2)), add=[], bone=np.array(bone))   # no additional UVs: the markers use none (see audit)
    mat = dict(name='marker', name_en='marker', diffuse=(0.95, 0.55, 0.1, 1), ambient=(0.5, 0.3, 0.05), flags=0x01,
               tex=-1, memo='arrow marker per object: carries the Scale morph', nidx=len(faces))
    return dict(name='', comment='', verts=V, n_adduv=0, faces=np.array(faces), materials=[mat], bones=bones,
                textures=[], morphs=morphs, frames=[(n, n, items) for n, items in frames.items()]), info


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
    pos, vb, _ = read_pmx(pmx)
    got = placed(pmx, vmd)
    worst = 0.0
    for i, r in enumerate(rows, 1):
        # the game's own way: local game-unit vertex -> scale -> rotate -> translate, then convert to MMD
        Rg, sg, pg = scene2pmx.rot_matrix(r['rot']), np.asarray(r['scale'], float), np.asarray(r['pos'], float)
        for v in np.flatnonzero(vb == i):
            local = S @ pos[v] / scale
            world = Rg @ (sg * local) + pg
            worst = max(worst, float(np.abs(S @ world * scale - got[v]).max()))
    return worst


def audit(path):
    """(additional UV count, vertices, bones, morphs) read from a written PMX's header and tables"""
    d = open(path, 'rb').read()
    nadd = d[10]
    P = _read_part(path)
    return nadd, len(P['verts']), len(P['bones']), len(P['morphs'])


def linked_only(rows):
    """placements that have a converted model (rows from scene2pmx.convert / scene_objects.json): the ones that matter for
    placing the converted stage in MMD. Lights, NPCs, enemies, cameras and managers without a model are dropped."""
    return [r for r in rows if r.get('converted_model')]


DEFAULT_CHUNK = 50      # objects per PMX/VMD pair; one 398-object file (556 morphs) hangs MikuMikuDance on load
# MikuMikuDance keeps PMD's limits: the facial ("表情") display frame count is one byte, so it can list at most 255 morphs.
# Every file that loaded had <= 117 there; the merged files that crashed had 556 and 368. A file over this limit is
# written in compact form (see _compact).
MMD_MORPH_LIMIT = 255


def convert(path, outdir, scale=0.125, name='scene', marker_size=0.5, models_dir=None, frame=0, chunk=DEFAULT_CHUNK,
            only_linked=False, exclude=scene2pmx.DEFAULT_EXCLUDE):
    """chunk = objects per PMX (0 = all in one). exclude = scene2pmx.EXCLUDE_TYPES categories to leave out (default
    coins, water-hit coins, lights, Shine Sprites, Ambient Group; () keeps all). Returns the worst read-back error."""
    rows, _ = scene2pmx.convert(path, outdir, scale, name, models_dir, exclude)   # also writes the bone rig + CSV/JSON
    if only_linked:
        rows = linked_only(rows); name += '_linked'
        if not rows:
            raise SystemExit('no object is linked to a converted model: pass --models with the converted package folder')
    return emit(rows, os.path.basename(path), outdir, scale, name, marker_size, frame, chunk)


def emit(rows, srcname, outdir, scale=0.125, name='scene', marker_size=0.5, frame=0, chunk=DEFAULT_CHUNK):
    """Write the morph PMX/VMD files and the map CSV for already-read placement rows (as scene2pmx.convert returns
    them, or as saved in scene_objects.json). Non-placements are skipped. Returns the worst read-back error."""
    skipped = [r for r in rows if not is_placement(r)]
    rows = [r for r in rows if is_placement(r)]
    if not chunk and len(build(rows, scale, marker_size)[0]['morphs']) > MMD_MORPH_LIMIT:
        # one file with T/R/S morphs would list more morphs than MikuMikuDance can: build it from chunks, compacted
        import tempfile, shutil
        tmp = tempfile.mkdtemp(prefix='scene2morph_')
        try:
            print('  one file would exceed the MMD morph limit (%d): building it from chunks of %d, compacted' % (
                MMD_MORPH_LIMIT, DEFAULT_CHUNK))
            worst = emit(rows, srcname, tmp, scale, name, marker_size, frame, DEFAULT_CHUNK)
            merge(tmp, name, outdir)
            shutil.move(os.path.join(outdir, name + '_morph_merged_map.csv'), os.path.join(outdir, name + '_morph_map.csv'))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        return worst
    parts = [rows[k:k + chunk] for k in range(0, len(rows), chunk)] if chunk else [rows]
    worst, allinfo, total, keyed = 0.0, [], 0, 0
    for n, part in enumerate(parts):
        mname = name + '_morph' + ('_%02d' % (n + 1) if chunk else '')
        model, info = build(part, scale, marker_size, start=len(allinfo) + 1)
        model['name'] = mname
        model['comment'] = ('Placements from %s as morphs (%d objects). T### = translation, R### = rotation, S### = scale; '
                            'weight 1 = game value. Load %s.vmd to place everything.' % (srcname, len(part), mname))
        pmx_path = os.path.join(outdir, mname + '.pmx'); vmd_path = os.path.join(outdir, mname + '.vmd')
        write_pmx(pmx_path, model)
        keys = [m['name'] for m in model['morphs']]
        with open(vmd_path, 'wb') as fp:
            fp.write(sjis('Vocaloid Motion Data 0002', 30)); fp.write(sjis(mname, 20))
            fp.write(struct.pack('<I', 0)); fp.write(struct.pack('<I', len(keys)))
            for nm in keys:
                fp.write(sjis(nm, 15)); fp.write(struct.pack('<If', frame, 1.0))
            fp.write(struct.pack('<III', 0, 0, 0))
        err = check(pmx_path, vmd_path, part, scale)
        worst = max(worst, err); total += len(keys); keyed += len(keys)
        for i in info:
            i['model'] = mname
        allinfo += info
        print('  %s: %d objects, %d morphs (all keyed in %s.vmd), read-back max error %.1e%s' % (
            mname, len(part), len(keys), mname, err, '' if err < 1e-4 else '  MISMATCH'))
    with open(os.path.join(outdir, name + '_morph_map.csv'), 'w', encoding='utf-8-sig', newline='') as fp:
        wr = csv.writer(fp)
        wr.writerow(['index', 'model', 'object', 'type', 'desc', 'bone_name', 'translation_morph', 'rotation_morph', 'scale_morph'])
        for i in allinfo:
            wr.writerow([i['index'], i['model'], i['bone'], i['type'], i['desc'], i['bone_name'],
                         *[nm if on else '' for nm, on in zip(i['names'], i['active'])]])
    print('%s: %d objects -> %d morphs in %d PMX file(s)' % (srcname, len(rows), total, len(parts)))
    if skipped:
        print('  skipped %d non-placement nodes: %s' % (len(skipped), ', '.join(sorted({r['type'] for r in skipped}))))
    return worst


# ======================================================================= merge chunk files back into one
class _Rd:
    def __init__(self, d):
        self.d, self.p = d, 0

    def u(self, fmt):
        v = struct.unpack_from('<' + fmt, self.d, self.p); self.p += struct.calcsize('<' + fmt)
        return v if len(v) > 1 else v[0]

    def raw(self, n):
        r = self.d[self.p:self.p + n]; self.p += n
        return r

    def txt(self):
        return self.raw(self.u('i'))

    def idx(self, size, signed=True):
        return self.u({1: 'b', 2: 'h', 4: 'i'}[size] if signed else {1: 'B', 2: 'H', 4: 'i'}[size])


def _wb(b, size, v, signed=True):
    b += struct.pack('<' + ({1: 'b', 2: 'h', 4: 'i'}[size] if signed else {1: 'B', 2: 'H', 4: 'i'}[size]), v)


def _read_part(path):
    """Read a PMX written by write_pmx (vertex/bone/UV morphs, no rigid bodies or joints) into plain lists."""
    r = _Rd(open(path, 'rb').read())
    assert r.raw(4) == b'PMX ' and abs(r.u('f') - 2.0) < 1e-6 and r.u('B') == 8, path + ': not a PMX 2.0 file'
    enc, nadd, vs, ts, ms, bs, mos, rs = r.u('8B')
    assert enc == 0, path + ': only UTF-16 PMX is supported'
    P = dict(nadd=nadd, rs=rs, head=[r.txt() for _ in range(4)])
    wn = {0: 1, 1: 2, 2: 4, 3: 2, 4: 4}; wx = {0: 0, 1: 4, 2: 16, 3: 40, 4: 52}
    P['verts'] = []
    for _ in range(r.u('i')):
        pre = r.raw(32 + 16 * nadd); t = r.u('B')
        bl = [r.idx(bs) for _ in range(wn[t])]
        P['verts'].append([pre, t, bl, r.raw(wx[t]), r.raw(4)])
    n = r.u('i'); P['faces'] = list(struct.unpack_from('<%d%s' % (n, {1: 'B', 2: 'H', 4: 'i'}[vs]), r.d, r.p))
    r.p += n * vs
    P['tex'] = [r.txt() for _ in range(r.u('i'))]
    P['mats'] = []
    for _ in range(r.u('i')):
        n1, n2 = r.txt(), r.txt(); pre = r.raw(16 + 12 + 4 + 12 + 1 + 16 + 4)
        tex, sph, mode, tf = r.idx(ts), r.idx(ts), r.u('B'), r.u('B')
        toon = r.u('B') if tf else r.idx(ts)
        P['mats'].append([(n1, n2, pre, mode, tf), tex, sph, toon, r.txt(), r.u('i')])
    P['bones'] = []
    for _ in range(r.u('i')):
        b = dict(n=r.txt(), ne=r.txt(), pos=r.raw(12), par=r.idx(bs), lay=r.u('i'), fl=r.u('H'))
        fl = b['fl']; assert not fl & 0x2020, path + ': IK / external-parent bones are not supported'
        b['tail'] = r.idx(bs) if fl & 1 else r.raw(12)
        b['inh'] = (r.idx(bs), r.u('f')) if fl & 0x300 else None
        b['axis'] = r.raw(12) if fl & 0x400 else None
        b['local'] = r.raw(24) if fl & 0x800 else None
        P['bones'].append(b)
    P['morphs'] = []
    for _ in range(r.u('i')):
        n1, n2, pn, ty, c = r.txt(), r.txt(), r.u('B'), r.u('B'), r.u('i')
        if ty == 1: offs = [(r.idx(vs, False), r.raw(12)) for _ in range(c)]
        elif ty == 2: offs = [(r.idx(bs), r.raw(28)) for _ in range(c)]
        elif 3 <= ty <= 7: offs = [(r.idx(vs, False), r.raw(16)) for _ in range(c)]
        else: raise ValueError('%s: morph type %d is not supported' % (path, ty))
        P['morphs'].append([n1, n2, pn, ty, offs])
    P['frames'] = []
    for _ in range(r.u('i')):
        n1, n2, sp, c = r.txt(), r.txt(), r.u('B'), r.u('i')
        P['frames'].append([n1, n2, sp, []])
        items = P['frames'][-1][3]
        for _ in range(c):
            t = r.u('B'); items.append((t, r.idx(bs if t == 0 else mos)))
    assert r.u('i') == 0 and r.u('i') == 0, path + ': rigid bodies / joints are not supported'
    return P


_MORPH_RE = re.compile(r'^([TRS])(\d{3,})(.*)$', re.S)


def _compact(verts, morphs, keys):
    """One morph per object instead of up to three, so a big file stays within MMD_MORPH_LIMIT:
    T### (translation) and R### (rotation) of an object become ONE bone morph P### carrying both (same bone, so at
    weight 1 the result is identical; in between, translation still lerps and rotation slerps), and the S### scale
    morph is applied to the marker vertices themselves (the marker shows the object's scale at rest).
    verts/morphs are merge()'s lists, keys a list of (name str, frame, weight). Returns (morphs, keys, info) with
    info[index] = (placement name, scaled?)."""
    objs = {}                                       # index -> {'T': morph, 'R': ..., 'S': ...}
    order = []
    for m in morphs:
        nm = m[0].decode('utf-16-le')
        g = _MORPH_RE.match(nm)
        assert g, 'unexpected morph name %r' % nm
        i = int(g.group(2))
        if i not in objs:
            objs[i] = {}; order.append(i)
        objs[i][g.group(1)] = (m, g)
    keyw = {nm: (fr, w) for nm, fr, w in keys}
    new, newkeys, info = [], [], {}
    for i in order:
        o = objs[i]
        if 'S' in o:                                # bake the scale into the marker: offsets at the keyed weight
            m, _ = o['S']
            w = keyw.get(_key15(m[0]), (0, 1.0))[1]
            for vi, d in m[4]:
                dv = np.array(struct.unpack('<3f', d)) * w
                pre = verts[vi][0]
                p = np.array(struct.unpack_from('<3f', pre, 0)) + dv
                n = p / (np.linalg.norm(p) or 1.0)
                verts[vi][0] = struct.pack('<3f', *p) + struct.pack('<3f', *n) + pre[24:]
        tr = [o[k] for k in 'TR' if k in o]
        if not tr:
            info[i] = ('', 'S' in o); continue
        (m0, g0) = tr[0]
        t = (0.0, 0.0, 0.0); q = (0.0, 0.0, 0.0, 1.0); bone = None; fr = 0
        for (m, g) in tr:
            (bi, d), = m[4]
            assert bone is None or bone == bi, 'T and R of object %d are on different bones' % i
            bone = bi
            if g.group(1) == 'T': t = struct.unpack_from('<3f', d, 0)
            else: q = struct.unpack_from('<4f', d, 12)
            fr = keyw.get(_key15(m[0]), (0, 1.0))[0]
        pname = 'P' + g0.group(2) + g0.group(3)
        pen = re.sub(r'^(Translation|Rotation)', 'Placement', m0[1].decode('utf-16-le'))
        new.append([pname.encode('utf-16-le'), pen.encode('utf-16-le'), m0[2], 2, [(bone, struct.pack('<3f4f', *t, *q))]])
        newkeys.append((pname, fr, 1.0))
        info[i] = (pname, 'S' in o)
    return new, newkeys, info


def _key15(n1):
    """the name a VMD addresses a morph by: its first 15 Shift-JIS bytes"""
    return sjis(n1.decode('utf-16-le'), 15).split(b'\0')[0].decode('shift_jis')


def placed(pmx, vmd):
    """marker vertex positions after applying the VMD's morph weights to the PMX the way MMD does"""
    pos, vb, morphs = read_pmx(pmx)
    keys = read_vmd(vmd)
    nb = int(vb.max()) + 1
    t = np.zeros((nb, 3)); q = np.tile([0, 0, 0, 1.0], (nb, 1)); dv = np.zeros_like(pos)
    for name, (typ, offs) in morphs.items():
        w = keys.get(name, keys.get(_key15(name.encode('utf-16-le')), (0, 0.0)))[1]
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
    return np.array([qmat(q[b]) @ (p + d) + t[b] for p, d, b in zip(pos, dv, vb)])


def merge(indir, name='scene', outdir=None, parts=None, compact=None):
    """Join <name>_morph_NN.pmx/.vmd chunk files in `indir` into <name>_morph.pmx/.vmd (+ a merged map CSV) in `outdir`.
    Bones, vertices, morphs and display-frame items are renumbered; identical consecutive materials are joined. The result
    is the same file a --chunk 0 conversion writes. compact: None = only when the file would have more than
    MMD_MORPH_LIMIT morphs (see _compact), True/False = always/never. Returns the merged PMX path."""
    outdir = outdir or indir
    parts = parts or sorted(glob.glob(os.path.join(indir, '%s_morph_[0-9][0-9].pmx' % name)))
    if not parts:
        raise SystemExit('no %s_morph_NN.pmx chunk files in %s' % (name, indir))
    mname = name + '_morph'
    P = [_read_part(p) for p in parts]
    first = P[0]
    verts, faces, texs, mats, bones, morphs, frames = [], [], [], [], [], [], {}
    for k, (pa, pth) in enumerate(zip(P, parts)):
        assert pa['nadd'] == first['nadd'], pth + ': different additional-UV count'
        assert pa['bones'][0]['n'] == first['bones'][0]['n'] and pa['bones'][0]['pos'] == first['bones'][0]['pos'], \
            pth + ': bone 0 differs, these are not chunks of one scene'
        v0, m0 = len(verts), len(morphs); sh = len(bones) - 1 if k else 0     # bone j>0 -> j + sh
        bm = lambda j: j if j <= 0 else j + sh
        tmap = {}
        for t in pa['tex']:
            if t not in texs: texs.append(t)
            tmap[len(tmap)] = texs.index(t)
        tm = lambda j: j if j < 0 else tmap[j]
        for pre, t, bl, ex, ed in pa['verts']:
            verts.append([pre, t, [bm(j) for j in bl], ex, ed])
        faces += [f + v0 for f in pa['faces']]
        for (key, tex, sph, toon, memo, cnt) in pa['mats']:
            tf = key[4]
            m = [key, tm(tex), tm(sph), toon if tf else tm(toon), memo, cnt]
            if mats and mats[-1][0] == key and mats[-1][1:5] == m[1:5]: mats[-1][5] += cnt
            else: mats.append(m)
        for i, b in enumerate(pa['bones']):
            if k and i == 0: continue
            b = dict(b); b['par'] = bm(b['par'])
            if b['fl'] & 1: b['tail'] = bm(b['tail'])
            if b['inh']: b['inh'] = (bm(b['inh'][0]), b['inh'][1])
            bones.append(b)
        for n1, n2, pn, ty, offs in pa['morphs']:
            morphs.append([n1, n2, pn, ty, [(bm(i) if ty == 2 else i + v0, d) for i, d in offs]])
        for n1, n2, sp, items in pa['frames']:
            f = frames.setdefault((n1, n2, sp), [])
            for t, i in items:
                it = (t, bm(i) if t == 0 else i + m0)
                if it not in f: f.append(it)
    # VMD: the morph keys of every chunk, in chunk order
    keys = []
    for pth in parts:
        vp = pth[:-4] + '.vmd'
        if not os.path.exists(vp):
            print('  warning: %s has no .vmd next to it, its keys are not merged' % os.path.basename(pth)); continue
        d = open(vp, 'rb').read()
        assert struct.unpack_from('<I', d, 50)[0] == 0, vp + ': bone keys are not supported'
        n, = struct.unpack_from('<I', d, 54)
        for k_ in range(n):
            o_ = 58 + 23 * k_
            keys.append((d[o_:o_ + 15].split(b'\0')[0].decode('shift_jis'),) + struct.unpack_from('<If', d, o_ + 15))
    n_separate = len(morphs)
    compacted = compact if compact is not None else len(morphs) > MMD_MORPH_LIMIT
    cinfo = None
    if compacted:
        morphs, keys, cinfo = _compact(verts, morphs, keys)
        ex = [k_ for k_ in frames if k_[2] == 1 and k_[0] == '表情'.encode('utf-16-le')]
        for k_ in ex:
            frames[k_] = [(1, i) for i in range(len(morphs))]
        print('  compact: %d morphs > MMD limit %d -> one P### placement morph per object (T+R), scale baked into the markers: %d morphs'
              % (n_separate, MMD_MORPH_LIMIT, len(morphs)) if compact is None else
              '  compact: %d -> %d morphs (one P### placement morph per object, scale baked into the markers)' % (n_separate, len(morphs)))
    if len(morphs) > MMD_MORPH_LIMIT:
        print('  WARNING: %d morphs is more than MikuMikuDance lists (%d); load the chunk files instead' % (len(morphs), MMD_MORPH_LIMIT))
    nv, vs, ts, ms, bs, mos = len(verts), idx_size(len(verts), True), idx_size(len(texs)), idx_size(len(mats)), \
        idx_size(len(bones)), idx_size(len(morphs))
    w = bytearray(b'PMX ' + struct.pack('<fB', 2.0, 8) + bytes([0, first['nadd'], vs, ts, ms, bs, mos, first['rs']]))
    txt = lambda b: struct.pack('<i', len(b)) + b
    total = sum(1 for b in bones) - 1
    cm = first['head'][2].decode('utf-16-le')
    cm = re.sub(r'\(\d+ objects\)', '(%d objects)' % total, cm)
    cm = re.sub(r'Load \S+\.vmd', 'Load %s.vmd' % mname, cm)
    if compacted:
        cm = re.sub(r'T### = translation, R### = rotation, S### = scale', 'P### = placement (translation + rotation), '
                    'scale built into the markers', cm)
    nm_ = mname.encode('utf-16-le'); cb = cm.encode('utf-16-le')
    w += txt(nm_) + txt(nm_) + txt(cb) + txt(cb)
    w += struct.pack('<i', nv)
    for pre, t, bl, ex, ed in verts:
        w += pre + bytes([t])
        for j in bl: _wb(w, bs, j)
        w += ex + ed
    w += struct.pack('<i', len(faces)) + struct.pack('<%d%s' % (len(faces), {1: 'B', 2: 'H', 4: 'i'}[vs]), *faces)
    w += struct.pack('<i', len(texs)) + b''.join(txt(t) for t in texs)
    w += struct.pack('<i', len(mats))
    for (n1, n2, pre, mode, tf), tex, sph, toon, memo, cnt in mats:
        w += txt(n1) + txt(n2) + pre; _wb(w, ts, tex); _wb(w, ts, sph); w += bytes([mode, tf])
        if tf: w += bytes([toon])
        else: _wb(w, ts, toon)
        w += txt(memo) + struct.pack('<i', cnt)
    w += struct.pack('<i', len(bones))
    for b in bones:
        w += txt(b['n']) + txt(b['ne']) + b['pos']; _wb(w, bs, b['par']); w += struct.pack('<iH', b['lay'], b['fl'])
        if b['fl'] & 1: _wb(w, bs, b['tail'])
        else: w += b['tail']
        if b['inh']: _wb(w, bs, b['inh'][0]); w += struct.pack('<f', b['inh'][1])
        if b['axis']: w += b['axis']
        if b['local']: w += b['local']
    w += struct.pack('<i', len(morphs))
    for n1, n2, pn, ty, offs in morphs:
        w += txt(n1) + txt(n2) + bytes([pn, ty]) + struct.pack('<i', len(offs))
        for i, d in offs:
            if ty == 2: _wb(w, bs, i)
            else: _wb(w, vs, i, False)
            w += d
    w += struct.pack('<i', len(frames))
    for (n1, n2, sp), items in frames.items():
        w += txt(n1) + txt(n2) + bytes([sp]) + struct.pack('<i', len(items))
        for t, i in items:
            w += bytes([t]); _wb(w, bs if t == 0 else mos, i)
    w += struct.pack('<ii', 0, 0)
    os.makedirs(outdir, exist_ok=True)
    pmx_path = os.path.join(outdir, mname + '.pmx'); open(pmx_path, 'wb').write(w)
    nvmd = len(keys)
    vmd_path = os.path.join(outdir, mname + '.vmd')
    if nvmd:
        with open(vmd_path, 'wb') as fp:
            fp.write(sjis('Vocaloid Motion Data 0002', 30)); fp.write(sjis(mname, 20))
            fp.write(struct.pack('<I', 0)); fp.write(struct.pack('<I', nvmd))
            for nm, fr, wt in keys:
                fp.write(sjis(nm, 15)); fp.write(struct.pack('<If', fr, wt))
            fp.write(struct.pack('<III', 0, 0, 0))
    # the map CSV with the model column pointing at the merged file
    cp = os.path.join(indir, name + '_morph_map.csv')
    if os.path.exists(cp):
        with open(cp, encoding='utf-8-sig', newline='') as fp:
            rows = list(csv.reader(fp))
        mi = rows[0].index('model')
        for r_ in rows[1:]: r_[mi] = mname
        if cinfo is not None:                      # T/R/S columns -> the placement morph and whether scale is baked
            h = rows[0]; ti, ri, si, ii = h.index('translation_morph'), h.index('rotation_morph'), h.index('scale_morph'), h.index('index')
            out = [[c for j, c in enumerate(h) if j not in (ti, ri, si)] + ['placement_morph', 'scale_in_marker']]
            for r_ in rows[1:]:
                pn, sc = cinfo.get(int(r_[ii]), ('', False))
                out.append([c for j, c in enumerate(r_) if j not in (ti, ri, si)] + [pn, 'yes' if sc else ''])
            rows = out
        with open(os.path.join(outdir, name + '_morph_merged_map.csv'), 'w', encoding='utf-8-sig', newline='') as fp:
            csv.writer(fp).writerows(rows)
    # read the result back
    R = _read_part(pmx_path)
    assert (len(R['verts']), len(R['bones']), len(R['morphs'])) == (nv, len(bones), len(morphs))
    assert sum(m[5] for m in R['mats']) == len(faces)
    print('  audit: %d additional UV, %d vertices, %d bones, %d morphs' % audit(pmx_path))
    if nvmd:                                       # same placement as the chunk files, each with its own VMD
        ref = np.concatenate([placed(pth, pth[:-4] + '.vmd') for pth in parts if os.path.exists(pth[:-4] + '.vmd')])
        if len(ref) == nv:
            err = float(np.abs(placed(pmx_path, vmd_path) - ref).max())
            print('  placement check against the chunk files: max error %.1e%s' % (err, '' if err < 1e-4 else '  MISMATCH'))
    print('merged %d chunk files -> %s: %d objects, %d bones, %d morphs (%d keyed), %d vertices, %d triangles' % (
        len(parts), os.path.basename(pmx_path), total, len(bones), len(morphs), nvmd, nv, len(faces) // 3))
    return pmx_path


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('scene', nargs='?'); ap.add_argument('outdir', nargs='?')
    ap.add_argument('--scale', type=float, default=0.125)
    ap.add_argument('--name', default='scene')
    ap.add_argument('--marker', type=float, default=0.5, help='marker size in MMD units (carries the Scale morph)')
    ap.add_argument('--models', help='folder of converted models, to link objects to their PMX (as scene2pmx)')
    ap.add_argument('--frame', type=int, default=0, help='VMD frame the placement keys go on')
    ap.add_argument('--chunk', type=int, default=DEFAULT_CHUNK,
                    help='objects per PMX/VMD pair (default %d; 0 = one big file, which MMD may hang on)' % DEFAULT_CHUNK)
    ap.add_argument('--linked-only', action='store_true',
                    help='only the objects that have a converted model (needs --models); written as <name>_linked_morph*.pmx')
    ap.add_argument('--exclude', default=','.join(scene2pmx.DEFAULT_EXCLUDE), metavar='CATS',
                    help='object categories to leave out: comma list of %s, or none / all (default: %s)' % (
                        ', '.join(scene2pmx.EXCLUDE_TYPES), ','.join(scene2pmx.DEFAULT_EXCLUDE)))
    ap.add_argument('--merge', action='store_true',
                    help='after converting, also join the chunk files into one <name>_morph.pmx/.vmd (needs --chunk > 0)')
    ap.add_argument('--compact', dest='compact', action='store_true', default=None,
                    help='merged file: always one P### placement morph per object (default: only above %d morphs, '
                         'the most MikuMikuDance lists)' % MMD_MORPH_LIMIT)
    ap.add_argument('--no-compact', dest='compact', action='store_false',
                    help='merged file: keep separate T/R/S morphs even above the MMD limit (will not load in MikuMikuDance)')
    ap.add_argument('--merge-only', metavar='DIR', help='do not convert: join the <name>_morph_NN.pmx/.vmd chunk files in DIR')
    a = ap.parse_args()
    if a.merge_only:
        merge(a.merge_only, a.name, compact=a.compact); sys.exit(0)
    if not (a.scene and a.outdir):
        ap.error('scene and outdir are required (or use --merge-only DIR)')
    if a.merge and not a.chunk:
        ap.error('--merge joins chunk files; with --chunk 0 the output is already one file')
    err = convert(a.scene, a.outdir, a.scale, a.name, a.marker, a.models, a.frame, a.chunk, a.linked_only,
                  scene2pmx.parse_exclude(a.exclude))
    if a.merge:
        merge(a.outdir, a.name + ('_linked' if a.linked_only else ''), compact=a.compact)
    sys.exit(1 if err >= 1e-4 else 0)
