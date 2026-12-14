"""Minimal J3D (BMD/BDL, J3D2bmd3) reader for Super Mario Sunshine models.

Parses INF1, VTX1, EVP1, DRW1, JNT1, SHP1, MAT3 and TEX1 into plain Python
structures. Written from the publicly documented J3D layout.
"""
import struct, math
import numpy as np


def be(fmt, d, o):
    return struct.unpack_from('>' + fmt, d, o)


def read_name_table(d, o):
    n, = be('H', d, o)
    names = []
    for i in range(n):
        _, off = be('HH', d, o + 4 + i * 4)
        e = d.index(b'\0', o + off)
        names.append(d[o + off:e].decode('shift_jis', 'replace'))
    return names


# ----------------------------------------------------------------- INF1
def parse_inf1(d, o):
    hier_off, = be('I', d, o + 0x14)
    p = o + hier_off
    nodes = []
    while True:
        t, idx = be('HH', d, p)
        p += 4
        if t == 0:
            break
        nodes.append((t, idx))
    return nodes


# ----------------------------------------------------------------- VTX1
ATTR_NAMES = {0: 'PNMTXIDX', 9: 'POS', 10: 'NRM', 11: 'CLR0', 12: 'CLR1',
              **{13 + i: 'TEX%d' % i for i in range(8)}}
COMP_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4}
COMP_FMT = {0: 'u1', 1: 'i1', 2: '>u2', 3: '>i2', 4: '>f4'}


def parse_vtx1(d, o, size):
    fmt_off, = be('I', d, o + 8)
    offs = list(be('13I', d, o + 0x0C))
    # attribute index for each offset slot
    slot_attr = [9, 10, None, 11, 12] + [13 + i for i in range(8)]
    formats = {}
    p = o + fmt_off
    while True:
        attr, cnt, typ, frac = be('IIIB', d, p)
        p += 16
        if attr == 0xFF:
            break
        formats[attr] = (cnt, typ, frac)
    arrays = {}
    nz = sorted([x for x in offs if x])
    for slot, off in enumerate(offs):
        a = slot_attr[slot]
        if not off or a is None or a not in formats:
            continue
        nxt = [x for x in nz if x > off]
        end = nxt[0] if nxt else size
        raw = d[o + off:o + end]
        cnt, typ, frac = formats[a]
        if a in (11, 12):
            arrays[a] = decode_colors(raw, typ)
            continue
        ncomp = {9: (2, 3), 10: (3, 3)}.get(a, (1, 2))[cnt] if a != 10 else 3
        dt = np.dtype(COMP_FMT[typ])
        n = len(raw) // (dt.itemsize * ncomp)
        arr = np.frombuffer(raw[:n * dt.itemsize * ncomp], dtype=dt).astype(np.float64)
        arr = arr.reshape(n, ncomp)
        if typ != 4:
            if a == 10:  # normals: GX hardware ignores the VAT frac for normals: s8 = 6, s16 = 14 (u8 7, u16 15)
                arr /= float(1 << {0: 7, 1: 6, 2: 15, 3: 14}[typ])
            else:
                arr /= float(1 << frac)
        arrays[a] = arr
    return formats, arrays


def decode_colors(raw, typ):
    out = []
    if typ == 0:  # RGB565
        v = np.frombuffer(raw[:len(raw)//2*2], '>u2').astype(np.uint32)
        r = (v >> 11) & 31; g = (v >> 5) & 63; b = v & 31
        out = np.stack([(r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2), np.full_like(r, 255)], 1)
    elif typ == 1:  # RGB8
        a = np.frombuffer(raw[:len(raw)//3*3], 'u1').reshape(-1, 3)
        out = np.concatenate([a, np.full((len(a), 1), 255, 'u1')], 1)
    elif typ in (2, 5):  # RGBX8 / RGBA8
        out = np.frombuffer(raw[:len(raw)//4*4], 'u1').reshape(-1, 4).copy()
        if typ == 2:
            out[:, 3] = 255
    elif typ == 3:  # RGBA4
        v = np.frombuffer(raw[:len(raw)//2*2], '>u2').astype(np.uint32)
        out = np.stack([((v >> s) & 15) * 17 for s in (12, 8, 4, 0)], 1)
    elif typ == 4:  # RGBA6 (3 bytes)
        b = np.frombuffer(raw[:len(raw)//3*3], 'u1').reshape(-1, 3).astype(np.uint32)
        v = (b[:, 0] << 16) | (b[:, 1] << 8) | b[:, 2]
        out = np.stack([(((v >> s) & 63) << 2) | (((v >> s) & 63) >> 4) for s in (18, 12, 6, 0)], 1)
    return np.asarray(out, np.float64) / 255.0


# ----------------------------------------------------------------- EVP1 / DRW1
def parse_evp1(d, o):
    cnt, = be('H', d, o + 8)
    if cnt == 0:
        return []
    o_cnt, o_idx, o_w, o_mtx = be('4I', d, o + 0x0C)
    counts = d[o + o_cnt:o + o_cnt + cnt]
    res = []
    ip = o + o_idx; wp = o + o_w
    for c in counts:
        idx = be('%dH' % c, d, ip); ip += 2 * c
        w = be('%df' % c, d, wp); wp += 4 * c
        res.append(list(zip(idx, w)))
    return res


def parse_evp1_ibm(d, o):
    """EVP1 inverse bind matrices (3x4 floats, one per joint referenced by envelopes)."""
    cnt, = be('H', d, o + 8)
    if cnt == 0:
        return {}
    o_cnt, o_idx, o_w, o_mtx = be('4I', d, o + 0x0C)
    counts = d[o + o_cnt:o + o_cnt + cnt]
    joints = sorted(set(be('%dH' % sum(counts), d, o + o_idx)))
    ibm = {}
    for j in joints:
        m = np.eye(4)
        m[:3, :] = np.array(be('12f', d, o + o_mtx + j * 48)).reshape(3, 4)
        ibm[j] = m
    return ibm


def parse_drw1(d, o):
    cnt, = be('H', d, o + 8)
    o_w, o_i = be('II', d, o + 0x0C)
    weighted = d[o + o_w:o + o_w + cnt]
    idx = be('%dH' % cnt, d, o + o_i)
    return list(zip([bool(x) for x in weighted], idx))


# ----------------------------------------------------------------- JNT1
def parse_jnt1(d, o):
    cnt, = be('H', d, o + 8)
    o_e, o_r, o_n = be('3I', d, o + 0x0C)
    remap = be('%dH' % cnt, d, o + o_r)
    names = read_name_table(d, o + o_n)
    joints = []
    for i in range(cnt):
        p = o + o_e + remap[i] * 0x40
        flags, = be('H', d, p)
        sx, sy, sz = be('3f', d, p + 4)
        rx, ry, rz = be('3h', d, p + 0x10)
        tx, ty, tz = be('3f', d, p + 0x18)
        joints.append(dict(name=names[i], flags=flags, scale=(sx, sy, sz),
                           rot=tuple(v * math.pi / 32768.0 for v in (rx, ry, rz)),
                           trans=(tx, ty, tz)))
    return joints


def joint_local(j):
    sx, sy, sz = j['scale']; rx, ry, rz = j['rot']
    cx, sxr = math.cos(rx), math.sin(rx)
    cy, syr = math.cos(ry), math.sin(ry)
    cz, szr = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sxr], [0, sxr, cx]])
    Ry = np.array([[cy, 0, syr], [0, 1, 0], [-syr, 0, cy]])
    Rz = np.array([[cz, -szr, 0], [szr, cz, 0], [0, 0, 1]])
    m = np.eye(4)
    m[:3, :3] = Rz @ Ry @ Rx @ np.diag([sx, sy, sz])
    m[:3, 3] = j['trans']
    return m


# ----------------------------------------------------------------- SHP1
def parse_shp1(d, o):
    cnt, = be('H', d, o + 8)
    (o_shape, o_remap, o_name, o_attr, o_mtxtab, o_prim, o_mtxdata,
     o_pktloc) = be('8I', d, o + 0x0C)
    remap = be('%dH' % cnt, d, o + o_remap)
    shapes = []
    for si in range(cnt):
        p = o + o_shape + remap[si] * 0x28
        mtx_type, = be('B', d, p)
        n_pkt, attr_off, first_mtx, first_pkt = be('4H', d, p + 2)
        # attribute list
        attrs = []
        q = o + o_attr + attr_off
        while True:
            a, t = be('II', d, q); q += 8
            if a == 0xFF:
                break
            attrs.append((a, t))
        packets = []
        for k in range(n_pkt):
            psize, poff = be('II', d, o + o_pktloc + (first_pkt + k) * 8)
            _, mcount, mfirst = be('HHI', d, o + o_mtxdata + (first_mtx + k) * 8)
            mtab = list(be('%dH' % mcount, d, o + o_mtxtab + mfirst * 2))
            prims = parse_prims(d, o + o_prim + poff, psize, attrs)
            packets.append(dict(matrices=mtab, prims=prims))
        shapes.append(dict(mtx_type=mtx_type, attrs=attrs, packets=packets))
    return shapes


def parse_prims(d, p, size, attrs):
    end = p + size
    prims = []
    while p < end:
        typ = d[p]
        if typ == 0:
            break
        n, = be('H', d, p + 1); p += 3
        verts = []
        for _ in range(n):
            v = {}
            for a, t in attrs:
                if t == 1:  # direct
                    if a <= 8:   # matrix indices are u8
                        v[a] = d[p]; p += 1
                    else:
                        raise ValueError('direct vertex data not supported (attr %d)' % a)
                elif t == 2:
                    v[a] = d[p]; p += 1
                elif t == 3:
                    v[a], = be('H', d, p); p += 2
            verts.append(v)
        prims.append((typ, verts))
    return prims


# ----------------------------------------------------------------- MAT3
MAT_SECTIONS = ['init', 'remap', 'names', 'indirect', 'cull', 'matcolor', 'chancount',
                'chaninfo', 'ambcolor', 'light', 'texgencount', 'texgen', 'texgen2',
                'texmtx', 'posttexmtx', 'texno', 'tevorder', 'tevcolor', 'tevkcolor',
                'tevstagecount', 'tevstage', 'swapmode', 'swaptable', 'fog',
                'alphacomp', 'blend', 'zmode', 'zcomploc', 'dither', 'nbtscale']


def parse_mat3(d, o, size):
    cnt, = be('H', d, o + 8)
    offs = be('30I', d, o + 0x0C)
    sec = dict(zip(MAT_SECTIONS, offs))
    remap = be('%dH' % cnt, d, o + sec['remap'])
    names = read_name_table(d, o + sec['names'])

    def A(name):
        return o + sec[name]

    def u16s(p, n):
        return list(be('%dH' % n, d, p))

    mats = []
    for mi in range(cnt):
        p = A('init') + remap[mi] * 0x14C
        b = d[p:p + 0x14C]
        flag, cullI, chanNI, tgNI, tevNI, zclI, zmI, dithI = b[:8]
        m = dict(name=names[mi], index=mi, flag=flag)
        h = lambda off, n: u16s(p + off, n)
        matColI = h(0x08, 2); chanI = h(0x0C, 4); ambI = h(0x14, 2)
        tgI = h(0x28, 8); tmI = h(0x48, 10); texNoI = h(0x84, 8)
        kcolI = h(0x94, 4); kcs = list(b[0x9C:0xAC]); kas = list(b[0xAC:0xBC])
        orderI = h(0xBC, 16); tcolI = h(0xDC, 4); stageI = h(0xE4, 16)
        swapMI = h(0x104, 16); swapTI = h(0x124, 4)
        fogI, acI, blI, nbtI = h(0x144, 4)
        V = 0xFFFF
        m['cull'] = be('I', d, A('cull') + cullI * 4)[0]
        m['matcolor'] = [tuple(d[A('matcolor') + i * 4:A('matcolor') + i * 4 + 4]) if i != V else (255,) * 4 for i in matColI]
        m['ambcolor'] = [tuple(d[A('ambcolor') + i * 4:A('ambcolor') + i * 4 + 4]) if i != V else (0, 0, 0, 255) for i in ambI]
        m['chancount'] = d[A('chancount') + chanNI]
        chans = []
        for i in chanI:
            if i == V:
                chans.append(None); continue
            q = A('chaninfo') + i * 8
            en, matsrc, litmask, dfn, attn, ambsrc = d[q:q + 6]
            chans.append(dict(enable=en, matsrc=matsrc, litmask=litmask, diffusefn=dfn, attnfn=attn, ambsrc=ambsrc))
        m['chans'] = chans
        m['texgencount'] = d[A('texgencount') + tgNI]
        m['texgens'] = []
        for i in tgI[:m['texgencount']]:
            q = A('texgen') + i * 4
            m['texgens'].append(dict(type=d[q], src=d[q + 1], mtx=d[q + 2]))
        m['texmtx'] = []
        for i in tmI:
            if i == V:
                m['texmtx'].append(None); continue
            q = A('texmtx') + i * 0x64
            proj, info = d[q], d[q + 1]
            center = be('3f', d, q + 4); scale = be('2f', d, q + 0x10)
            rot, = be('h', d, q + 0x18); trans = be('2f', d, q + 0x1C)
            eff = be('16f', d, q + 0x24)
            m['texmtx'].append(dict(proj=proj, info=info, center=center, scale=scale,
                                    rot=rot * math.pi / 32768.0, trans=trans, effect=eff))
        m['texno'] = [be('H', d, A('texno') + i * 2)[0] if i != V else None for i in texNoI]
        m['tevcount'] = d[A('tevstagecount') + tevNI]
        m['kcolor'] = [tuple(d[A('tevkcolor') + i * 4:A('tevkcolor') + i * 4 + 4]) if i != V else (255,) * 4 for i in kcolI]
        m['tevcolor'] = [be('4h', d, A('tevcolor') + i * 8) if i != V else (0, 0, 0, 0) for i in tcolI]
        m['kcolorsel'] = kcs; m['kalphasel'] = kas
        stages = []
        for s in range(m['tevcount']):
            q = A('tevorder') + orderI[s] * 4
            order = dict(texcoord=d[q], texmap=d[q + 1], chan=d[q + 2])
            q = A('tevstage') + stageI[s] * 0x14
            st = d[q:q + 0x14]
            stage = dict(order=order,
                         c_in=list(st[1:5]), c_op=st[5], c_bias=st[6], c_scale=st[7], c_clamp=st[8], c_reg=st[9],
                         a_in=list(st[10:14]), a_op=st[14], a_bias=st[15], a_scale=st[16], a_clamp=st[17], a_reg=st[18],
                         kcsel=kcs[s], kasel=kas[s])
            if swapMI[s] != V and sec['swapmode']:
                q = A('swapmode') + swapMI[s] * 4
                stage['ras_swap'], stage['tex_swap'] = d[q], d[q + 1]
            else:
                stage['ras_swap'] = stage['tex_swap'] = 0
            stages.append(stage)
        m['stages'] = stages
        tables = []
        for i in swapTI:
            if i == V or not sec['swaptable']:
                tables.append((0, 1, 2, 3))
            else:
                q = A('swaptable') + i * 4
                tables.append(tuple(d[q:q + 4]))
        m['swaptables'] = tables
        q = A('alphacomp') + acI * 8
        m['alphacomp'] = dict(comp0=d[q], ref0=d[q + 1], op=d[q + 2], comp1=d[q + 3], ref1=d[q + 4])
        q = A('blend') + blI * 4
        m['blend'] = dict(type=d[q], src=d[q + 1], dst=d[q + 2], logic=d[q + 3])
        q = A('zmode') + zmI * 4
        m['zmode'] = dict(enable=d[q], func=d[q + 1], update=d[q + 2])
        m['zcomploc'] = d[A('zcomploc') + zclI]
        if fogI != V and sec['fog']:
            q = A('fog') + fogI * 0x2C
            m['fog'] = dict(type=d[q], enable=d[q + 1], color=tuple(d[q + 0x14:q + 0x18]))
        else:
            m['fog'] = None
        mats.append(m)
    # indirect texturing block: 0x138 bytes per material (indexed like init entries)
    for mi, m in enumerate(mats):
        m['indirect'] = 0; m['ind'] = None
        if not sec['indirect']:
            continue
        q = A('indirect') + remap[mi] * 0x138
        if q + 0x138 > o + size:
            continue
        en, nstages = d[q], d[q + 1]
        m['indirect'] = en
        orders = [dict(texcoord=d[q + 4 + i * 4], texmap=d[q + 5 + i * 4]) for i in range(4)]
        mtx = []
        for i in range(3):
            p = q + 0x14 + i * 0x1C
            v = be('6f', d, p); e, = be('b', d, p + 0x18)
            mtx.append(dict(m=((v[0], v[1], v[2]), (v[3], v[4], v[5])), exp=e))
        scales = [(d[q + 0x68 + i * 4], d[q + 0x69 + i * 4]) for i in range(4)]
        stages = []
        for i in range(16):
            p = q + 0x78 + i * 0x0C
            stages.append(dict(indstage=d[p], format=d[p + 1], bias=d[p + 2], matrix=d[p + 3],
                               wrap_s=d[p + 4], wrap_t=d[p + 5], add_prev=d[p + 6], utc_lod=d[p + 7], alpha=d[p + 8]))
        m['ind'] = dict(enable=en, nstages=nstages, orders=orders, mtx=mtx, scales=scales, stages=stages)
    return mats


# ----------------------------------------------------------------- TEX1
def parse_tex1(d, o):
    cnt, = be('H', d, o + 8)
    o_h, o_n = be('II', d, o + 0x0C)
    names = read_name_table(d, o + o_n)
    texs = []
    for i in range(cnt):
        p = o + o_h + i * 0x20
        fmt, alpha, w, h, ws, wt, pal_en, pal_fmt, pal_cnt, pal_off = be('BBHHBBBBHI', d, p)
        mip_en, edge, bias_clamp, aniso, minf, magf, minlod, maxlod, mipcnt = be('BBBBBBbbB', d, p + 0x10)
        data_off, = be('I', d, p + 0x1C)
        texs.append(dict(name=names[i], fmt=fmt, alpha=alpha, w=w, h=h, wrap_s=ws, wrap_t=wt,
                         pal_fmt=pal_fmt, pal_cnt=pal_cnt, pal_off=p + pal_off, data_off=p + data_off,
                         min_filter=minf, mag_filter=magf, mips=mipcnt))
    return texs


# ----------------------------------------------------------------- model
class BMD:
    def __init__(self, path):
        d = open(path, 'rb').read()
        assert d[:4] == b'J3D2', 'not a J3D file'
        self.data = d
        o = 0x20
        self.sections = {}
        while o < len(d):
            tag = d[o:o + 4].decode('ascii', 'replace')
            size, = be('I', d, o + 4)
            self.sections[tag] = (o, size)
            if size == 0:
                break
            o += size
        S = self.sections
        self.hier = parse_inf1(d, S['INF1'][0])
        self.vtx_formats, self.vtx = parse_vtx1(d, *S['VTX1'])
        self.evp = parse_evp1(d, S['EVP1'][0])
        self.evp_ibm = parse_evp1_ibm(d, S['EVP1'][0])
        self.drw = parse_drw1(d, S['DRW1'][0])
        self.joints = parse_jnt1(d, S['JNT1'][0])
        self.shapes = parse_shp1(d, S['SHP1'][0])
        self.materials = parse_mat3(d, *S['MAT3'])
        self.textures = parse_tex1(d, S['TEX1'][0])
        self._build_hierarchy()

    def _build_hierarchy(self):
        """Walk INF1: assign joint parents and shape->material bindings."""
        parent = [-1] * len(self.joints)
        self.shape_material = {}
        self.shape_joint = {}
        jstack = [-1]; last_j = -1; cur_mat = 0; mstack = [0]
        last_type = None
        for t, idx in self.hier:
            if t == 0x01:  # open
                jstack.append(last_j); mstack.append(cur_mat)
            elif t == 0x02:  # close
                jstack.pop(); cur_mat = mstack.pop()
                last_j = jstack[-1]
            elif t == 0x10:
                parent[idx] = jstack[-1]; last_j = idx
            elif t == 0x11:
                cur_mat = idx
            elif t == 0x12:
                self.shape_material[idx] = cur_mat
                self.shape_joint[idx] = jstack[-1] if jstack[-1] >= 0 else max(last_j, 0)
        self.joint_parent = parent
        # joints hidden with ~0 scale in the bind pose (shown later by a .bck) would
        # collapse their mesh to a point; export them at unit scale instead.
        self.collapsed_joints = []
        for j in self.joints:
            if min(abs(x) for x in j['scale']) < 1e-3:
                self.collapsed_joints.append((j['name'], j['scale']))
                j['scale'] = (1.0, 1.0, 1.0)
        world = [None] * len(self.joints)

        def w(i):
            if world[i] is None:
                l = joint_local(self.joints[i])
                world[i] = l if parent[i] < 0 else w(parent[i]) @ l
            return world[i]
        self.joint_world = [w(i) for i in range(len(self.joints))]


def apply_bmt(bmd, path):
    """Override a model's MAT3/TEX1 with those from a .bmt material table."""
    d = open(path, 'rb').read()
    assert d[:8] == b'J3D2bmt3', 'not a J3D material table'
    o = 0x20
    while o < len(d):
        tag = d[o:o + 4]; size, = be('I', d, o + 4)
        if size == 0: break
        if tag == b'MAT3':
            bmd.materials = parse_mat3(d, o, size)
        elif tag == b'TEX1':
            bmd.textures = parse_tex1(d, o)
            for t in bmd.textures:
                t['src'] = d
        o += size
    return bmd


def parse_bti(path):
    """Standalone .bti: one 0x20-byte TEX1-style header, offsets relative to file start."""
    d = open(path, 'rb').read()
    fmt, alpha, w, h, ws, wt, pal_en, pal_fmt, pal_cnt, pal_off = be('BBHHBBBBHI', d, 0)
    mip_en, edge, bias_clamp, aniso, minf, magf, minlod, maxlod, mipcnt = be('BBBBBBbbB', d, 0x10)
    data_off, = be('I', d, 0x1C)
    return dict(fmt=fmt, w=w, h=h, wrap_s=ws, wrap_t=wt, pal_fmt=pal_fmt, pal_cnt=pal_cnt,
                pal_off=pal_off, data_off=data_off, mips=mipcnt, src=d)
