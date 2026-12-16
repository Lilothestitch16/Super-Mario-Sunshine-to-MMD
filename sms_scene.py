"""Super Mario Sunshine scene.bin (JDrama object tree) reader.

Node layout (big-endian):  u32 size | u16 hash, u16 len, char type[len] |
u16 hash, u16 len, char desc[len] (Shift-JIS) | type-specific payload.
Group-like nodes carry u32 child_count followed by child nodes; this reader
detects them structurally (children must tile the payload exactly), so it
works for every group class without a class table.
"""
import struct

def be(fmt, d, o): return struct.unpack_from('>' + fmt, d, o)

def rstr(d, o):
    # NUL padding in the file's strings: older Pythons' csv writer raises "need to escape, but no escapechar set" on a NUL
    h, n = be('HH', d, o)
    s = d[o + 4:o + 4 + n]
    return s.decode('shift_jis', 'replace').replace('\0', ''), o + 4 + n

def try_children(d, o, end, depth):
    if o + 4 > end: return None
    cnt, = be('I', d, o)
    if cnt == 0 or cnt > 5000: return None
    p = o + 4; kids = []
    for _ in range(cnt):
        if p + 8 > end: return None
        sz, = be('I', d, p)
        if sz < 12 or p + sz > end: return None
        try:
            k = parse_node(d, p, depth + 1)
        except Exception:
            return None
        if k is None: return None
        kids.append(k); p += sz
    return kids, p

def parse_node(d, o, depth=0):
    size, = be('I', d, o)
    end = o + size
    try:
        typ, p = rstr(d, o + 4)
        if not typ or not all(32 <= ord(c) < 127 for c in typ): return None
        desc, p = rstr(d, p)
    except Exception:
        return None
    if p > end: return None
    node = dict(type=typ, desc=desc, offset=o, size=size, payload=d[p:end], children=[])
    # group: count + children exactly tiling (possibly after a small header)
    for skip in (0, 4, 8):
        r = try_children(d, p + skip, end, depth)
        if r and r[1] == end:
            node['children'] = r[0]; node['group_skip'] = skip
            break
    return node

def load(path):
    d = open(path, 'rb').read()
    return parse_node(d, 0)

def walk(n, depth=0):
    yield n, depth
    for c in n['children']:
        yield from walk(c, depth + 1)
