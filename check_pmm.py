"""Walk a PMM v2 file field by field (layout per the nanoem PMM reader) and report its contents."""
import struct, sys
class R:
    def __init__(s, d): s.d = d; s.o = 0
    def u8(s): v = s.d[s.o]; s.o += 1; return v
    def i32(s): v, = struct.unpack_from('<i', s.d, s.o); s.o += 4; return v
    def f(s, n=1): v = struct.unpack_from('<%df' % n, s.d, s.o); s.o += 4 * n; return v if n > 1 else v[0]
    def fixed(s, n): v = s.d[s.o:s.o + n].split(b'\0')[0].decode('shift_jis', 'replace'); s.o += n; return v
    def var(s): n = s.u8(); v = s.d[s.o:s.o + n].decode('shift_jis', 'replace'); s.o += n; return v
    def skip(s, n): s.o += n
    def base(s, idx=False):
        if idx: s.i32()
        return (s.i32(), s.i32(), s.i32())
def read(path):
    r = R(open(path, 'rb').read())
    sig = r.d[:30].split(b'\0')[0].decode(); r.skip(30); assert sig == 'Polygon Movie maker 0002', sig
    r.i32(); r.i32(); r.i32(); r.f(); r.skip(7)
    sel = r.u8(); nm = r.u8(); models = []
    for _ in range(nm):
        idx = r.u8(); name = r.var(); r.var(); path = r.fixed(256); r.u8()
        nb = r.i32(); bones = [r.var() for _ in range(nb)]
        nmo = r.i32(); morphs = [r.var() for _ in range(nmo)]
        nik = r.i32(); r.skip(4 * nik); nop = r.i32(); r.skip(4 * nop)
        r.u8(); r.u8(); r.skip(20); ne = r.u8(); r.skip(ne); r.skip(8)
        init = []
        for _ in range(nb):
            r.base(); r.skip(16); t = r.f(3); q = r.f(4); r.u8(); r.u8(); init.append((t, q))
        for _ in range(r.i32()): r.base(True); r.skip(16); r.f(3); r.f(4); r.u8(); r.u8()
        for _ in range(nmo): r.base(); r.f(); r.u8()
        for _ in range(r.i32()): r.base(True); r.f(); r.u8()
        r.base(); r.u8(); r.skip(nik); r.skip(8 * nop); r.u8()
        for _ in range(r.i32()): r.base(True); r.u8(); r.skip(nik); r.skip(8 * nop); r.u8()
        for _ in range(nb): r.f(3); r.f(4); r.skip(3)
        r.skip(4 * nmo); r.skip(nik); r.skip(16 * nop)
        r.u8(); r.f(); r.u8(); r.u8()
        models.append(dict(index=idx, name=name, path=path, bones=len(bones), morphs=len(morphs), root=init[0] if init else None))
    def cam():
        r.base(); r.f(); r.f(3); r.f(3); r.i32(); r.i32(); r.skip(24); r.u8(); r.i32(); r.u8()
    cam(); [ (r.i32(), cam()) for _ in range(0) ]
    for _ in range(r.i32()): r.i32(); cam()
    r.f(3); r.f(3); r.f(3); r.u8()
    r.base(); light = (r.f(3), r.f(3)); r.u8()
    for _ in range(r.i32()): r.base(True); r.f(3); r.f(3); r.u8()
    r.f(3); r.f(3)
    r.u8(); r.i32(); na = r.u8(); r.skip(100 * na)
    assert na == 0
    r.skip(16); r.skip(4); r.i32(); r.i32(); r.u8(); r.fixed(256); r.i32(); r.i32(); r.f(); r.fixed(256); r.i32()
    r.i32(); r.i32(); r.f(); r.fixed(256); r.u8(); r.skip(3); r.f(); r.i32(); r.i32(); r.f(); r.u8(); r.u8()
    r.f(); r.i32(); r.f(3); r.u8(); r.base(); r.u8(); r.i32(); r.f(); r.f(3); r.u8()
    for _ in range(r.i32()): r.base(True); r.u8(); r.i32(); r.f(); r.f(3); r.u8()
    r.u8(); r.f(); r.base(); r.u8(); r.f(); r.u8()
    for _ in range(r.i32()): r.base(True); r.u8(); r.f(); r.u8()
    r.f(3); r.u8(); r.i32(); r.i32(); r.skip(64); r.u8(); r.u8(); r.u8(); r.i32()
    if r.u8():
        for _ in range(nm): r.u8(); r.i32()
    return dict(models=models, light=light, consumed=r.o, size=len(r.d), selected=sel)
if __name__ == '__main__':
    p = read(sys.argv[1])
    print('PMM v2: %d models, consumed %d of %d bytes%s' % (len(p['models']), p['consumed'], p['size'], ' (exact)' if p['consumed'] == p['size'] else ' MISMATCH'))
    print('light colour/direction:', [round(x, 3) for x in p['light'][0]], [round(x, 3) for x in p['light'][1]])
    for m in p['models'][:8]:
        print('  %3d %-28s bones=%-4d morphs=%-2d path=%s root t=%s q=%s' % (m['index'], m['name'], m['bones'], m['morphs'], m['path'],
              tuple(round(x, 2) for x in m['root'][0]), tuple(round(x, 3) for x in m['root'][1])))
