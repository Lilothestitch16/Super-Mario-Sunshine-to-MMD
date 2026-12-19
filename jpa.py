"""JParticle (JEFFjpa1, Super Mario Sunshine) single-effect reader.
Block layouts follow the public noclip.website JSystem documentation."""
import struct, math

def be(f, d, o): return struct.unpack_from('>' + f, d, o)
def fx(v): return v / 32768.0
def rgba(u): return ((u >> 24) & 255, (u >> 16) & 255, (u >> 8) & 255, u & 255)


def color_table(d, o, count, duration):
    keys = [(be('H', d, o + i * 6)[0], rgba(be('I', d, o + i * 6 + 2)[0])) for i in range(count)]
    out = []
    for f in range(duration + 1):
        c = keys[-1][1]
        if f <= keys[0][0]:
            c = keys[0][1]
        else:
            for (t0, c0), (t1, c1) in zip(keys, keys[1:]):
                if t0 <= f <= t1:
                    a = (f - t0) / max(1, t1 - t0)
                    c = tuple(round(c0[i] + (c1[i] - c0[i]) * a) for i in range(4)); break
        out.append(c)
    return out


def parse(path):
    d = open(path, 'rb').read()
    assert d[:8] == b'JEFFjpa1', 'not a JEFFjpa1 effect'
    nblocks, = be('I', d, 0x0C)
    r = dict(fields=[], keys=[], textures=[], bem=None, bsp=None, esp=None, etx=None, ssp=None)
    o = 0x20; keymask = 0
    for _ in range(nblocks):
        tag = d[o:o + 4].decode(); size, = be('I', d, o + 4)
        if tag == 'BEM1':
            q = o
            # emitter rotation: whole degrees (JPABaseEmitter: JPAGetXYZRotateMtx(mRot.x * 182, ...), 182 = 65536/360)
            rx, ry, rz = [math.radians(v) for v in be('3h', d, q + 0x24)]
            dirv = [fx(v) for v in be('3h', d, q + 0x64)]
            n = math.sqrt(sum(x * x for x in dirv)) or 1
            r['bem'] = dict(scale=be('3f', d, q + 0x0C), trans=be('3f', d, q + 0x18), rot=(rx, ry, rz),
                            volume_type=d[q + 0x2A], rate_step=d[q + 0x2B], div_number=be('H', d, q + 0x2E)[0],
                            rate=be('f', d, q + 0x30)[0], rate_rndm=fx(be('h', d, q + 0x34)[0]),
                            max_frame=be('h', d, q + 0x36)[0], start_frame=be('H', d, q + 0x38)[0],
                            volume_size=be('H', d, q + 0x3A)[0], volume_sweep=fx(be('h', d, q + 0x3C)[0]),
                            volume_min_rad=fx(be('h', d, q + 0x3E)[0]), life_time=be('H', d, q + 0x40)[0],
                            life_time_rndm=fx(be('h', d, q + 0x42)[0]), moment=fx(be('h', d, q + 0x44)[0]),
                            moment_rndm=fx(be('h', d, q + 0x46)[0]), init_vel_ratio=fx(be('h', d, q + 0x48)[0]),
                            accel_rndm=fx(be('h', d, q + 0x4A)[0]), air_resist=fx(be('h', d, q + 0x4C)[0]),
                            air_resist_rndm=fx(be('h', d, q + 0x4E)[0]), vel_omni=be('f', d, q + 0x50)[0],
                            vel_axis=be('f', d, q + 0x54)[0], vel_rndm=be('f', d, q + 0x58)[0],
                            vel_dir=be('f', d, q + 0x5C)[0], accel=be('f', d, q + 0x60)[0],
                            dir=tuple(x / n for x in dirv), spread=fx(be('h', d, q + 0x6A)[0]),
                            flags=be('I', d, q + 0x6C)[0])
            keymask = be('I', d, q + 0x70)[0]
        elif tag == 'BSP1':
            q = o
            b = dict(base_size=(be('f', d, q + 0x1C)[0], be('f', d, q + 0x18)[0]),   # JPABaseShape: Y at 0x18, X at 0x1C
                     list_flags=d[q + 0x44], shape=d[q + 0x24], dir_type=d[q + 0x25], rot_type=d[q + 0x26],
                     color_in_select=d[q + 0x30], blend=(d[q + 0x35], d[q + 0x36], d[q + 0x37]),
                     alpha_cmp=(d[q + 0x39], d[q + 0x3A], d[q + 0x3B], d[q + 0x3C], d[q + 0x3D]),
                     z=(d[q + 0x3F], d[q + 0x40], d[q + 0x41]), tex_idx=d[q + 0x4F], tex_anim_flags=d[q + 0x4C],
                     color_prm=rgba(be('I', d, q + 0x64)[0]), color_env=rgba(be('I', d, q + 0x68)[0]),
                     tiling=(fx(be('h', d, q + 0x88)[0]) * 10, fx(be('h', d, q + 0x8A)[0]) * 10),
                     tex_scroll=bool(d[q + 0x96]),
                     tex_static_trans=(fx(be('h', d, q + 0x80)[0]) * 10, fx(be('h', d, q + 0x82)[0]) * 10),
                     tex_static_scale=(fx(be('h', d, q + 0x84)[0]) * 10, fx(be('h', d, q + 0x86)[0]) * 10),
                     tex_scroll_rot=fx(be('h', d, q + 0x94)[0]), tex_inc_trans=(fx(be('h', d, q + 0x8C)[0]), fx(be('h', d, q + 0x8E)[0])),
                     color_anim_max=be('H', d, q + 0x5C)[0], prm_anim=None, env_anim=None, tex_idx_anim=None)
            if b['tex_anim_flags'] & 1:
                b['tex_idx_anim'] = list(d[q + be('H', d, q + 0x12)[0]: q + be('H', d, q + 0x12)[0] + d[q + 0x4E]])
            if d[q + 0x60] & 2 and b['color_anim_max']:
                b['prm_anim'] = color_table(d, q + be('H', d, q + 0x14)[0], d[q + 0x62], b['color_anim_max'])
            if d[q + 0x61] & 2 and b['color_anim_max']:
                b['env_anim'] = color_table(d, q + be('H', d, q + 0x16)[0], d[q + 0x63], b['color_anim_max'])
            r['bsp'] = b
        elif tag == 'ESP1':
            q = o; af = d[q + 0x1E]; sf = d[q + 0x4E]
            r['esp'] = dict(alpha_enable=bool(af & 1), alpha_sin=bool(af & 2),
                            alpha_in_timing=fx(be('h', d, q + 0x14)[0]), alpha_out_timing=fx(be('h', d, q + 0x16)[0]),
                            alpha_in=fx(be('h', d, q + 0x18)[0]), alpha_base=fx(be('h', d, q + 0x1A)[0]),
                            alpha_out=fx(be('h', d, q + 0x1C)[0]),
                            alpha_wave=(fx(be('h', d, q + 0x20)[0]), fx(be('h', d, q + 0x22)[0]), fx(be('h', d, q + 0x24)[0])),
                            scale_enable=bool(sf & 2), scale_diff_xy=bool(sf & 4),
                            scale_in_timing=fx(be('h', d, q + 0x36)[0]), scale_out_timing=fx(be('h', d, q + 0x38)[0]),
                            scale_in=(fx(be('h', d, q + 0x44)[0]), fx(be('h', d, q + 0x3A)[0])),
                            scale_out=(fx(be('h', d, q + 0x48)[0]), fx(be('h', d, q + 0x3E)[0])),
                            scale_out_rndm=fx(be('h', d, q + 0x34)[0]),
                            rot_enable=bool(d[q + 0x64]),
                            # JPADraw::initParticle: angle = rotateAngle x 32768 + randomSF x randomAngle x 65536 and
                            # speed = rotateSpeed x (1 + randomSpeed x randomRF) x 32768 in s16 units (65536 = 360 deg),
                            # i.e. half turns (x pi) for the angle and speed, whole turns (x 2 pi) for the random angle;
                            # the spin direction is + with the probability at 0x62, - otherwise
                            rot_angle=fx(be('h', d, q + 0x5A)[0]) * math.pi,
                            rot_speed=fx(be('h', d, q + 0x5C)[0]) * math.pi,
                            rot_speed_rndm=fx(be('h', d, q + 0x5E)[0]),
                            rot_angle_rndm=fx(be('h', d, q + 0x60)[0]) * 2 * math.pi,
                            rot_direction=fx(be('h', d, q + 0x62)[0]))
        elif tag == 'ETX1':
            q = o
            r['etx'] = dict(ind_mode=d[q + 0x10], ind_mtx=[fx(v) for v in be('6h', d, q + 0x12)],
                            ind_scale=2.0 ** be('b', d, q + 0x1E)[0], ind_tex=d[q + 0x1F], sub_tex=d[q + 0x20],
                            second_tex=d[q + 0x33] if d[q + 0x30] & 1 else -1)
        elif tag == 'SSP1':
            r['ssp'] = dict(present=True)
        elif tag == 'KFA1':
            kt = next((i for i in range(16) if keymask & (1 << i)), -1); keymask &= ~(1 << kt)
            n = d[o + 0x10]
            vals = be('%df' % (n * 4), d, o + 0x20)
            r['keys'].append(dict(type=kt, loop=bool(d[o + 0x12]), keys=[vals[i * 4:i * 4 + 4] for i in range(n)]))
        elif tag == 'FLD1':
            q = o
            r['fields'].append(dict(type=d[q + 0x0C], vel_type=d[q + 0x0E], cycle=d[q + 0x0F], mag=be('f', d, q + 0x14)[0],
                                    mag_rndm=be('f', d, q + 0x18)[0], max_dist=be('f', d, q + 0x1C)[0],
                                    pos=be('3f', d, q + 0x20), dir=be('3f', d, q + 0x2C), params=be('3f', d, q + 0x38),
                                    fade_in=fx(be('h', d, q + 0x44)[0]), fade_out=fx(be('h', d, q + 0x46)[0]),
                                    en_time=fx(be('h', d, q + 0x48)[0]), dis_time=fx(be('h', d, q + 0x4A)[0])))
        elif tag == 'TEX1':
            name = d[o + 0x0C:o + 0x20].split(b'\0')[0].decode('ascii', 'replace')
            r['textures'].append(dict(name=name, offset=o + 0x20, size=size - 0x20))
        o += size
    r['data'] = d
    return r

FIELD_NAMES = ['Gravity', 'Air', 'Magnet', 'Newton', 'Vortex', 'Random', 'Drag', 'Convection', 'Spin']
VOLUME_NAMES = ['Cube', 'Sphere', 'Cylinder', 'Torus', 'Point', 'Circle', 'Line']
SHAPE_NAMES = ['Point', 'Line', 'Billboard', 'Direction', 'DirectionCross', 'Stripe', 'StripeCross',
               'Rotation', 'RotationCross', 'DirBillboard', 'YBillboard']
KEY_NAMES = ['Rate', 'VolumeSize', 'VolumeSweep', 'VolumeMinRad', 'LifeTime', 'Moment', 'InitialVelOmni',
             'InitialVelAxis', 'InitialVelDir', 'Spread', 'Scale']
