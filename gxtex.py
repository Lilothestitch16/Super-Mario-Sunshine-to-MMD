"""GameCube/Wii (GX) texture decoders -> RGBA numpy arrays."""
import numpy as np

# format id: (block w, block h, bits per pixel)
FMT = {0: (8, 8, 4), 1: (8, 4, 8), 2: (8, 4, 8), 3: (4, 4, 16), 4: (4, 4, 16),
       5: (4, 4, 16), 6: (4, 4, 32), 8: (8, 8, 4), 9: (8, 4, 8), 10: (4, 4, 16), 14: (8, 8, 4)}
NAMES = {0: 'I4', 1: 'I8', 2: 'IA4', 3: 'IA8', 4: 'RGB565', 5: 'RGB5A3', 6: 'RGBA8',
         8: 'C4', 9: 'C8', 10: 'C14X2', 14: 'CMPR'}


def _x5(v): return (v << 3) | (v >> 2)
def _x6(v): return (v << 2) | (v >> 4)


def rgb565(v):
    v = v.astype(np.uint32)
    return np.stack([_x5((v >> 11) & 31), _x6((v >> 5) & 63), _x5(v & 31), np.full_like(v, 255)], -1)


def rgb5a3(v):
    v = v.astype(np.uint32)
    op = (v & 0x8000) != 0
    r = np.where(op, _x5((v >> 10) & 31), ((v >> 8) & 15) * 17)
    g = np.where(op, _x5((v >> 5) & 31), ((v >> 4) & 15) * 17)
    b = np.where(op, _x5(v & 31), (v & 15) * 17)
    a3 = (v >> 12) & 7
    a = np.where(op, 255, (a3 << 5) | (a3 << 2) | (a3 >> 1))
    return np.stack([r, g, b, a], -1)


def ia8(v):
    v = v.astype(np.uint32)
    i = v & 255; a = v >> 8
    return np.stack([i, i, i, a], -1)


def untile(pix, bw, bh, W, H, w, h):
    """pix: (nblocks, bh*bw, C) in block order -> (h, w, C)."""
    bx, by = W // bw, H // bh
    a = pix.reshape(by, bx, bh, bw, -1).transpose(0, 2, 1, 3, 4).reshape(H, W, -1)
    return a[:h, :w]


def decode(data, off, fmt, w, h, palette=None):
    bw, bh, bpp = FMT[fmt]
    W = (w + bw - 1) // bw * bw; H = (h + bh - 1) // bh * bh
    nb = (W // bw) * (H // bh)
    size = W * H * bpp // 8
    raw = np.frombuffer(data, np.uint8, size, off)
    if fmt in (0, 8):  # I4 / C4
        n = np.stack([raw >> 4, raw & 15], -1).reshape(nb, 64)
        if fmt == 0:
            i = (n * 17).astype(np.uint32)
            pix = np.stack([i, i, i, i], -1)
        else:
            pix = palette[n]
    elif fmt in (1, 9):  # I8 / C8
        n = raw.reshape(nb, 32)
        if fmt == 1:
            i = n.astype(np.uint32); pix = np.stack([i, i, i, i], -1)
        else:
            pix = palette[n]
    elif fmt == 2:  # IA4
        n = raw.reshape(nb, 32).astype(np.uint32)
        i = (n & 15) * 17; a = (n >> 4) * 17
        pix = np.stack([i, i, i, a], -1)
    elif fmt in (3, 4, 5, 10):
        v = raw.view('>u2').reshape(nb, 16)
        if fmt == 3: pix = ia8(v)
        elif fmt == 4: pix = rgb565(v)
        elif fmt == 5: pix = rgb5a3(v)
        else: pix = palette[v & 0x3FFF]
    elif fmt == 6:  # RGBA8: 32 bytes AR, then 32 bytes GB
        b = raw.reshape(nb, 2, 16, 2).astype(np.uint32)
        a, r = b[:, 0, :, 0], b[:, 0, :, 1]
        g, bl = b[:, 1, :, 0], b[:, 1, :, 1]
        pix = np.stack([r, g, bl, a], -1)
    elif fmt == 14:  # CMPR: 8x8 block = 2x2 DXT1 sub-blocks
        sb = raw.reshape(nb, 4, 8)
        c0 = sb[..., 0].astype(np.uint32) << 8 | sb[..., 1]
        c1 = sb[..., 2].astype(np.uint32) << 8 | sb[..., 3]
        p0 = rgb565(c0).astype(np.int32); p1 = rgb565(c1).astype(np.int32)
        four = (c0 > c1)[..., None]
        p2 = np.where(four, (2 * p0 + p1) // 3, (p0 + p1) // 2)
        p3 = np.where(four, (p0 + 2 * p1) // 3, 0)
        p3[..., 3] = np.where(four[..., 0], 255, 0)
        pal = np.stack([p0, p1, p2, p3], -2)  # nb,4,4(colors),4(rgba)
        idx = sb[..., 4:8]  # nb,4,4 rows
        shifts = np.array([6, 4, 2, 0], np.uint8)
        ix = (idx[..., None] >> shifts) & 3  # nb,4,4rows,4cols
        # straightforward gather
        sub = pal[np.arange(nb)[:, None, None, None], np.arange(4)[None, :, None, None], ix]  # nb,4,4,4,rgba
        # assemble 8x8: sub-block order TL, TR, BL, BR
        blk = sub.reshape(nb, 2, 2, 4, 4, 4).transpose(0, 1, 3, 2, 4, 5).reshape(nb, 64, 4)
        pix = blk
    else:
        raise NotImplementedError('GX texture format %d' % fmt)
    return untile(np.asarray(pix), bw, bh, W, H, w, h).astype(np.uint8)


def read_palette(data, off, fmt, count):
    v = np.frombuffer(data, '>u2', count, off)
    if fmt == 0: return ia8(v)
    if fmt == 1: return rgb565(v)
    return rgb5a3(v)
