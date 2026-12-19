"""DDS writer for GX textures, with full mip chains.

CMPR (GX's S3TC variant) is transcoded block-for-block to DXT1, so no
re-compression loss: GX stores 2x2 sub-blocks per 8x8 tile with big-endian
endpoints and MSB-first indices; DXT1 wants linear 4x4 blocks, little-endian
endpoints and LSB-first indices.  Levels the game didn't ship are generated with
a 2x2 box filter that weights colour by alpha (so transparent texels, stored black, don't darken cut-out edges)
(and DXT1-encoded with a simple min/max-axis fitter for CMPR).
Every other GX format becomes 32-bit A8R8G8B8 with mips.
"""
import struct
import numpy as np
import gxtex

DDSD = 0x1 | 0x2 | 0x4 | 0x1000 | 0x20000          # caps|height|width|pixelformat|mipmapcount
CAPS = 0x1000 | 0x8 | 0x400000                       # texture|complex|mipmap


def _header(w, h, mips, linear_size, pf):
    flags = DDSD | (0x80000 if pf[1] == 0x4 else 0x8)  # linearsize for compressed, pitch otherwise
    hdr = struct.pack('<4sIIIIIII', b'DDS ', 124, flags, h, w, linear_size, 0, mips)
    hdr += b'\0' * 44
    hdr += struct.pack('<II4sIIIII', *pf)
    hdr += struct.pack('<IIIII', CAPS if mips > 1 else 0x1000, 0, 0, 0, 0)
    return hdr


PF_DXT1 = (32, 0x4, b'DXT1', 0, 0, 0, 0, 0)
PF_ARGB = (32, 0x41, b'\0\0\0\0', 32, 0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000)


def mip_count(w, h):
    return int(np.floor(np.log2(max(w, h)))) + 1


def level_size_gx(fmt, w, h):
    bw, bh, bpp = gxtex.FMT[fmt]
    W = (w + bw - 1) // bw * bw; H = (h + bh - 1) // bh * bh
    return W * H * bpp // 8


def _pair(x, y):
    """average two pixel rows/columns, colour weighted by alpha: a transparent texel (DXT1/CMPR store it black)
    adds its transparency but not its colour, so cut-out edges don't darken in the smaller levels"""
    wx, wy = x[..., 3:] / 255.0, y[..., 3:] / 255.0
    s = wx + wy
    rgb = np.where(s > 0, (x[..., :3] * wx + y[..., :3] * wy) / np.maximum(s, 1e-6), (x[..., :3] + y[..., :3]) / 2)
    return np.concatenate([rgb, (x[..., 3:] + y[..., 3:]) / 2], -1)


def downsample(img):
    """next mip level: 2x2 box filter, colour weighted by alpha (see _pair)"""
    h, w = img.shape[:2]
    a = img.astype(np.float32)
    if h > 1 and h % 2 == 0: a = _pair(a[0::2], a[1::2])
    if w > 1 and w % 2 == 0: a = _pair(a[:, 0::2], a[:, 1::2])
    return np.clip(a + 0.5, 0, 255).astype(np.uint8)


def downsample_plain(img):
    """the filter used before alpha weighting (kept to recognise levels it generated, see ddsmips.py)"""
    h, w = img.shape[:2]
    a = img.astype(np.float32)
    if h > 1: a = (a[0::2] + a[1::2]) / 2 if h % 2 == 0 else a
    if w > 1: a = (a[:, 0::2] + a[:, 1::2]) / 2 if w % 2 == 0 else a
    return np.clip(a + 0.5, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ CMPR -> DXT1
_REV = np.zeros(256, np.uint8)
for _i in range(256):  # reverse order of the four 2-bit fields in a byte
    _REV[_i] = ((_i & 3) << 6) | (((_i >> 2) & 3) << 4) | (((_i >> 4) & 3) << 2) | ((_i >> 6) & 3)


def cmpr_to_dxt1(data, off, w, h):
    W = (w + 7) // 8 * 8; H = (h + 7) // 8 * 8
    raw = np.frombuffer(data, np.uint8, W * H // 2, off).reshape(H // 8, W // 8, 2, 2, 8)
    blk = raw.transpose(0, 2, 1, 3, 4).reshape(H // 4, W // 4, 8).copy()
    blk[..., [0, 1, 2, 3]] = blk[..., [1, 0, 3, 2]]      # endpoints BE -> LE
    blk[..., 4:] = _REV[blk[..., 4:]]                       # index bit order
    bh, bw = max(1, (h + 3) // 4), max(1, (w + 3) // 4)
    return blk[:bh, :bw].tobytes()


def dxt1_encode(img):
    """Small DXT1 encoder: endpoints from min/max along the block's principal axis."""
    h, w = img.shape[:2]
    H = (h + 3) // 4 * 4; W = (w + 3) // 4 * 4
    p = np.zeros((H, W, 4), np.float32)
    p[:h, :w] = img
    if h < H: p[h:, :w] = p[h - 1:h, :w]
    if w < W: p[:, w:] = p[:, w - 1:w]
    b = p.reshape(H // 4, 4, W // 4, 4, 4).transpose(0, 2, 1, 3, 4).reshape(-1, 16, 4)
    rgb = b[..., :3]; alpha = b[..., 3]
    mean = rgb.mean(1, keepdims=True)
    cov = np.einsum('nki,nkj->nij', rgb - mean, rgb - mean)
    axis = np.linalg.eigh(cov)[1][..., -1]
    proj = np.einsum('nki,ni->nk', rgb - mean, axis)
    lo = rgb[np.arange(len(b)), proj.argmin(1)]; hi = rgb[np.arange(len(b)), proj.argmax(1)]

    def q565(c):
        c = np.clip(np.round(c), 0, 255).astype(np.uint32)
        return ((c[:, 0] >> 3) << 11) | ((c[:, 1] >> 2) << 5) | (c[:, 2] >> 3)
    c0 = q565(hi); c1 = q565(lo)
    transparent = (alpha < 128).any(1)
    # 4-colour mode needs c0 > c1, 3-colour+transparent needs c0 <= c1
    sw = np.where(transparent, c0 > c1, c0 < c1)
    c0, c1 = np.where(sw, c1, c0), np.where(sw, c0, c1)
    four = (c0 > c1) & ~transparent
    eq = (c0 == c1) & ~transparent
    pal0 = gxtex.rgb565(c0)[:, :3].astype(np.float32); pal1 = gxtex.rgb565(c1)[:, :3].astype(np.float32)
    pal = np.stack([pal0, pal1,
                    np.where(four[:, None], (2 * pal0 + pal1) / 3, (pal0 + pal1) / 2),
                    np.where(four[:, None], (pal0 + 2 * pal1) / 3, -1e9)], 1)
    d = ((rgb[:, :, None, :] - pal[:, None, :, :]) ** 2).sum(-1)
    idx = d.argmin(-1)
    idx = np.where(transparent[:, None] & (alpha < 128), 3, idx)
    idx = np.where(eq[:, None], 0, idx).astype(np.uint32)
    bits = (idx.reshape(-1, 4, 4) << (np.arange(4, dtype=np.uint32) * 2)).sum(-1).astype(np.uint8)
    out = np.zeros((len(b), 8), np.uint8)
    out[:, 0] = c0 & 255; out[:, 1] = c0 >> 8; out[:, 2] = c1 & 255; out[:, 3] = c1 >> 8
    out[:, 4:] = bits
    return out.tobytes()


def rgba_to_dds(path, img):
    """Writes an RGBA uint8 image (h, w, 4) as A8R8G8B8 with a full alpha-weighted mip chain."""
    img = np.ascontiguousarray(img, np.uint8); h, w = img.shape[:2]
    full = mip_count(w, h); levels = []; last = None
    for i in range(full):
        lw, lh = max(1, w >> i), max(1, h >> i)
        cur = img if i == 0 else downsample(last)[:lh, :lw]
        levels.append(cur[..., [2, 1, 0, 3]].tobytes()); last = cur
    with open(path, 'wb') as fp:
        fp.write(_header(w, h, full, w * 4, PF_ARGB))
        for l in levels:
            fp.write(l)
    return dict(format='A8R8G8B8', mips=full)


# ------------------------------------------------------------------ main entry
def gx_to_dds(path, data, tex, palette=None, game_mips_only=False):
    """tex: dict with fmt,w,h,data_off,mips. Writes a DDS with a full mip chain (the game's levels as stored, the
    rest generated), or with game_mips_only exactly the levels the texture has in the game (no generated ones)."""
    fmt, w, h = tex['fmt'], tex['w'], tex['h']
    full = mip_count(w, h)
    game_levels = max(1, min(tex.get('mips', 1), full))
    if game_mips_only:
        full = game_levels
    levels = []; off = tex['data_off']; last = None
    for i in range(full):
        lw, lh = max(1, w >> i), max(1, h >> i)
        if i < game_levels:
            img = gxtex.decode(data, off, fmt, lw, lh, palette)
            payload = cmpr_to_dxt1(data, off, lw, lh) if fmt == 14 else None
            off += level_size_gx(fmt, lw, lh)
        else:
            img = downsample(last)[:lh, :lw]
            payload = dxt1_encode(img) if fmt == 14 else None
        if payload is None:
            payload = img[..., [2, 1, 0, 3]].tobytes()        # BGRA
        levels.append(payload); last = img
    if fmt == 14:
        pf = PF_DXT1; ls = len(levels[0])
    else:
        pf = PF_ARGB; ls = w * 4
    with open(path, 'wb') as fp:
        fp.write(_header(w, h, full, ls, pf))
        for l in levels:
            fp.write(l)
    return dict(format='DXT1' if fmt == 14 else 'A8R8G8B8', mips=full, game_mips=game_levels)
