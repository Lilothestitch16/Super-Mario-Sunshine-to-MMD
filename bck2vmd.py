"""bck2vmd: J3D joint animation (.bck) -> MMD motion (.vmd) for a model converted with bmd2mmd.

Every frame of the BCK is evaluated (J3D Hermite keys), the animated joint world matrices are
composed exactly as J3D does, and each PMX bone gets the VMD translation/rotation that makes
MMD's skinning reproduce them (Z mirrored, same scale as bmd2mmd).  VMD bones can't scale:
joints with scale tracks get per-axis vertex-morph keys "<joint>_sx/_sy/_sz" (weight 1 - s),
which bmd2mmd adds to the PMX with --scale-morphs.

usage: bck2vmd.py model.bmd anim.bck out.vmd [--scale 0.125] [--model-name NAME] [--bmt X.bmt]
"""
import struct, math, argparse, os
import numpy as np
import j3d, j3danim

S = np.diag([1.0, 1.0, -1.0])


def sjis(s, n):
    b = s.encode('shift_jis', 'replace')[:n]
    return b + b'\0' * (n - len(b))


def mat_to_quat(R):
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        w = 0.25 * s; x = (R[2, 1] - R[1, 2]) / s; y = (R[0, 2] - R[2, 0]) / s; z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / s; x = 0.25 * s; y = (R[0, 1] + R[1, 0]) / s; z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / s; x = (R[0, 1] + R[1, 0]) / s; y = 0.25 * s; z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / s; x = (R[0, 2] + R[2, 0]) / s; y = (R[1, 2] + R[2, 1]) / s; z = 0.25 * s
    q = np.array([x, y, z, w]); return q / np.linalg.norm(q)


def quat_to_mat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def local_matrix(srt):
    (sx, sy, sz), (rx, ry, rz), t = srt
    j = dict(scale=(1.0, 1.0, 1.0), rot=(rx, ry, rz), trans=t)   # scale handled separately (morphs)
    return j3d.joint_local(j), (sx, sy, sz)


def evaluate(anim, joint, frame):
    a = anim['joints'][joint]
    g = lambda ax, c: j3danim.hermite(a[ax][c], frame)
    return ((g('X', 'scale'), g('Y', 'scale'), g('Z', 'scale')),
            (g('X', 'rot'), g('Y', 'rot'), g('Z', 'rot')),
            (g('X', 'trans'), g('Y', 'trans'), g('Z', 'trans')))


def solve(bmd, anim, scale):
    """Returns per frame: list of (bone name, t(3), q(4)) and scale per joint."""
    nj = len(bmd.joints)
    if len(anim['joints']) != nj:
        raise SystemExit('BCK animates %d joints but the model has %d: this animation belongs to another model.'
                         % (len(anim['joints']), nj))
    rest_w = bmd.joint_world
    rest_pos = [S @ w[:3, 3] * scale for w in rest_w]
    frames = []
    for fr in range(anim['duration'] + 1):
        W = [None] * nj; scl = [None] * nj
        for j in range(nj):
            L, scl[j] = local_matrix(evaluate(anim, j, fr))
            p = bmd.joint_parent[j]
            W[j] = L if p < 0 else W[p] @ L
        G = [None] * nj; keys = []
        for j in range(nj):
            D = W[j] @ np.linalg.inv(rest_w[j])
            Dm = np.eye(4); Dm[:3, :3] = S @ D[:3, :3] @ S; Dm[:3, 3] = S @ D[:3, 3] * scale
            Tb = np.eye(4); Tb[:3, 3] = rest_pos[j]
            G[j] = Dm @ Tb
            p = bmd.joint_parent[j]
            Gp = np.eye(4) if p < 0 else G[p]
            local = np.linalg.inv(Gp) @ G[j]
            offset = rest_pos[j] - (rest_pos[p] if p >= 0 else 0)
            t = local[:3, 3] - offset
            q = mat_to_quat(local[:3, :3])
            keys.append((bmd.joints[j]['name'], t, q))
        frames.append((keys, scl))
    return frames


def write_vmd(path, model_name, frames, scale_morph_joints):
    bone_keys = []
    for fr, (keys, _) in enumerate(frames):
        for name, t, q in keys:
            bone_keys.append((name, fr, t, q))
    morph_keys = []
    for fr, (keys, scl) in enumerate(frames):
        for j, name in scale_morph_joints:
            for ax, s in zip('xyz', scl[j]):
                morph_keys.append(('%s_s%s' % (name, ax), fr, 1.0 - s))
    interp = bytes([20, 20, 0, 0, 20, 20, 20, 20, 107, 107, 107, 107, 107, 107, 107, 107] * 4)
    with open(path, 'wb') as fp:
        fp.write(sjis('Vocaloid Motion Data 0002', 30)); fp.write(sjis(model_name, 20))
        fp.write(struct.pack('<I', len(bone_keys)))
        for name, fr, t, q in bone_keys:
            fp.write(sjis(name, 15)); fp.write(struct.pack('<I3f4f', fr, *t, *q)); fp.write(interp)
        fp.write(struct.pack('<I', len(morph_keys)))
        for name, fr, w in morph_keys:
            fp.write(sjis(name, 15)); fp.write(struct.pack('<If', fr, w))
        fp.write(struct.pack('<III', 0, 0, 0))   # camera, light, self-shadow


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bmd'); ap.add_argument('bck'); ap.add_argument('vmd')
    ap.add_argument('--scale', type=float, default=0.125)
    ap.add_argument('--model-name'); ap.add_argument('--bmt')
    a = ap.parse_args()
    bmd = j3d.BMD(a.bmd)
    anim = j3danim.parse_bck(a.bck)
    frames = solve(bmd, anim, a.scale)
    scaled = [(j, bmd.joints[j]['name']) for j in range(len(bmd.joints))
              if any(abs(s - 1) > 1e-4 for fr in frames for s in fr[1][j])]
    name = a.model_name or os.path.splitext(os.path.basename(a.bmd))[0]
    write_vmd(a.vmd, name, frames, scaled)
    print('%s: %d frames x %d bones -> %s%s' % (os.path.basename(a.bck), len(frames), len(bmd.joints), a.vmd,
          ('; scale morph keys for ' + ', '.join(n for _, n in scaled)) if scaled else ''))


if __name__ == '__main__':
    main()
