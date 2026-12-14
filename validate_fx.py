"""Strip D3D9-effect-only syntax and compile every material VS/PS with glslang's HLSL front end."""
import re, sys, os, subprocess, glob, tempfile
def strip(src):
    src = re.sub(r'technique\s+\w+\s*<.*?>\s*\{(?:[^{}]|\{[^{}]*\})*\}', '', src, flags=re.S)
    src = re.sub(r'technique\s+\w+\s*<[^>]*>\s*\{\s*\}', '', src)
    src = re.sub(r'texture2D\s+\w+\s*<[^>]*>\s*;', '', src)
    src = re.sub(r'texture\s+\w+\s*:\s*OFFSCREENRENDERTARGET\s*<.*?>\s*;', '', src, flags=re.S)
    src = re.sub(r'(sampler2D\s+\w+)\s*=\s*sampler_state\s*\{.*?\};', r'\1;', src, flags=re.S)
    src = re.sub(r'(\b(?:float|float2|float3|float4|float4x4)\s+\w+\s*(?::\s*\w+\s*)?)<[^;]*?>\s*(=|;)', r'\1\2', src)
    src = re.sub(r'#define SMS_CULL_\w+ \w+', '', src)
    return src
root = sys.argv[1]
# optional: force every bone to one billboard mode (SMS_BB_STANDARD ...) to compile that path
force = sys.argv[2] if len(sys.argv) > 2 else None
common = open(os.path.join(root, 'fx/sub/SMS_Common.fxsub')).read()
bbs = glob.glob(os.path.join(root, 'fx/*_billboard.fxsub'))
bbdef = open(bbs[0]).read() if bbs else ''
if force:
    bbdef = re.sub(r'(#define SMS_BB_\w+\s+)SMS_BB_\w+', r'\1' + force, bbdef)
ok = bad = 0
for sub in sorted(glob.glob(os.path.join(root, 'fx/sub/[0-9]*.fxsub'))):
    code = strip(common + '\n' + bbdef + '\n' + open(sub).read())
    P = re.search(r'SMS_VSOUT (M\d+_(?:\d+_)?)VS', code).group(1)
    with tempfile.NamedTemporaryFile('w', suffix='.hlsl', delete=False) as t:
        t.write(code); fn = t.name
    for entry, stage in ((P + 'VS', 'vert'), (P + 'PS', 'frag'), (P + 'ZVS', 'vert'), ('SMS_ZPS', 'frag')):
        r = subprocess.run(['glslangValidator', '-D', '-V', '-e', entry, '-S', stage, fn, '-o', '/dev/null'], capture_output=True, text=True)
        if r.returncode: bad += 1; print('FAIL', os.path.basename(sub), entry, r.stdout[-1500:])
        else: ok += 1
print(root, force or 'default modes', 'compiled OK:', ok, 'failed:', bad)
