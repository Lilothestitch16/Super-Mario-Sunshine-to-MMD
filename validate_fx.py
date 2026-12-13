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
common = open(os.path.join(root, 'fx/sub/SMS_Common.fxsub')).read()
ok = bad = 0
for sub in sorted(glob.glob(os.path.join(root, 'fx/sub/[0-9]*.fxsub'))):
    code = strip(common + '\n' + open(sub).read())
    P = re.search(r'SMS_VSOUT (M\d+_)VS', code).group(1)
    with tempfile.NamedTemporaryFile('w', suffix='.hlsl', delete=False) as t:
        t.write(code); fn = t.name
    for entry, stage in ((P + 'VS', 'vert'), (P + 'PS', 'frag')):
        r = subprocess.run(['glslangValidator', '-D', '-V', '-e', entry, '-S', stage, fn, '-o', '/dev/null'], capture_output=True, text=True)
        if r.returncode: bad += 1; print('FAIL', os.path.basename(sub), entry, r.stdout[-1500:])
        else: ok += 1
print(root, 'compiled OK:', ok, 'failed:', bad)
