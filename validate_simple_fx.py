"""Compile VS/PS of standalone MME .fx files (bti2pmx / jpa2pmx output) with glslang's HLSL front end."""
import re, subprocess, sys, glob, tempfile, os
def strip(s):
    s = re.sub(r'#define STATES.*', '', s); s = re.sub(r'#define PASS_STATES.*', '', s)
    s = re.sub(r'technique.*', '', s)
    s = re.sub(r'<\s*(?:string|bool|float)[^<>]*>', '', s)
    s = re.sub(r'texture2D\s+\w+\s*;', '', s)
    s = re.sub(r'(sampler2D\s+\w+)\s*=\s*sampler_state\s*\{[^}]*\};', r'\1;', s)
    return s
ok = bad = 0
for fx in sys.argv[1:]:
    src = strip(open(fx).read())
    t = tempfile.NamedTemporaryFile('w', suffix='.hlsl', delete=False); t.write(src); t.close()
    for e, st in (('VS', 'vert'), ('PS', 'frag')):
        r = subprocess.run(['glslangValidator', '-D', '-V', '--hlsl-dx9-compatible', '-e', e, '-S', st, t.name, '-o', '/dev/null'], capture_output=True, text=True)
        if r.returncode: bad += 1; print('FAIL', os.path.basename(fx), e, r.stdout[-800:])
        else: ok += 1
print('compiled OK:', ok, 'failed:', bad)
