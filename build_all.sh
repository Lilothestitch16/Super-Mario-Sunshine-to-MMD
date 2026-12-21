#!/bin/sh
# Rebuild every converted asset in this package from the original game files.
# usage: sh tools/build_all.sh <folder with the .bmd/.bmt/.btk/.bti/scene.bin files> <outdir>
set -e
IN=${1:-.}; OUT=${2:-out}; T=$(dirname "$0")
f() { ls "$IN/$1" "$IN"/*-"$1" 2>/dev/null | head -1; }   # exact name, optionally with a "<prefix>-" upload hash
conv() { name=$1; shift; src=$(f "$name.bmd"); if [ -n "$src" ]; then python3 "$T/bmd2mmd.py" "$src" "$OUT/$name" --name "$name" "$@"; fi; }
conv map
opt() { o=$1; p=$(f "$2"); [ -n "$p" ] && echo "$o $p"; true; }     # an optional --bmt/--btk only when the file is there
conv sky $(opt --bmt sky.bmt) $(opt --btk sky.btk)
conv sea $(opt --btk sea.btk)
conv seaindirect $(opt --btk seaindirect.btk)
conv kibako $(opt --bmt kibako.bmt)
conv belldolpic --kalpha-morph 0
conv monumentshine --kalpha-morph 0
for n in democannon basket dptmontefence dptweathercock manhole palmleaf palmnormal \
         super_rock super_rock_down back_nozzle_item batu_sign billboardsun bottle_large bottle_short \
         chip_shine_model1 coin coin_blue coin_red shine shine_empty; do conv $n; done
for b in wave flagmonte flagredsun flagwhite; do
  src=$(f "$b.bti"); [ -z "$src" ] && continue
  mkdir -p /tmp/bti_build && cp "$src" /tmp/bti_build/$b.bti
  python3 "$T/bti2png.py" /tmp/bti_build/$b.bti -o "$OUT/bti"
  if [ $b = wave ]; then python3 "$T/wave2pmx.py" /tmp/bti_build/$b.bti "$OUT/bti_pmx"      # TMapObjWave grid + shader
  else python3 "$T/bti2pmx.py" /tmp/bti_build/$b.bti -o "$OUT/bti_pmx"; fi
done
# every texture of every .bmd/.bdl/.bmt and .bti as .dds with the mip levels it has in the game
python3 "$T/bmd2dds.py" "$IN" -o "$OUT/textures" || true
for e in democannon_a democannon_b democannon_c democannon_d democannon_e ms_pinna_funsui; do
  src=$(f "$e.jpa"); [ -n "$src" ] && python3 "$T/jpa2pmx.py" "$src" -o "$OUT/effects" --bake
done
# joint animations: converted only when the matching model is present (bck2vmd checks the skeleton)
for a in "$IN"/*.bck; do
  [ -e "$a" ] || continue
  base=$(basename "$a" .bck); base=${base#*-}; mdl=${base%_*}
  for cand in "$base" "$mdl"; do
    m=$(f "$cand.bmd"); [ -n "$m" ] || continue
    mkdir -p "$OUT/motions"
    python3 "$T/bck2vmd.py" "$m" "$a" "$OUT/motions/$base.vmd" || true
    break
  done
done
sc=$(f scene.bin)
# flags at their scene.bin size (the game builds each flag's grid from its scale); before scene2pmx so placements link to them
[ -n "$sc" ] && python3 "$T/flags2pmx.py" "$sc" "$OUT"
# the fountains scene.bin places, one copy per placement with its position/rotation/scale built in (before scene2pmx links them)
[ -n "$sc" ] && python3 "$T/jpaplace.py" "$sc" "$IN" "$OUT" --bake
[ -n "$sc" ] && python3 "$T/scene2pmx.py" "$sc" "$OUT/scene" --models "$OUT"
[ -n "$sc" ] && python3 "$T/scene2morph.py" "$sc" "$OUT/scene" --models "$OUT"
# the game's sun models (model.bmd/.btk, glow.bmd/.btk/.brk, sun_lensfx.bmd): SUN_DIR, else a folder of them next to the inputs
SUN_DIR=${SUN_DIR:-$( [ -n "$(f sun_lensfx.bmd)" ] && dirname "$(f sun_lensfx.bmd)" )}
[ -n "$sc" ] && python3 "$T/sun2pmx.py" "$sc" "$OUT" ${SUN_TEXTURE:+--texture "$SUN_TEXTURE"} ${SUN_DIR:+--sun-dir "$SUN_DIR"}
# MMD project with every placed model; set PMM_ROOT to the Windows folder of the package for absolute paths
[ -n "$sc" ] && python3 "$T/scene2pmm.py" "$sc" "$OUT" "$OUT/delfino_plaza.pmm" ${PMM_ROOT:+--root "$PMM_ROOT"}
