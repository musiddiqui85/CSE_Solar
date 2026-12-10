#!/usr/bin/env bash
# Study 9a: models trained and scored on downloaded weather (ERA5 reanalysis; ECMWF IFS archived forecasts) instead of
# on-site sensors.  Inputs from novel/study9_build.py.  Same protocols, configs and tuned settings as the reproduction.
cd "$(dirname "$0")/.."
export LOSO_ROOT="$PWD" PYTHONIOENCODING=utf-8; L=novel/logs
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
cfg() { python -c "import json,sys;c=json.load(open('novel/run_configs/$1.json'));c.pop('protocol',None);print(json.dumps(c))"; }
nf() { ls novel/results/$1/fused_*.json 2>/dev/null | wc -l; }
for src in era5 ifs; do
  export ZS_DATA="$PWD/novel/data_wx/$src"
  for p in lodo loso; do
    for w in 0 1 2 3 4 5; do python novel/refit_trees.py --protocol $p --tag wx_${src}_trees_$p --worker $w --n-workers 6 > $L/wx_${src}_trees_${p}_w$w.log 2>&1 & done; wait
  done
  log "$src trees done"
  if [ "$(nf wx_${src}_lodo3)" -lt 30 ]; then
    for w in 0 1 2 3 4 5; do python novel/zsnet.py --tag wx_${src}_lodo2 --protocol lodo --cfg "$(cfg phoebus_lodo2)" --worker $w --n-workers 6 > $L/wx_${src}_lodo2_w$w.log 2>&1 & done; wait
    for w in 0 1 2 3 4 5; do python novel/regbdt.py wx_${src}_lodo2 wx_${src}_lodo3 nowcast lodo_nowcast $w 6 > $L/regbdt_wx_${src}_w$w.log 2>&1 & done; wait
    python novel/fuse.py wx_${src}_lodo3 > $L/fuse_wx_${src}_lodo3.log 2>&1
  fi
  log "$src PHOEBUS LODO done"
  if [ "$(nf wx_${src}_loso)" -lt 30 ]; then
    for w in 0 1 2 3 4 5; do python novel/zsnet.py --tag wx_${src}_loso --sites ALL --cfg "$(cfg phoebus_loso)" --worker $w --n-workers 6 > $L/wx_${src}_loso_w$w.log 2>&1 & done; wait
    python novel/fuse.py wx_${src}_loso > $L/fuse_wx_${src}_loso.log 2>&1
  fi
  log "$src PHOEBUS LOSO done"
done
log "ALL DONE"
