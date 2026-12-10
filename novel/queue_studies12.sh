#!/usr/bin/env bash
# Studies 1 and 2 of STUDY_PLAN_improvements.md, run after repro_loso (LOSO PHOEBUS) and lodo_tuned have been started.
# Each stage waits for its inputs.  Re-runnable: every script skips folds whose output already exists.
cd "$(dirname "$0")/.."
export LOSO_ROOT="$PWD"; L=novel/logs; mkdir -p $L
cfg() { python -c "import json,sys;c=json.load(open('novel/run_configs/$1.json'));c.pop('protocol',None);[c.pop(k,None) for k in sys.argv[1:]];print(json.dumps(c))" "${@:2}"; }
log() { echo "[$(date +%H:%M)] $*"; }
par() { local n=$1; shift; for w in $(seq 0 $((n-1))); do "$@" --worker $w --n-workers $n & done; wait; }

# ── wait for the LOSO reproduction (fused output of 30 plants)
until [ "$(ls novel/results/repro_loso/fused_*.json 2>/dev/null | wc -l)" -ge 30 ]; do sleep 30; done
log "repro_loso fused"

# ── Study 2: hourly tree baselines under LOSO, with and without training-side cleaning
par 6 python novel/refit_trees.py --protocol loso > $L/trees_loso.log 2>&1
par 6 python novel/refit_trees.py --protocol loso --avail-lo 0.5 > $L/trees_loso_clean.log 2>&1
log "LOSO trees (all / clean) done"

# ── Study 2d: PHOEBUS LOSO trained without flagged days
for w in 0 1 2 3 4 5; do ZS_AVAIL_LO=0.5 python novel/zsnet.py --tag clean_loso --sites ALL --cfg "$(cfg phoebus_loso)" --worker $w --n-workers 6 > $L/clean_loso_w$w.log 2>&1 & done; wait
ZS_AVAIL_LO=0.5 python novel/fuse.py clean_loso > $L/fuse_clean_loso.log 2>&1
log "clean_loso done"

# ── Study 1: LODO.  Needs the six LODO-tuned settings files.
until [ "$(ls novel/results/lodo_tuned/done_*.json 2>/dev/null | wc -l)" -ge 6 ]; do sleep 30; done
log "lodo_tuned done"
python novel/lodo_base.py > $L/lodo_base.log 2>&1 &
par 6 python novel/refit_trees.py --protocol lodo > $L/trees_lodo.log 2>&1
par 6 python novel/refit_trees.py --protocol lodo --avail-lo 0.5 > $L/trees_lodo_clean.log 2>&1
for w in 0 1 2 3 4 5; do python novel/zsnet.py --tag repro_lodo2 --protocol lodo --cfg "$(cfg phoebus_lodo2)" --worker $w --n-workers 6 > $L/repro_lodo2_w$w.log 2>&1 & done; wait
par0() { for w in 0 1 2 3 4 5; do "$@" $w 6 & done; wait; }
par0 python novel/regbdt.py repro_lodo2 repro_lodo3 nowcast lodo_nowcast > $L/regbdt_repro_lodo3.log 2>&1
python novel/fuse.py repro_lodo3 > $L/fuse_repro_lodo3.log 2>&1
log "repro_lodo3 done"
for w in 0 1 2 3 4 5; do ZS_AVAIL_LO=0.5 python novel/zsnet.py --tag clean_lodo2 --protocol lodo --cfg "$(cfg phoebus_lodo2)" --worker $w --n-workers 6 > $L/clean_lodo2_w$w.log 2>&1 & done; wait
for w in 0 1 2 3 4 5; do ZS_AVAIL_LO=0.5 python novel/regbdt.py clean_lodo2 clean_lodo3 nowcast lodo_nowcast $w 6 & done > $L/regbdt_clean_lodo3.log 2>&1; wait
ZS_AVAIL_LO=0.5 python novel/fuse.py clean_lodo3 > $L/fuse_clean_lodo3.log 2>&1
wait
log "clean_lodo3 done"

# ── Study 1: forecasting, LOSO then LODO
par 6 python novel/fcbase.py > $L/fcbase.log 2>&1
par 6 python novel/fc_tuned.py --protocol loso > $L/fc_tuned_loso.log 2>&1
for w in 0 1 2 3 4 5; do python novel/zsfc.py --tag repro_fc --sites ALL --cfg "$(cfg phoebus_fc gbdt_params)" --worker $w --n-workers 6 > $L/repro_fc_w$w.log 2>&1 & done; wait
for w in 0 1 2 3 4 5; do python novel/regbdt.py repro_fc repro_fc3 forecast fc_tuned_loso $w 6 & done > $L/regbdt_repro_fc3.log 2>&1; wait
python novel/fusefc.py repro_fc3 > $L/fusefc_repro_fc3.log 2>&1
log "repro_fc3 done"
python novel/fcbase.py --protocol lodo > $L/fcbase_lodo.log 2>&1
par 6 python novel/fc_tuned.py --protocol lodo > $L/fc_tuned_lodo.log 2>&1
for w in 0 1 2 3 4 5; do python novel/zsfc.py --tag repro_fc_lodo --protocol lodo --cfg "$(cfg phoebus_fc_lodo)" --worker $w --n-workers 6 > $L/repro_fc_lodo_w$w.log 2>&1 & done; wait
for w in 0 1 2 3 4 5; do python novel/regbdt.py repro_fc_lodo repro_fc_lodo3 forecast fc_tuned_lodo $w 6 & done > $L/regbdt_repro_fc_lodo3.log 2>&1; wait
python novel/fusefc.py repro_fc_lodo3 fcbase_lodo > $L/fusefc_repro_fc_lodo3.log 2>&1
log "repro_fc_lodo3 done"
echo ALL DONE
