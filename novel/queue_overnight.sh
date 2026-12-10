#!/usr/bin/env bash
# Overnight queue: Studies 3, 4, 5, 7 and 8, started after queue_studies12.sh prints ALL DONE.
# Study 6 (TabPFN / Chronos-2) is not run: on this CPU one fold would take hours (see novel/logs/overnight.log header).
# Study 9 needs external weather downloads and is not run.
cd "$(dirname "$0")/.."
export LOSO_ROOT="$PWD" PYTHONIOENCODING=utf-8; L=novel/logs
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
cfg() { python -c "import json,sys;c=json.load(open('novel/run_configs/$1.json'));c.pop('protocol',None);c.update(json.loads(sys.argv[1]));print(json.dumps(c))" "$2"; }
nfused() { ls novel/results/$1/fused_*.json 2>/dev/null | wc -l; }

until grep -q "ALL DONE" $L/queue_studies12.log 2>/dev/null; do sleep 60; done
log "studies 1-2 queue finished; starting overnight queue"

# ── reports of Studies 1, 2 and the fusion-level Studies 3, 4, 5 (light; run beside the first compute block)
  python novel/study2.py > $L/study2.log 2>&1
  python novel/study3_ladder.py > $L/study3.log 2>&1
  python novel/study45.py > $L/study45.log 2>&1
  log "reports 1-5 written" ) &
REPORTS=$!

# ── Study 8: two more seeds of PHOEBUS, LOSO
for sd in 1 2; do
  if [ "$(nfused seed${sd}_loso)" -lt 30 ]; then
    for w in 0 1 2 3 4 5; do python novel/zsnet.py --tag seed${sd}_loso --sites ALL --cfg "$(cfg phoebus_loso "{\"seed\": $sd}")" --worker $w --n-workers 6 > $L/seed${sd}_loso_w$w.log 2>&1 & done; wait $(jobs -p | grep -v "^$REPORTS$")
    python novel/fuse.py seed${sd}_loso > $L/fuse_seed${sd}_loso.log 2>&1
  fi
  log "seed $sd LOSO done"
done
# ── Study 8: two more seeds of PHOEBUS, LODO (members, then the tuned GBDT expert, then fusion)
for sd in 1 2; do
  if [ "$(nfused seed${sd}_lodo3)" -lt 30 ]; then
    for w in 0 1 2 3 4 5; do python novel/zsnet.py --tag seed${sd}_lodo2 --protocol lodo --cfg "$(cfg phoebus_lodo2 "{\"seed\": $sd}")" --worker $w --n-workers 6 > $L/seed${sd}_lodo2_w$w.log 2>&1 & done; wait $(jobs -p | grep -v "^$REPORTS$")
    for w in 0 1 2 3 4 5; do python novel/regbdt.py seed${sd}_lodo2 seed${sd}_lodo3 nowcast lodo_nowcast $w 6 > $L/regbdt_seed${sd}_w$w.log 2>&1 & done; wait $(jobs -p | grep -v "^$REPORTS$")
    python novel/fuse.py seed${sd}_lodo3 > $L/fuse_seed${sd}_lodo3.log 2>&1
  fi
  log "seed $sd LODO done"
done
wait $REPORTS 2>/dev/null

# ── Study 7 (skipped if it already finished during the day)
[ -f novel/results/study7/7c_summary.csv ] || python novel/study7_modality.py > $L/study7.log 2>&1
log "study 7 done"

# ── Study 8a: XGBoost with 48 trials, two objectives under LODO, mean objective under LOSO
for obj in mean robust; do
  for w in 0 1 2 3 4 5; do python novel/tune_wide.py --protocol lodo --trials 48 --objective $obj --worker $w --n-workers 6 > $L/xgbwide_lodo_${obj}_w$w.log 2>&1 & done; wait
  log "xgb wide LODO $obj done"
done
for w in 0 1 2 3 4 5; do python novel/tune_wide.py --protocol loso --trials 48 --objective mean --worker $w --n-workers 6 > $L/xgbwide_loso_mean_w$w.log 2>&1 & done; wait
log "xgb wide LOSO done"

# ── Study 8c: PHOEBUS hyper-parameter search on the development plants, then the winner once on all 30 plants
python novel/phoebus_search.py --n 16 --workers 6 > $L/phoebus_search.log 2>&1
if [ -f novel/run_configs/phoebus_loso_searched.json ] && [ "$(nfused searched_loso)" -lt 30 ]; then
  C=$(python -c "import json;print(json.dumps(json.load(open('novel/run_configs/phoebus_loso_searched.json'))))")
  for w in 0 1 2 3 4 5; do python novel/zsnet.py --tag searched_loso --sites ALL --cfg "$C" --worker $w --n-workers 6 > $L/searched_loso_w$w.log 2>&1 & done; wait
  python novel/fuse.py searched_loso > $L/fuse_searched_loso.log 2>&1
fi
log "study 8c done"

python novel/study8_report.py > $L/study8.log 2>&1
python novel/study3_ladder.py > $L/study3.log 2>&1          # again, now that every forecasting run exists
log "ALL DONE"
