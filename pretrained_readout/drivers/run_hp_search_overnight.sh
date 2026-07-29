#!/bin/bash
# Overnight HP search for the factorized readouts (single / onoff / threeway),
# V1 monkey N & F. 6 studies spread over 3 free GPUs (0, 1, 6), 2 studies each,
# balanced (one fast `single` + one heavier study per GPU). The 3 GPUs run in
# parallel; each GPU runs its 2 studies sequentially. Then aggregate.
#
# Launch detached (survives disconnect):
#   cd .../scripts
#   setsid bash run_hp_search_overnight.sh > ../logs/hpsearch_driver.log 2>&1 < /dev/null &
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-python}"
LOG="${LOG:-$ROOT/logs}"
NTRIALS="${NTRIALS:-300}"
mkdir -p "$LOG"
cd "$ROOT" || exit 1

echo "[$(date '+%F %T')] === HP search overnight start (pid $$), n_trials=$NTRIALS ==="

run_jobs () {   # $1=gpu, rest = readout:monkey pairs
    local gpu=$1; shift
    for job in "$@"; do
        local ro=${job%%:*} mk=${job##*:}
        echo "[$(date '+%F %T')] >> start $ro $mk (gpu $gpu)"
        $PY search_klindt_readout.py --area V1 --monkey $mk --readout $ro --gpu $gpu \
            --n-trials $NTRIALS > "$LOG/hpsearch_${ro}_${mk}.log" 2>&1
        echo "[$(date '+%F %T')] << done  $ro $mk (gpu $gpu, exit $?)"
    done
}

run_jobs 0 single:monkeyN   onoff:monkeyF    &
run_jobs 1 single:monkeyF   threeway:monkeyN &
run_jobs 6 onoff:monkeyN    threeway:monkeyF &
wait

echo "[$(date '+%F %T')] all searches done; aggregating..."
$PY aggregate_hp_search.py --area V1 --monkeys monkeyN monkeyF \
    > "$LOG/hpsearch_aggregate.log" 2>&1
echo "[$(date '+%F %T')] === HP SEARCH OVERNIGHT COMPLETE ==="
echo "  summary json: $ROOT/models/encoding_cnns/klindt_vs_baseline_readout/hpsearch_summary_V1.json"
echo "  table:        $LOG/hpsearch_aggregate.log"
