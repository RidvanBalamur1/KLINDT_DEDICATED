#!/bin/bash
# Detached driver: train ON/OFF/Mixed (#2) readout for V1 monkey N & F in
# parallel (GPU 1 / GPU 6), then run the full 4-way comparison on test.
# Launch with setsid+nohup so it survives SSH disconnect (see relaunch cmd).
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-python}"
LOG="${LOG:-$ROOT/logs}"
mkdir -p "$LOG"
cd "$ROOT" || exit 1

echo "[$(date '+%F %T')] === threeway pipeline start (pid $$) ==="

$PY train_encoding_klindt_readout.py --area V1 --monkey monkeyN --readout threeway \
    --gpu 1 --epochs 200 --patience 30 > "$LOG/klindt_threeway_V1_monkeyN.log" 2>&1 &
PID_N=$!
$PY train_encoding_klindt_readout.py --area V1 --monkey monkeyF --readout threeway \
    --gpu 6 --epochs 200 --patience 30 > "$LOG/klindt_threeway_V1_monkeyF.log" 2>&1 &
PID_F=$!

wait $PID_N; echo "[$(date '+%F %T')] monkeyN training done (exit $?)"
wait $PID_F; echo "[$(date '+%F %T')] monkeyF training done (exit $?)"

echo "[$(date '+%F %T')] running 4-way comparison on test..."
$PY compare_klindt_vs_baseline_readout.py --area V1 --monkeys monkeyN monkeyF --gpu 1 \
    > "$LOG/klindt_compare_V1.log" 2>&1
echo "[$(date '+%F %T')] comparison done (exit $?)"
echo "[$(date '+%F %T')] === pipeline complete ==="
