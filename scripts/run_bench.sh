#!/usr/bin/env bash
# Runs the switch-cost benchmark matrix on the local (AMD) node and writes JSON + logs.
#   scripts/run_bench.sh [results_dir] [switches]
# Requires a built tree (cmake --build build) and an idle GPU (other GPU load skews timings).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$ROOT/results/bench}"
N="${2:-40}"
mkdir -p "$OUT"
export LD_LIBRARY_PATH="$ROOT/build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
B="$ROOT/build/cuctrl_bench"
echo "node: $(hostname)  date: $(date -u +%FT%TZ)  switches: $N"
for cfg in "recreate" "pool" "pool-event" "recreate --sham" "recreate --via-socket" "pool-event --via-socket"; do
  name="$(echo "$cfg" | tr ' ' '_')"
  echo "== $cfg =="
  "$B" --mode $cfg --switches "$N" --json "$OUT/bench_$name.json" > "$OUT/bench_$name.log" 2>&1 || echo "   (cuctrl_bench exit $?)"
  grep -v cuctrl.pid= "$OUT/bench_$name.log" | grep -e '^switches=' -e '^baseline' -e '^total_us' -e '^create_us' -e '^destroy_us' -e '^fence_us' -e '^cmd_eff' -e '^stall_ms' -e '^observed'
done
