#!/usr/bin/env bash
# Full validation matrix on an AMD GPU node (build first: cmake -S . -B build && cmake --build build -j).
#   scripts/run_all.sh [results_dir]
#   LLAMA_SERVER=/path/llama-server MODEL=/path/model.gguf scripts/run_all.sh   # adds the llama.cpp test
# Writes environment facts (no hostnames), test logs, benchmark JSON and SHA-256 of sources/binaries.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="$ROOT/build"
OUT="${1:-$ROOT/results/run}"
export LD_LIBRARY_PATH="$BUILD${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p "$OUT"
B="$BUILD"

{
  echo "date_utc: $(date -u +%FT%TZ)"
  echo "kernel:   $(uname -srm)"
  echo "os:       $(. /etc/os-release && echo "$PRETTY_NAME")"
  echo "gpu:      $(rocminfo 2>/dev/null | grep -e 'Marketing Name' -e '^ *Name: *gfx' | head -n 2 | sed 's/^ *//' | tr '\n' ';')"
  echo "glibc:    $(ldd --version | head -n 1)"
  echo "gcc:      $(gcc --version | head -n 1)"
  echo "cmake:    $(cmake --version | head -n 1)"
  HIPCC_V="$("${ROCM_PATH:-/opt/rocm}/bin/hipcc" --version 2>/dev/null | head -n 1 || true)"
  CLANG_V="$("${ROCM_PATH:-/opt/rocm}/lib/llvm/bin/clang++" --version 2>/dev/null | head -n 1 || true)"
  echo "hip:      ${HIPCC_V:-hipcc not found}"
  echo "clang:    ${CLANG_V:-clang++ not found}"
} > "$OUT/environment.txt"

echo "== unit";        "$B/cuctrl_test_validate" | tee "$OUT/unit.txt"
echo "== doctor";      "$B/cuctrl" doctor --probe | tee "$OUT/doctor.txt"
echo "== basic";       "$B/cuctrl_basic" | tee "$OUT/basic.txt"
echo "== ctypes";      python3 "$ROOT/examples/hip_basic/cuctrl_ctypes.py" "$B/libcuctrl.so" | tee "$OUT/ctypes.txt"
echo "== hardware";    "$B/cuctrl_test_hw" --long-switches 60 2>&1 | tee "$OUT/test_hw.txt"
echo "== dual";        python3 "$ROOT/tests/hardware/test_dual.py" --build "$B" --out "$OUT/test_dual.json" 2>&1 | tee "$OUT/test_dual.txt"
echo "== bench";       bash "$ROOT/scripts/run_bench.sh" "$OUT/bench" 40 2>&1 | tee "$OUT/bench.txt"
if [ -n "${LLAMA_SERVER:-}" ] && [ -n "${MODEL:-}" ]; then
  echo "== llama.cpp"
  python3 "$ROOT/examples/dual_llm/run_dual.py" --server "$LLAMA_SERVER" --model "$MODEL" \
      --shim "$B/libcuctrl_shim.so" --cuctrl "$B/cuctrl" --out "$OUT/dual_llm.json" --trials 3 2>&1 | tee "$OUT/dual_llm.txt"
fi

{
  cd "$ROOT"
  find include src examples benchmarks tests adapters scripts CMakeLists.txt -type f | sort | xargs sha256sum
  echo "-- binaries (relative to build/)"
  (cd "$BUILD" && sha256sum cuctrl libcuctrl.so.0.1.0 libcuctrl_shim.so.0.1.0 cuctrl_bench cuctrl_test_hw)
} > "$OUT/sha256.txt"
echo "results in $OUT"
