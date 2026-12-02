#!/usr/bin/env bash
# Build the ROCm-CUCtrl adapter-patched llama.cpp (HIP backend) from a clean tree.
#   scripts/build_llama_adapter.sh <llama.cpp source dir> [gfx arch] [jobs]
# Steps: apply the adapter (idempotent) -> cmake (GGML_HIP=ON, graphs off) -> llama-server.
# Everything stays inside <src>/build; the original llama.cpp checkout is not touched.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="${1:?usage: build_llama_adapter.sh <llama.cpp dir> [gfx arch] [jobs]}"
ARCH="${2:-gfx1151}"
JOBS="${3:-$(nproc)}"
HIPCC_DIR="$(dirname "$(command -v hipcc || echo /opt/rocm/bin/hipcc)")"
export PATH="$HIPCC_DIR:$PATH"
python3 "$ROOT/adapters/llama.cpp/apply_adapter.py" "$SRC"
CLANGXX="${CMAKE_HIP_COMPILER:-/opt/rocm/lib/llvm/bin/clang++}"
[ -x "$CLANGXX" ] || CLANGXX=/opt/rocm/llvm/bin/clang++
cmake -S "$SRC" -B "$SRC/build" -DGGML_HIP=ON -DAMDGPU_TARGETS="$ARCH" -DGPU_TARGETS="$ARCH" \
      -DGGML_HIP_GRAPHS=OFF -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_SERVER=ON \
      -DCMAKE_HIP_COMPILER="$CLANGXX" 2>&1 | tee "$SRC/cmake.log"
cmake --build "$SRC/build" --target llama-server -j "$JOBS" 2>&1 | tee "$SRC/build.log"
echo "llama-server: $SRC/build/bin/llama-server"
