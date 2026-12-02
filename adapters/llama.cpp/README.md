# llama.cpp adapter (HIP backend)

A ~45-line, optional patch to `ggml/src/ggml-cuda/common.cuh` that lets a llama-server
process be controlled by ROCm-CUCtrl:

* On the first `stream(device)` call (the GPU submission thread) the adapter `dlopen()`s
  `libcuctrl_shim.so` (path from `CUCTRL_SHIM`) and calls `cuctrl_attach()`, which
  creates a **CU-mask managed stream**, verifies its mask by readback, writes the handle
  into the context's stream slot and rebinds the device's hipBLAS/cuBLAS handle.
* Every later `stream()` call runs `cuctrl_safe_point_dev(device)` – one atomic load when
  nothing is pending, the actual switch (on this thread, between kernel submissions)
  when a `cuctrl set` is waiting.
* Without `CUCTRL_SHIM` set, the adapter is inert: the stock stream is returned.

No `LD_PRELOAD`, no CMake change, no change to model loading or the KV cache. The
adapter is only compiled under `GGML_USE_HIP` (the CUDA/NVIDIA build is untouched).

## Requirements

| Component | Verified |
|---|---|
| llama.cpp | commit `311d4211bf1611ff7ca6b67035a4a07c79766efc` (`common.cuh` has 1711 lines there) |
| backend | `GGML_HIP=ON`, `GGML_HIP_GRAPHS=OFF` |
| runtime | ROCm 7.15 (HIP 71526333), gfx1151 (Radeon 8060S) |
| ROCm-CUCtrl | `libcuctrl.so` + `libcuctrl_shim.so` + `cuctrl` from `cmake --build build` |

Other llama.cpp revisions may work if the four anchors in `apply_adapter.py` still
exist exactly once; the script refuses to write otherwise.

## Build

```bash
# 1. clean source tree (do not patch a tree that carries other local modifications)
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp && git checkout 311d4211
# 2. apply the adapter + build llama-server (HIP)
/path/to/ROCm-CUCtrl/scripts/build_llama_adapter.sh "$PWD" gfx1151
# -> $PWD/build/bin/llama-server ; the untouched file is kept as common.cuh.cuctrl_orig
```

`cuctrl_adapter.patch` is the equivalent unified diff for review (`git apply` also works
on a clean tree); `apply_adapter.py` is the recommended path because it verifies anchors.

## Run

```bash
export LD_LIBRARY_PATH=/path/to/ROCm-CUCtrl/build:$LD_LIBRARY_PATH   # libcuctrl.so.0
export CUCTRL_SHIM=/path/to/ROCm-CUCtrl/build/libcuctrl_shim.so
export CUCTRL_INITIAL_MASK=0x000fffff        # optional; default = full mask
export CUCTRL_MODE=recreate                  # or `pool` (see below)
./build/bin/llama-server -m MODEL.gguf -ngl 99 -c 2048 -np 1 --port 8081
```

The server log must contain `stream: cuctrl dev=0 rc=0 (CU-mask managed stream active)`.
Then, from any shell of the same user:

```bash
cuctrl list                                   # pid, mode, mask, readback, switches, fails
cuctrl set  --pid <pid> --mask 0x3ff          # blocks until the switch executed; prints stage costs
cuctrl set  --pid <pid> --mask 0xffc00        # other half (disjoint from 0x3ff on a 20-bit device)
cuctrl reset --pid <pid>                      # back to the full mask
cuctrl status --pid <pid>                     # readback must equal the requested mask
```

Two servers started this way are independent processes with independent sockets.

### Mechanism choice

* `CUCTRL_MODE=recreate` (default): each switch drains the stream, creates a replacement
  with the new mask, verifies it, rebinds hipBLAS, destroys the old stream (~6.7 ms on
  gfx1151 at a quiet boundary; the in-flight kernel drain is reported separately as `sync_us`).
* `CUCTRL_MODE=pool`: pre-created streams for `CUCTRL_POOL_MASKS` (default
  `0x000fffff,0x000003ff,0x000ffc00`); a switch is a fence + pointer swap (0.2–10 µs).
  `cuctrl set` to a mask outside the pool is refused with `ERR -40`.

## Verify

```bash
python3 /path/to/ROCm-CUCtrl/examples/dual_llm/run_dual.py \
    --server "$PWD/build/bin/llama-server" --model MODEL.gguf \
    --shim /path/to/ROCm-CUCtrl/build/libcuctrl_shim.so \
    --cuctrl /path/to/ROCm-CUCtrl/build/cuctrl --out results/dual_llm.json
```

It runs two servers, switches A→`0x3ff` / B→`0xffc00` at token 32 and back at token 64
while both are generating, and requires: HTTP 200, all tokens delivered, output
**bit-identical** to a no-switch baseline, readback == requested mask for every switch,
`fails=0`, independence, and refusal of illegal masks.

## What the adapter does *not* do

* It does not manage `stream(device, n)` for `n != curr_stream_no` (the extra ggml
  streams used by some multi-stream paths); it manages the stream every ggml CUDA/HIP op
  uses via `stream()`, which is what `llama-server -np 1` exercises.
* It does not make `GGML_HIP_GRAPHS=ON` safe: a switch is refused with `CUCTRL_E_CAPTURE`
  while a graph is being captured, but graph *launch* on a replacement stream was only
  validated with the standalone HIP test, not with llama.cpp graphs enabled.
* It does not change the numerics: identical outputs were verified for every switch in
  the integration test (the mask changes scheduling, not arithmetic).
