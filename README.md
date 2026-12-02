# ROCm-CUCtrl

**Lightweight runtime Compute Unit controller for AMD GPUs (ROCm / HIP).**

Create, validate, switch and inspect CU-masked HIP streams at runtime – safely, with
readback verification and per-stage timing – and control integrated processes from a
small CLI. C ABI, plain C, no third-party dependencies, no kernel changes.

> **CU partitioning does not guarantee performance improvements.**
> This tool gives you control over *where* kernels may run. It does not make anything
> faster. On the reference APU a compute-bound kernel runs 2× slower on half the mask
> bits and a bandwidth-bound kernel is unaffected; the scheduling study that motivated
> this tool ended in **NO-GO** (research/negative_results.md). Use it to build and
> measure your own policies, not as an accelerator.

## Research purpose

**ROCm-CUCtrl** lets researchers adjust the compute units available to integrated HIP
workloads at runtime on supported AMD GPUs and verify the effective CU mask.
**ETRS** investigated when and how to make such adjustments to improve throughput
and latency for workloads sharing a GPU.

ETRS did not meet its performance target in the tested scenarios. ROCm-CUCtrl can
be used independently to test other scheduling policies. Researchers can compare
shared CUs, static partitions, and dynamic switching, then use a same-mask rebuild
as a control to measure the cost of switching. Mask readback confirms the applied
configuration, and per-stage timing shows where the switching overhead comes from. See the
[ETRS results](research/negative_results.md) and
[ROCm-CUCtrl measurements](research/experimental_evidence.md).

A milestone for the project is for an independent team to use ROCm-CUCtrl in its
own experiments and describe how it was used in the paper's *Implementation* section.

> We use ROCm-CUCtrl to dynamically adjust the compute units available to our HIP workloads on AMD GPUs.

The aim is for researchers to reuse the same control mechanism and reproduce
each other's experiments, much as [SpaceServe uses libsmctrl to apply its own
scheduling decisions on NVIDIA GPUs](https://papers.neurips.cc/paper_files/paper/2025/file/720e7ebc49c84252abc0754dddf80976-Paper-Conference.pdf#page=25).

## What it does

| Layer | You get |
|---|---|
| **Core** (`libcuctrl.so`) | capability query (`cuctrl_get_caps`), mask validation, managed CU-mask streams with the safe switch sequence *drain → create → readback-verify → commit → destroy*, a pre-allocated **stream pool** alternative, stage timings, explicit status codes |
| **Shim** (`libcuctrl_shim.so`) | per-process control channel (Unix socket, same-user only) and the **safe-point** executor your application calls between kernel submissions |
| **CLI** (`cuctrl`) | `doctor` (incl. a compute probe), `devices`, `list`, `status`, `set`, `reset`, `sham`, `benchmark` |
| **Adapter** | an 80-line optional patch for llama.cpp's HIP backend: inert unless `CUCTRL_SHIM` is set; no `LD_PRELOAD` |
| Examples / tests / bench | HIP kernel example, dual-process test, dual `llama-server` test, switch-cost benchmark (recreate vs pool vs sham, command→effective latency) |

## Verified on

| | |
|---|---|
| GPU | AMD Radeon 8060S (gfx1151 APU), 20 mask bits = 20 WGPs = 40 CUs |
| Runtime | ROCm 7.15 (HIP 71526333), Ubuntu 24.04, kernel 7.0.0 |
| llama.cpp | `311d4211`, `GGML_HIP=ON`, `GGML_HIP_GRAPHS=OFF` |
| Tests | 16 unit · 39 hardware · 31 dual-process · 44 dual-LLM checks, all passing; 6×40 benchmark switches, 0 failures, outputs bit-identical |

Everything else is untested – run `cuctrl doctor` on your machine (docs/compatibility.md).

Measured on the node above (research/experimental_evidence.md):

| | switch cost p50 (p99) | command→effective p50 | notes |
|---|---|---|---|
| A. recreate stream | **6.6 ms** (7.4) | 10.6 ms | create 4.4 + destroy 2.1 ms; mask change itself ≈ 0 (sham control) |
| B. pre-allocated pool | **0.2 µs** (sync fence) / **9.5 µs** (event fence) | 6.1 ms | 4.9 ms per pool entry up front; masks must be known in advance |

## Build

Requirements: ROCm with HIP runtime headers + `libamdhip64` (tested: 7.15), CMake ≥ 3.21,
a C compiler, ROCm's clang (`/opt/rocm/lib/llvm/bin/clang++`) for the HIP targets.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release     # -DROCM_PATH=/opt/rocm if non-standard
cmake --build build -j
export LD_LIBRARY_PATH=$PWD/build
./build/cuctrl doctor --probe                     # GPU, runtime, mask domain, hardware enforcement
./build/cuctrl_test_validate && ./build/cuctrl_test_hw
```

## Quick start

```bash
# terminal 1: a managed process (compute steps with a safe point between them)
LD_LIBRARY_PATH=build ./build/cuctrl_worker --step-ms 8 &
# terminal 2: control it
./build/cuctrl list
./build/cuctrl set --pid <pid> --mask 0x000003ff     # blocks until the switch executed; prints stage costs
./build/cuctrl status --pid <pid>                    # mask == readback == 0x3ff
./build/cuctrl reset --pid <pid>
./build/cuctrl benchmark --mode pool-event            # runs cuctrl_bench
```

Static per-process masking without any code: `ROC_GLOBAL_CU_MASK=0x3ff your_app`
(runtime environment variable; see docs/compatibility.md – undocumented, so check with
`cuctrl doctor`).

## CLI

```
cuctrl doctor [--probe]           GPU, runtime, CU-mask capability; --probe runs a compute kernel
                                  under full/half/single-bit masks to show hardware enforcement
cuctrl devices                    GPUs with mask width, physical and global mask
cuctrl list [--prune]             managed processes (pid, mode, mask, readback, switches, fails)
cuctrl status --pid N             full state incl. every attached slot
cuctrl set --pid N --mask 0x3ff [--force] [--dev N]
                                  switch (FORCE = rebuild the same mask, the sham control)
cuctrl reset --pid N [--dev N]    back to the full mask
cuctrl sham --pid N               rebuild the current mask
cuctrl benchmark [...]            exec cuctrl_bench (see --help)
```

Replies are one line of `key=value`; `set` prints `sync/create/readback/commit/destroy/
fence/total_us` and `cmd_to_effective_us`; errors are `ERR <status> <text>` and the exit
code is 1. Illegal masks are refused immediately (`0x0` → `-10`, bits above the width →
`-11`); a `set` on an application that is not submitting GPU work returns `-41 timeout`
after `CUCTRL_SET_TIMEOUT_MS` (default 5 s) – it never pretends to have switched.

## Integrate your own HIP application (C)

```c
#include "cuctrl.h"

static int rebind(void *old, void *stream, void *ud) {        /* called after the new stream is verified */
    hipblasSetStream((hipblasHandle_t) ud, (hipStream_t) stream);
    return 0;                                                 /* non-zero would veto the switch */
}

void *gpu_stream = NULL;                                      /* launch everything on *gpu_stream */
cuctrl_attach_opts_t o = { CUCTRL_MODE_RECREATE, /*initial*/ 0, NULL, 0 };
if (cuctrl_attach(0, &gpu_stream, rebind, my_hipblas_handle, &o) != CUCTRL_OK) { /* fall back */ }

for (;;) {                                                    /* your GPU submission thread */
    hipLaunchKernel(..., (hipStream_t) gpu_stream, ...);
    cuctrl_safe_point_dev(0);                                 /* executes a pending `cuctrl set` here */
}
```

Rules: attach once per stream slot, always launch on `*gpu_stream`, call the safe point
between submissions on the submitting thread, keep the slot memory alive (or
`cuctrl_detach_slot`). Full semantics: docs/api.md. Python: `examples/hip_basic/cuctrl_ctypes.py`
(Core via ctypes) and plain sockets for the channel.

## llama.cpp integration

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp && git checkout 311d4211
/path/ROCm-CUCtrl/scripts/build_llama_adapter.sh "$PWD" gfx1151
export LD_LIBRARY_PATH=/path/ROCm-CUCtrl/build CUCTRL_SHIM=/path/ROCm-CUCtrl/build/libcuctrl_shim.so
./build/bin/llama-server -m MODEL.gguf -ngl 99 -c 2048 -np 1 --port 8081
cuctrl set --pid $(pgrep -x llama-server) --mask 0x3ff        # while a request is generating
python3 /path/ROCm-CUCtrl/examples/dual_llm/run_dual.py --server "$PWD/build/bin/llama-server" \
        --shim "$CUCTRL_SHIM" --cuctrl /path/ROCm-CUCtrl/build/cuctrl --model MODEL.gguf
```

Two servers controlled independently with disjoint halves (`0x3ff` / `0xffc00`), switched
mid-generation and back, produced bit-identical outputs in every trial (44/44 checks).
Details and what the adapter does *not* cover: adapters/llama.cpp/README.md.

## Benchmark

```bash
scripts/run_bench.sh results/bench 40      # recreate | pool | pool-event | sham | via-socket
```

Reports p50/p95/p99 for every stage, the step-time stall at the boundary and the
command→effective latency (request arriving at a random point inside a step). JSON per
configuration; `research/results/run/bench/` holds the reference run.

## How it differs from existing tools

| | ROCm-CUCtrl | HIP runtime API | `ROC_GLOBAL_CU_MASK` | kfd-vgpu (AMD-AIM) | amd-hami-core | libsmctrl |
|---|---|---|---|---|---|---|
| vendor | AMD | AMD | AMD | AMD | HAMi | NVIDIA |
| dynamic switch of a running app | **yes** (safe point) | no (new stream only) | no | per-container policy, not per step | no | per its paper |
| validation + readback guard | **yes** | – | – | – | – | ? |
| per-process, authenticated channel + CLI | **yes** | – | env only | k8s/DaemonSet | k8s | – |
| kernel patches | none | none | none | **required** | none | none |
| resource | CU mask per stream | CU mask per stream | CU mask per process | VRAM + CU + queue priority per container | memory per pod | SM + memory partition |

See research/RELATED_PROJECTS.md for sources and the "no first-ever claims" note.

## Known limitations (short list – docs/limitations.md has the rest)

* Only applications that integrate a safe point can be switched; an idle application
  cannot (`ERR -41`). `LD_PRELOAD` is not used and would not be enough.
* Mechanism A destroys the old stream (rebind everything that holds it; no
  `hipMallocAsync` on the managed stream). Mechanism B needs the mask set up front.
* One 32-bit mask word (≤ 32 mask bits); one GPU/runtime/llama.cpp revision validated;
  Linux only (Unix sockets); same-user control only.
* Historical ETRS-001 figures are not this tool's performance data.

## Research background

The mechanism was extracted from ETRS-001, a study of runtime CU re-partitioning between
two LLM instances on an APU. Gate 01 established that switching is real, cheap and correct
(360 logged switches, 0 failures, bit-identical outputs); Gate 02 ended in **NO-GO** for
the scheduler (shared CUs beat exclusive halves on all five workloads; the oracle lost
18.5 % goodput) because CU masks do not partition memory bandwidth. This repository keeps
that negative result (research/negative_results.md), audits the historical assets
(research/ASSET_AUDIT.md), surveys related projects (research/RELATED_PROJECTS.md) and
documents the pre-release review (research/OPEN_SOURCE_AUDIT.md). Fresh measurements of
this tool: research/experimental_evidence.md, raw (sanitised) logs in research/results/.

## Repository layout

```
include/cuctrl.h          C ABI (Core + Shim)
src/core/cuctrl.c         caps, validation, managed streams (recreate), pool, timing
src/shim/cuctrl_shim.c    control channel (Unix socket), safe points, slot bookkeeping
src/cli/main.cpp          cuctrl CLI (+ compute probe kernel, hipcc)
adapters/llama.cpp/       apply_adapter.py, cuctrl_adapter.patch, README.md
examples/hip_basic/       cuctrl_basic (Core only), cuctrl_worker (managed process), cuctrl_ctypes.py
examples/dual_llm/        run_dual.py – two llama-server instances switched mid-generation
examples/common/          workload.h – compute-bound step kernel + calibration helpers
tests/unit/               test_validate.c (no GPU)
tests/hardware/           test_hw.cpp (39 checks), test_dual.py (31 checks)
benchmarks/               bench_switch.cpp
scripts/                  run_all.sh, run_bench.sh, build_llama_adapter.sh, sanitize_results.sh
docs/                     architecture, api, compatibility, limitations, research_background
research/                 ASSET_AUDIT, RELATED_PROJECTS, OPEN_SOURCE_AUDIT,
                          experimental_evidence, negative_results, results/ (sanitised)
```

## Contributing

Small, safe, measurable, reusable. Keep the Core free of application knowledge, keep the
dependency list at "HIP runtime + pthread", add a hardware check for every new behaviour,
and report negative results too (CONTRIBUTING.md). Hardware tests print PASS/FAIL/SKIP
per check; if you have no AMD GPU, mark them `pending` rather than guessing.

## License

MIT (LICENSE). The llama.cpp adapter patch is a derivative of llama.cpp (MIT) and keeps
its notice; ROCm is used, not redistributed (THIRD_PARTY.md).
