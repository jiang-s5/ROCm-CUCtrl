# Contributing

Guiding principle: **Small, Safe, Measurable, Reusable.** One thing done well – runtime CU
control for HIP – not a GPU management platform.

## Ground rules

1. **Keep the Core application-agnostic.** Anything that knows about ggml/llama.cpp, PyTorch,
   etc. goes under `adapters/`. The Core depends on the HIP runtime and libc only; the Shim
   adds pthread and Unix sockets.
2. **No silent failures.** Every new path returns a `cuctrl_status_t`; every switch logs its
   stage timings unless `CUCTRL_LOG=0`.
3. **Never hide GPU synchronisation cost.** If a path waits for the GPU, report the wait in
   `cuctrl_switch_stats_t`.
4. **Every behaviour gets a hardware check** in `tests/hardware/` (print PASS/FAIL/SKIP per
   check). If you have no AMD GPU, add the check anyway and mark the run `pending` in your
   PR – do not report results you did not measure.
5. **Report negative results.** A measurement that shows a mechanism is *not* faster is as
   welcome as a positive one (see research/negative_results.md).
6. **No unverified claims.** "First", "only", "faster than X" need a citation or a
   reproducible benchmark in `research/results/`.
7. **Security**: no world-writable files, no cross-user control, no `LD_PRELOAD`, no
   privileged operations. New environment variables are documented in docs/api.md.

## Development flow

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
./build/cuctrl_test_validate                 # no GPU needed
./build/cuctrl doctor --probe && ./build/cuctrl_test_hw && python3 tests/hardware/test_dual.py --build build
scripts/run_bench.sh /tmp/bench 40           # before/after any change to the switch path
```

Before sending a change to `src/core` or `src/shim`, run `scripts/run_all.sh` and paste the
PASS/FAIL summary (not the raw logs) into the PR. Keep the public C ABI backward compatible
or bump `CUCTRL_ABI_VERSION` and say so.

## Code style

C: 4-space indentation, `cuctrl_` prefix for public symbols, `static` for everything else,
no allocations in the safe-point fast path. C++ (HIP targets): the same, kernels in
`examples/common/workload.h` style. Python: stdlib only, Python 3.8+, no tabs.
Line endings: LF (`.gitattributes`).

## What is out of scope

Dashboards, web UIs, databases, schedulers, AI agents, resource prediction, Kubernetes
integration, kernel patches, NVIDIA support. Pull requests adding these will be declined.
