# Experimental evidence — ROCm-CUCtrl v0.1.0 (fresh measurements, 2026-12-02)

All numbers below were produced by **this** tool's code on the validation node and are
stored, sanitised, under `research/results/run/` (logs, JSON, SHA-256 of sources and
binaries). Reproduce with `scripts/run_all.sh` (optionally `LLAMA_SERVER=… MODEL=…`).
They are **not** the historical ETRS-001 numbers (see negative_results.md for those).

Environment: Radeon 8060S / gfx1151 (20 mask bits = 20 WGPs = 40 CUs), ROCm 7.15
(HIP 71526333), Ubuntu 24.04, kernel 7.0.0-38, gcc 13.3, ROCm clang; llama.cpp `311d4211`
HIP build with the adapter; model Qwen3-0.6B BF16.

## 1. Capability and mask semantics (`cuctrl doctor --probe` → `doctor.txt`)

| Probe | Result |
|---|---|
| CU-mask API | supported; create + readback verified; `mask_width=20`, `phys_mask=0x000fffff`, `multiProcessorCount=20` |
| `0xffffffff` → readback | `0x000fffff` — silently truncated |
| `0x00000000` → readback | `0x000fffff` — **silently becomes full** |
| `0x00100000` (bit 20) → readback | `0x000fffff` — **silently becomes full** |
| `0x00055555` (alternating) | accepted unchanged |
| compute-bound kernel, full / half / single-WGP | 18.58 ms / 36.97 ms (**×1.99**) / 348.5 ms (**×18.76**) → hardware-enforced |
| bandwidth-bound copy kernel (probe, earlier same day) | full 235 GB/s, half **237 GB/s**, 4 WGPs 221 GB/s, 1 WGP 63 GB/s → **mask does not limit memory bandwidth** |

## 2. Switch cost — mechanism A vs. B (`cuctrl_bench`, 40 switches per row, `bench/*.json`)

Workload: compute-bound step ≈ 6.6 ms at full / 12.9 ms at half (×1.97); switches at the
step boundary with no in-flight work (`sync_us` ≈ 0.2 µs). Every run: `fails=0`,
`readback_all_match=1`, `checksum_identical=1`.

| Configuration | total p50 / p95 / p99 (µs) | create p50 | destroy p50 | fence p50 | stall p50 / p99 (ms) |
|---|---|---|---|---|---|
| **A recreate** | **6632 / 7374 / 7441** | 4394 | 2096 | – | 6.7 / 7.5 |
| A recreate + **sham** (same mask, FORCE) | 6831 / 7536 / 7637 | – | – | – | 6.9 / 7.7 |
| **B pool, sync fence** | **0.2 / 0.2 / 0.3** | – | – | – | 0.0 / 0.1 |
| **B pool, event fence** | **9.5 / 16.1 / 24.6** | – | – | 9.4 | ≈0 / 0.0 |
| A recreate, request via socket | 6754 / 7195 / 7781 | | | | 7.1 / 8.6 |
| B pool-event, request via socket | 0.3 / 1.0 / 1.1 | | | | 0.3 / 2.6 |

* Sham ≈ real switch ⇒ the mask change itself costs nothing; the whole cost is stream
  creation + destruction (same conclusion as the historical Gate-02 sham control).
* Pool creation: 3 streams = 14.7 ms up front (`test_hw.txt`), i.e. ≈ 4.9 ms per entry;
  afterwards a switch is 0.2 µs (host waits for the old stream) or 9.5 µs (event fence,
  host does not wait).
* In-flight work: with a ~8 ms step still running when the switch starts, `sync_us`
  was 6.5 ms in `cuctrl_basic` (the switch waits for **your** kernels first).

**Command→effective latency** (request sent at a random point inside the step; executed
at the next safe point):

| Configuration | p50 / p95 / p99 (µs) |
|---|---|
| A recreate via socket | 10570 / 16658 / 17756 |
| B pool-event via socket | 6056 / 12473 / 13302 |

The remaining time is the wait for the step boundary (uniform over a 6.6–12.9 ms step),
not the switch. Historical file-poll implementation: p50 67 ms (100 ms poll).

## 3. Correctness and safety (`test_hw.txt`, 39 checks, all PASS)

Covered: validation (0, out-of-range), create readback, switch full→half→full with
bit-identical results, handle changes, sham, NOOP, **in-flight work drained** (`sync_us`
1.1–4.0 ms when a step is running), `NO_VALIDATE 0xffffffff → E_READBACK` and
`0x0 → E_READBACK` with the old stream kept, commit refusal → `E_COMMIT` rollback,
stream usable afterwards, capture guard → `E_CAPTURE`, pool creation, **cross-stream data
dependency honoured with sync and event fences** (0 wrong values), pool `E_NOT_FOUND`,
**HIP graph captured on one pool stream launched on another → correct**, 60-switch loop
bit-identical (total p50 5.96 ms, p99 7.63 ms), shim attach / `switch_now` / detach.

## 4. Two managed processes (`test_dual.txt`, 31 checks, all PASS)

Worker A (recreate) and B (pool {full, low, high}) controlled through the CLI: independent
switches to disjoint halves (A `0x3ff`, B `0xffc00`), readbacks, in-process observation of
the new mask, bit-identical results across switches, illegal masks refused (`ERR -10/-11`)
without changing state (`fails=0`), pool `ERR -40`, unknown pid error, concurrent `set`
on both, unattached device refused immediately, client killed mid-wait → server unaffected
(next `set` OK), reset, sham (pool → NOOP, recreate → real rebuild), stale socket after
`SIGKILL` flagged and pruned, graceful `SIGTERM` removes the socket.

## 5. llama.cpp integration (`dual_llm.txt`, 44 checks, all PASS)

Two `llama-server` processes started with `CUCTRL_SHIM=…libcuctrl_shim.so`; both attach
(loading creates three contexts, two are destroyed and detach; the inference context keeps
one slot). Baselines deterministic and identical across instances. Three trials with
concurrent requests on A and B, switching A→`0x3ff` / B→`0xffc00` at token 32 and back to
full at token 64 while generating:

| Metric | Value |
|---|---|
| switches / failures (A and B) | 6 + 6 / **0** |
| readback == requested | 12 / 12 |
| output vs. no-switch baseline | **bit-identical, 6/6 requests** |
| switch total_us p50 / p95 / p99 (two servers sharing the GPU) | 7955 / 8715 / 8920 µs |
| command→effective p50 / p95 / p99 | 9998 / 14873 / 16790 µs |
| token-timing stall (max ITL around the switch − median ITL) p50 / p99 | 13.9 / 14.9 ms (baseline ITL ≈ 8.2 ms) |

Idle-server semantics: `cuctrl set` with no GPU work in flight → `ERR -41` after the
timeout (honest, mask unchanged); illegal masks refused immediately even when idle;
`set`/`reset` while a request runs → OK, output still bit-identical.

## 6. Unit tests (`unit.txt`, 16 checks)

Pure validation logic (physical domain, zero/range/global rejections, discontiguous
accepted) and `strerror` – no GPU required.
