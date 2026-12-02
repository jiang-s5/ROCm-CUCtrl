# Negative results (preserved on purpose)

A tool that only collects positive results is not a research tool. These findings are kept
verbatim in spirit so that nobody re-runs the same experiments expecting a different answer.

## N1 — ETRS-001 Gate 02: **NO-GO** for the two-state CU-partition scheduler

Source: `<ETRS-001 dir>/gate02/decision_report.md` (historical, frozen criteria,
2026-12-02). Numbers below are *historical* (file-poll control mechanism) and are quoted
only as evidence about the hardware, not as this tool's performance.

| Item | Result |
|---|---|
| Frozen GO bar | ≥ 3 % net goodput gain for the oracle vs the best static baseline **and** S1 ≥ S0 on the workloads |
| Oracle (perfect-foresight) replay, 150 switches | net gain **−18.5 %** (goodput), 0 failed switches, bit-identical |
| Static S0 (shared 20 CU) vs S1 (exclusive 10+10), 5 workloads | **S0 ≥ S1 on all five**: tps −8 % … −30 %, ITL p99 +7 % … +44 % for S1 |
| Workloads | decode-only, prefill+decode, mixed, interference-heavy |
| Switch cost (historical mechanism) | 7.3 ms total, 8.9 ms clean stall, 67 ms command→effective (100 ms poll) |
| Decision | **NO-GO**; Gate 03 terminated; ETRS v0.1 is not a performance optimisation |

Why (measured then and re-measured now): the CU mask constrains **compute placement**, not
memory bandwidth. On this APU a bandwidth-bound copy kernel runs at 235 GB/s with 20 WGPs
and 237 GB/s with 10; two LLM instances already saturate the memory system, so giving each
half the CUs only removes compute headroom. Decode of a 0.6 B model is memory-bound
(historical: 10 CU kept 68 % of full-mesh speed; today: ×1.99 for a compute-bound kernel,
×1.0 for a bandwidth-bound one).

## N2 — "LD_PRELOAD shim" was never the mechanism

The historical `cumask_redirect.so` only redirected one `fopen()` path so two instances
could read different control files. It did not intercept HIP. Claims that LD_PRELOAD can
"control arbitrary running GPU programs" are not supported by anything in the assets; the
new tool uses no `LD_PRELOAD` at all and says explicitly that an application must
integrate a safe point.

## N3 — A switch on an **idle** application does not happen

`cuctrl set` on a llama-server with no request in flight times out with `ERR -41` after
5 s (`dual_llm.txt`). This is intentional: with no GPU submission there is no safe point,
and switching from another thread would race with the next submission. Use
`CUCTRL_INITIAL_MASK` at launch or set the mask while the workload runs.

## N4 — Pool is not a free lunch

Mechanism B removes the 6.6 ms rebuild (0.2–10 µs per switch) but needs the mask set in
advance, one hardware queue per entry and ~4.9 ms per entry up front; a mask outside the
pool is refused. It also changes *where* the cost appears: with the event fence the host
returns immediately and the dependency wait lands inside the next kernel's time. It is
therefore opt-in (`CUCTRL_MODE=pool`), not the default.

## N5 — First-launch and clock effects dominate naive micro-benchmarks

Our first test version reported "half mask is 15× faster than full" because (a) the
process's first kernel launch includes code-object loading and (b) the APU idles at
600 MHz and boosts to 2.9 GHz under load, so a calibration taken at idle is off by 2×.
`workload.h` now warms up for 300 ms before calibrating and uses a sentinel fill to detect
kernels that did not run. Keep this in mind when comparing any numbers from different
runs or different machines; the benchmark reports the observed step time next to the
baseline so drift is visible (`observed_ms.step_full_median` vs `workload.step_ms_full_median`).

## N6 — A single-context assumption was wrong (found during integration)

The historical stream slot lived inside one `ggml_backend_cuda_context`. llama.cpp creates
several contexts per device (three attached during model loading; two were destroyed).
The first adapter version therefore (a) never controlled the inference context and
(b) crashed on the first switch when writing through a slot inside a destroyed context.
Fixed with a heap-allocated slot plus `cuctrl_detach_slot()` from a context guard. The
lesson is general: never let a library write through a pointer owned by an object whose
lifetime you do not control.
