# ASSET_AUDIT — historical research assets (ETRS-001) → ROCm-CUCtrl

**Scope (read-only; nothing below was modified, moved or deleted):**
`<ETRS-001 dir>/` (99 files incl. `gate02/`), the local copy of the Gate-02 sources,
and two things discovered during the audit: the working-tree modifications in the user's
llama.cpp checkout (`common.cuh` + three backups) and the pre-ETRS patch scripts
dated 2026-09-10.

## 1. Lineage (what exists, in order)

| Date | Asset | Lines | Content |
|---|---|---|---|
| upstream | llama.cpp `ggml/src/ggml-cuda/common.cuh` @ `311d4211` | 1711 | pristine (identical to `common.cuh.bak`) |
| 2026-09-10 | `patch_cumask_common_cuh.py` → `common.cuh.bak2` | 1761 | **static** mask: `try_enable_cumask()` reads `GGML_HIP_CUMASK`, creates a CU-mask stream, rebinds cuBLAS; `stream()` returns it |
| 2026-09-10 | `patch_switch_cumask2.py` → "base runtime" | ~1790 | **runtime control**: `poll_cumask_switch()` reads `/tmp/ggml_cumask_switch` every ≤100 ms inside `stream()`; `switch_cumask()` = destroy old → create new → swap pointer |
| 2026-12-02 | ETRS-001 Gate 01 → `common.cuh.gate01` | 1807 | word count from `multiProcessorCount`, readback logging (`DYNAMIC_STREAM_*` events), `cumask_redirect.c` (LD_PRELOAD `fopen` redirect so two instances can be addressed separately), harness + capability report |
| 2026-12-02 | ETRS-001 Gate 02 → current `common.cuh` | 1896 | safety-hardened `switch_cumask()` (sync → create → readback → commit → destroy, stage timing, fail counter), nonce/sham rebuild, no-retry guard, frozen SLO harness, oracle replay, NO-GO decision |

All of it is **uncommitted working-tree state** in a local llama.cpp checkout (`git status`: ` M common.cuh`,
plus untracked `.bak/.bak2/.gate01`). The Gate-02 patch (`gate02/safety_patch.diff`, 11 KB,
and `gate01_state_full_patch.diff`, 219 lines) is the only self-contained description of the
final state.

## 2. Asset-by-asset verdict

| Asset | Size | What it does | Verdict for ROCm-CUCtrl |
|---|---|---|---|
| Gate-02 `switch_cumask()` | ~70 lines | sync → create → readback-compare → commit (cuBLAS rebind) → destroy, `ggml_time_us` per stage, `DYNAMIC_STREAM_SWITCH(_FAILED)` log lines | **Reused as the Core mechanism A** (`cuctrl_stream_switch`). Same ordering and failure policy; generalized: commit callback instead of hard-wired cuBLAS, graph-capture guard, explicit status codes, `hip_error`. Not copied verbatim (it referenced `GGML_LOG_*`, `cublas_handles`, `device`). |
| `poll_cumask_switch()` + `stream()` override | ~60 lines | 100 ms-throttled `fopen` of a fixed path, `"<mask> <nonce>"` lines, sham on nonce change, never retry a failed line | **Replaced by the control channel** (per-process Unix socket, pending flag, request/reply with status). The *idea* – hook the per-device `stream()` accessor and do the switch right there – is **reused in the llama.cpp adapter** as the safe point. |
| `try_enable_cumask()` | 25 lines | startup mask from env, word count `(N+31)/32`, readback compare | **Reused concept** in `cuctrl_attach` (`CUCTRL_INITIAL_MASK`); mask width now derived from the all-ones readback instead of `multiProcessorCount` (which shrinks under `ROC_GLOBAL_CU_MASK`). |
| `cumask_redirect.c` / `.so` | 19 lines | `LD_PRELOAD` interposes `fopen("/tmp/ggml_cumask_switch")` → `$ETRS_CUMASK_CTRL` | **Not reused.** It existed only because the base runtime used one global control file. The new channel is per-process by construction; `LD_PRELOAD` is not used anywhere. |
| `gate01_harness.py` (`Srv`, `sreq`, `evts`, `pct`, `cmp_out`, `ts2s`) | 342 lines | launch `llama-server`, stream `/completion` via stdlib `http.client`, token arrival timestamps, ITL percentiles, bit-identical comparison, log-regex parsing of `DYNAMIC_STREAM_*` | **Measurement pattern reused** (SSE reader, token timestamps, `pct`, `cmp_out`) in `examples/dual_llm/run_dual.py`. Log parsing dropped: the CLI reply carries the switch statistics, no log scraping. |
| `gate02_lib.py` (`Srv`, `sreq`, `req_metrics`, `pair_metrics`, `set_masks`, `run_pair`, frozen SLO) | 346 lines | two-instance workload runner, SLO goodput / ITL metrics, frozen criteria | **Methodology referenced** (research/experimental_evidence.md). Not part of the tool: the ETRS scheduling logic was judged NO-GO and is out of scope by decision. |
| `prefill_test.py`, `twoswitch_test.py`, `sham_test.py`, `stability_test.py`, `static_test.py`, `oracle_replay.py`, `make_report_data.py` | 50–330 lines each | ETRS experiment scripts | **Not reused**; results cited as historical evidence only. |
| `safety_patch.diff`, `safety_patch.delta.diff`, `gate01_state_full_patch.diff`, `switch_block.cuh` | 219 lines / 11 KB / 7 KB | the patches that produced Gate-01/02 | **Reference only.** Superseded by `adapters/llama.cpp/` (80 net lines; no poll loop, no file parsing, no switch code in llama.cpp at all). |
| Raw results (`gate01_*.json`, `summary.csv`, `switch_events.csv`, `token_timestamps.csv`, `gate02/*.json|csv`, `logs/*.log`) | ~60 files | Gate-01/02 measurements | **Not shipped** (contain hostnames, user paths, model path). Summarized with sanitised numbers in `research/experimental_evidence.md` and `research/negative_results.md`. |
| `environment.json`, `capability_report.md`, `decision_report.md` (Gate 01 and Gate 02) | 4 files | reports | **Referenced**; quoted numbers are labelled "historical". |
| `ROC_GLOBAL_CU_MASK` | – | native HIP runtime environment variable found in `libamdhip64.so` strings during this audit | **New finding**, verified live (compatibility.md). It gives a *static* process-wide mask with zero code and makes the old "LD_PRELOAD shim" role obsolete. |

## 3. What depends on llama.cpp and what does not

* Pure HIP (no ggml symbols): the switch sequence, readback, word count, timing → now `src/core/cuctrl.c`.
* llama.cpp-specific: the `stream()` hook, `cublas_handles[device][curr_stream_no]` rebind,
  `GGML_LOG_*` lines → now only in `adapters/llama.cpp/apply_adapter.py`.
* Harness: server launch + SSE streaming → only in `examples/dual_llm/run_dual.py`.

## 4. Risks found in the historical implementation (and their disposition)

| # | Finding | Disposition |
|---|---|---|
| R1 | Base (2026-09-10) switch destroyed the old stream **before** creating the new one and never drained it | Gate 02 already fixed the order; the Core keeps it and adds a capture guard and rollback on commit refusal |
| R2 | `hipExtStreamCreateWithCUMask(0)` binds the **full** mask; `0xffffffff` and `1<<20` are silently rewritten | Validation rejects `0`, out-of-range bits; readback ≠ request ⇒ new stream destroyed, old kept |
| R3 | One world-writable control file for all instances (`/tmp/ggml_cumask_switch`): any local user could switch any instance; no request/response | Per-process socket in a `0700` directory, `SO_PEERCRED` uid check, explicit reply with status |
| R4 | 100 ms poll throttle: command→effective p50 67 ms (historical) | Pending flag + safe point: measured p50 10.4 ms with a request arriving mid-step (recreate), 6.0 ms (pool-event) |
| R5 | Stream mask never re-verified after creation; `multiProcessorCount` used for width | Readback at create and at every switch; width from the all-ones readback |
| R6 | Backups `.bak/.bak2/.gate01` and uncommitted changes in the user's llama.cpp tree | Untouched; the new adapter is applied to a clean `git archive 311d4211` export |
| R7 | Provenance: the 2026-09-10 base patch and the ETRS patches have no license header; authorship is the project owner's sessions | Nothing copied into the repo; the new adapter is written fresh against upstream. Owner must confirm licensing of historical material before *it* is ever published (see OPEN_SOURCE_AUDIT.md). |
| R8 | Single `ggml_backend_cuda_context` assumed: the historical stream slot lived in one context; llama.cpp actually creates several per device (loading / inference / …) and some are destroyed → a dangling slot pointer | Found and fixed during integration: heap-allocated slot + `cuctrl_detach_slot()` from a guard in the context destructor; several contexts per device are supported |

## 5. Historical numbers vs. this tool's numbers

Historical values (360 switches, switch total p50 7.3 ms, clean stall 8.9 ms, command→effective
p50 67 ms) were produced by the file-poll implementation on the same GPU and are **not**
performance claims for ROCm-CUCtrl. The tool's own measurements (research/experimental_evidence.md):
recreate switch p50 **6.7 ms**, pool switch **0.2–10 µs**, command→effective p50 **10.4 ms**
(recreate) / **6.0 ms** (pool-event), 39/39 hardware checks, 31/31 dual-process checks (see [the test log](results/run/test_dual.txt)).
