# OPEN_SOURCE_AUDIT — pre-release review (2026-12-02)

Scope: everything that is *intended to be published* (the ROCm-CUCtrl tree) and the
historical material it draws from (ETRS-001, pre-ETRS patch scripts, the user's llama.cpp
checkout). Nothing historical was modified; the historical directory must **not** be
uploaded as a whole.

## 1. Historical assets — what is sensitive (scanned, not shipped)

`grep -rIl` over `<ETRS-001 dir>` (99 files):

| Pattern | Files | Disposition |
|---|---|---|
| account names | 53 | sanitised summaries only |
| home directory paths | 52 | sanitised summaries only |
| host names | 5 / 3 / 1 | sanitised summaries only |
| local model paths | 31 | test scripts take `--model` with no default |
| IP addresses | loopback only | used for local testing |
| logs with pids/ports | many | retained with historical assets |
| historical environment metadata | 1 | retained with historical assets |

Older patch scripts, a results file with machine details, and a local llama.cpp
checkout with uncommitted changes and backups stayed with the historical assets.

The repository includes historical measurements and context in `research/*.md`.
The reference run in `research/results/run/` contains newer measurements. Its
process IDs are redacted in socket paths, status output, error messages and
`cuctrl list` excerpts.

## 2. New code — review checklist

| Item | Result |
|---|---|
| hard-coded hosts / users / paths | none in `src/`, `include/`, `examples/`, `tests/`, `benchmarks/`, `adapters/`; scripts take arguments, only `/opt/rocm` is a default ROCm prefix |
| env variables introduced | `CUCTRL_SHIM`, `CUCTRL_INITIAL_MASK`, `CUCTRL_MODE`, `CUCTRL_POOL_MASKS`, `CUCTRL_LOG`, `CUCTRL_SET_TIMEOUT_MS`, `CUCTRL_COUNT_SAFE_POINTS` – none secret |
| files written at runtime | `${XDG_RUNTIME_DIR:-/tmp/cuctrl-<uid>}/<pid>.sock` (dir `0700`, socket `0600`, owner-checked), stderr log lines |
| build artefacts | `build/`, `results/` ignored by `.gitignore`; `research/results/` holds text/JSON only (no binaries) |
| debug logs | results contain no host names or user paths (sanitised); `research/results/run/sha256.txt` lists relative source paths |
| test model | not included, not required for build; name and size mentioned only |
| Python dependencies | stdlib only |
| `LD_PRELOAD` | not used anywhere; `CUCTRL_SHIM` is a `dlopen()` path and is documented as trust-equivalent to `LD_PRELOAD` |
| IPC permissions | dir `0700` + owner check, socket `0600`, server `SO_PEERCRED` uid check, client refuses foreign-owned sockets; one request in flight; timeouts explicit |
| process exit / recovery | `atexit` unlink; stale sockets flagged by `cuctrl list`, removed by `--prune`; a client killed mid-wait does not affect the server (tested) |
| known crash fixed before release | dangling slot pointer when an application context is destroyed → heap slot + `cuctrl_detach_slot` guard (negative_results.md N6) |

## 3. Licensing

| Component | License / status | Action |
|---|---|---|
| new C/C++/Python code, docs | **MIT** (`LICENSE`), copyright "ROCm-CUCtrl contributors" | owner confirms the choice |
| `adapters/llama.cpp/cuctrl_adapter.patch` | derivative of llama.cpp (`ggml/src/ggml-cuda/common.cuh`, **MIT**) | MIT-compatible; keep llama.cpp's copyright notice when distributing the patch; the adapter calls only public ggml symbols and ROCm-CUCtrl's own ABI |
| ROCm HIP runtime (`libamdhip64`) | AMD, MIT / Apache-2.0 with LLVM exception (per ROCm packaging) | dynamically linked, not redistributed; see `THIRD_PARTY.md` |
| llama.cpp itself (build prerequisite for the adapter test) | MIT | not redistributed |
| Qwen3-0.6B GGUF (test model) | Apache-2.0 (model weights) | not redistributed |
| **historical ETRS-001 / pre-ETRS code** | **no license header; authorship = project owner's sessions; not reviewed for third-party code** | **nothing copied verbatim**; facts and measurements re-expressed. The owner must confirm ownership/licensing before publishing any historical artefact. |

No third-party code was re-licensed; no "AMD first / ROCm first / first ever" claim is made.

## 4. Repository hygiene

* `.gitattributes` forces LF; `.gitignore` excludes `build/`, `results/` (top-level scratch), `__pycache__`, `*.so`, `*.o`, and the clean llama.cpp export's backup name.
* The llama.cpp export used for validation lives outside the repository; its instrumented debug build (an `fprintf` counter) was **not** propagated to `apply_adapter.py` – the shipped adapter contains no instrumentation (`grep -c cuctrl-adapter adapters/llama.cpp/apply_adapter.py` → 0).
* Facts marked **unverified** in `RELATED_PROJECTS.md` (libsmctrl details, amdsmi partitioning) must be re-checked before being cited in a paper.

## 5. Verdict

**Conditionally ready for open source** (as a source release, no binaries):

1. owner confirms the MIT choice and the ownership of the historical material (nothing of it is included, but the narrative references it);
2. re-verify the two unverified external facts or drop them;
3. review the ETRS-001 raw data separately before considering it for publication.

Security-wise the tool's attack surface is: a same-user Unix socket with peer-credential
checks and a user-provided `dlopen()` path. There is no network listener, no privileged
operation, no kernel component.
