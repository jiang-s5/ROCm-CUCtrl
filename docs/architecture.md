# Architecture

```
            ┌──────────────────────────── your application (HIP) ───────────────────────────┐
            │  GPU submission thread                     control thread (inside the shim)   │
            │  ┌──────────────────────┐   safe point    ┌────────────────────────────────┐  │
            │  │ kernel launches on   │◄─────────────────│ pending request ──► executes ──│──┼──► libcuctrl (Core)
            │  │ *(void**)stream_slot │   (atomic load)  │ switch inline, hands result    │  │      validation, create /
            │  └──────────────────────┘                  └───────────────▲────────────────┘  │      readback, switch, pool
            └────────────────────────────────────────────────────────────┼───────────────────┘
                                                                             │ Unix socket (0700 dir,
   cuctrl CLI  ─── "SET 0x3ff" / "STATUS" / "RESET" / "SHAM" ─────────────┘ SO_PEERCRED uid check)
```

## Layers

| Layer | Binary | Responsibility | Dependencies |
|---|---|---|---|
| **Core** | `libcuctrl.so` (`src/core/cuctrl.c`, plain C) | capability query, mask validation, managed CU-mask streams (mechanism A and B), stage timing, status codes | HIP runtime (`libamdhip64`) only |
| **Shim** | `libcuctrl_shim.so` (`src/shim/cuctrl_shim.c`, plain C) | per-process control channel, request queue, safe-point executor, slot bookkeeping, logging | Core, pthread |
| **CLI** | `cuctrl` (`src/cli/main.cpp`, hipcc) | `doctor` (incl. compute probe), `devices`, `list`, `status`, `set`, `reset`, `sham`, `benchmark` | Core, Shim |
| **Adapter** | `adapters/llama.cpp/*` | 45-line optional patch: `dlopen` the shim, attach the stream slot, call the safe point in `stream()` | llama.cpp HIP build |

The Core has no threads and no IPC; the Shim has no llama.cpp knowledge. Anything that
references ggml/llama symbols lives in `adapters/`.

## What "safe" means here

A CU mask in HIP is a property of a **stream** (`hipExtStreamCreateWithCUMask`). There is
no API to change the mask of an existing stream, so a switch must replace the stream the
application submits to. Doing that while kernels are in flight, or while the application
holds the old handle, is unsafe; the tool therefore

1. only switches on the **application's GPU submission thread**, at a point the
   application declares safe (`cuctrl_safe_point*()` – called by the adapter in `stream()`,
   i.e. between kernel submissions);
2. **drains** the old stream (`hipStreamSynchronize`) and reports the wait as `sync_us`;
3. creates the replacement **before** destroying the old stream and verifies the mask
   with `hipExtStreamGetCUMask`; a mismatch destroys the new stream and keeps the old one;
4. publishes the new handle through the application's slot and lets the application rebind
   its own state (hipBLAS handle) through a **commit callback**; a refusal rolls back;
5. destroys the old stream only after a successful commit;
6. refuses to switch while the stream is capturing a graph (`CUCTRL_E_CAPTURE`).

Every failure before the commit leaves the old stream current; the status code says which
stage failed and `cuctrl_switch_stats_t` carries the stage timings and the HIP error.

## Two mechanisms (they are not the same thing)

| | A. Dynamic stream recreation | B. Preallocated stream pool |
|---|---|---|
| idea | create a new masked stream per switch (what ETRS-001 validated) | create all needed masked streams up front; switch = cross-stream fence + pointer swap |
| cost per switch (gfx1151) | **6.7 ms p50** (create 4.3 + destroy 2.0) | **0.2 µs** (sync fence) / **10 µs** (event fence) |
| up-front cost | ~3–4 ms once | ~4.4 ms per pool entry (3 entries = 13 ms) |
| HW queues used | 1 | one per pool entry (keep pools small) |
| masks available | any valid mask at any time | only the pre-created set (`ERR -40` otherwise) |
| cross-stream ordering | implicit (old stream drained and gone) | explicit: `hipStreamSynchronize(old)` or `hipEventRecord/hipStreamWaitEvent` |
| graph capture | refused during capture (`E_CAPTURE`) | same guard; graph launch on another pool stream validated standalone |
| memory | none beyond the stream | N streams; stream-ordered allocations are *safer* here (no stream is destroyed) |

The default for the shim is A (identical to the validated ETRS-001 sequence plus the
readback/commit hardening). B is opt-in (`CUCTRL_MODE=pool`) and was shown on gfx1151 to
remove the rebuild cost entirely; it is not the default because it needs the mask set in
advance and one hardware queue per entry. Decide with `cuctrl benchmark`.

## Control channel

* One Unix socket per process: `${XDG_RUNTIME_DIR:-/tmp/cuctrl-<uid>}/<pid>.sock`, directory
  `0700` and owned by the user (refused otherwise).
* Server checks `SO_PEERCRED`; a different uid receives `ERR -42`. Clients refuse sockets
  not owned by the current uid (or root).
* Requests are single lines: `PING`, `STATUS`, `SET <mask> [FORCE] [dev=N|all]`,
  `RESET [dev=N|all]`, `SHAM [dev=N|all]`. Replies are single lines `OK key=value ...` or
  `ERR <status> <text>`.
* `SET` parks the request and blocks until a safe point executed it
  (`CUCTRL_SET_TIMEOUT_MS`, default 5000 ms) or returns `ERR -41 timeout`. An
  application that never calls a safe point therefore gets an honest error, never a
  silent no-op.
* Only one request is in flight per process; a second one while pending gets `ERR -44 busy`.
* Every switch is logged to stderr (`[cuctrl pid=N] switch ... status=... sync_us=...`)
  unless `CUCTRL_LOG=0`. Nothing fails silently.

## Threading

* Application thread(s): `cuctrl_safe_point*()` costs one atomic load when idle; when a
  request is pending the calling thread performs the switch (the application promised not
  to enqueue work at this point, so no other thread is submitting to the slot).
* One server thread per process (created at the first `cuctrl_attach`), detached.
* `cuctrl_switch_now()` performs a switch immediately on the calling thread without the
  channel (for applications that switch between requests).
* Process exit: an `atexit` handler unlinks the socket; a `SIGKILL`ed process leaves a
  stale socket which `cuctrl list` flags and `cuctrl list --prune` removes.
