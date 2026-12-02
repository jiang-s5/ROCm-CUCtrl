# Limitations (read before use)

**CU partitioning does not guarantee performance improvements.** This tool gives you
control over where kernels may run; it does not make anything faster. On the validated
APU, giving an instance half the CUs made a compute-bound kernel 2× slower and left a
bandwidth-bound kernel unchanged; the ETRS-001 scheduling study that motivated this tool
ended in **NO-GO** (research/negative_results.md).

## Mechanism

* A CU mask is a property of a HIP **stream**. The HIP runtime cannot change the mask of an
  existing stream, so a switch replaces the stream: the application must submit all work
  through a slot it reads before every launch (as the adapter does) and must call a safe
  point between launches. An application that does not integrate cannot be switched.
* `sync_us` is the time to drain **your** in-flight work; it is bounded by your longest
  kernel, not by the tool. The switch happens on your submission thread, so that thread is
  blocked for `total_us` (≈ 6.7 ms with mechanism A on the validated GPU).
* Mechanism A destroys the old stream. Anything that keeps the old handle (events recorded
  on it, stream-ordered allocations, cached pointers in another library) becomes invalid;
  the commit callback exists to rebind such state. Stream-ordered memory (`hipMallocAsync`)
  on a managed stream is **not supported with mechanism A**; mechanism B keeps all streams
  alive.
* Mechanism B needs the mask set in advance, costs one hardware queue per entry and ~4 ms
  per entry up front; a mask outside the pool is refused (`ERR -40`). The event fence
  (`FENCE_EVENT`) makes the *next* stream wait instead of the host – cheaper, but the wait
  then shows up in your kernel time rather than in `total_us`.
* A switch is refused while the stream is capturing a graph (`E_CAPTURE`). Launching a
  graph on a different stream than it was captured on worked in the standalone test; it is
  not validated with llama.cpp graphs enabled.
* One 32-bit mask word only (≤ 32 mask bits). MI300-class devices (304 bits) are out of scope for v1.

## Control channel

* Same-user only (`SO_PEERCRED`); there is no cross-user or remote control by design.
* One request in flight per process; the server thread is single-threaded. A request that
  cannot be executed (application idle → no safe point) blocks the channel until it times
  out (`CUCTRL_SET_TIMEOUT_MS`, default 5 s). Idle llama-server → `cuctrl set` returns
  `ERR -41`; the mask is applied at the next GPU work only if the request is still pending
  (it is dropped on timeout). Set the mask **while the application is running** or set
  `CUCTRL_INITIAL_MASK` at launch.
* A `SIGKILL`ed application leaves a stale socket; `cuctrl list --prune` removes it.
* Several contexts of one application may attach (llama.cpp does); a `SET` switches all of
  them **on the calling thread**. Safe only if those contexts do not submit work
  concurrently from other threads (`llama-server -np 1`: yes).
* Every slot switched costs its own switch; three attached contexts ⇒ ~3× the per-slot
  time (reported as `total_us` of the slowest slot; check `slots=` in the reply).

## Validation scope

* One GPU (gfx1151 APU), one ROCm version, one llama.cpp commit, one model. Nothing else
  has been tested (docs/compatibility.md).
* The llama.cpp adapter manages the stream returned by `stream()`; the extra ggml streams
  (`stream(device, n≠curr)`) and `GGML_HIP_GRAPHS=ON` are not covered.
* Historical ETRS-001 figures (360 switches, 7.3 ms, 8.9 ms stall, 67 ms command→effective)
  are from a different control mechanism and are **not** this tool's performance data.

## Security considerations

* `LD_PRELOAD` is not used. The only code added to an application is the adapter, which
  `dlopen()`s the path in `CUCTRL_SHIM` – treat that variable like `LD_PRELOAD` (it must
  point to a library you trust).
* The socket directory must be owned by you with mode `0700`; the shim refuses to start
  the channel otherwise and says so on stderr.
* A switch changes scheduling, not arithmetic: outputs were bit-identical in every test,
  but third-party kernels that depend on wave count (e.g. atomics order, reductions with
  non-deterministic order) were not exercised.
