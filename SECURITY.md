# Security policy

## Scope

ROCm-CUCtrl runs entirely in user space: a library loaded into an application, a CLI, and a
same-user Unix socket. There is no network listener, no setuid component, no kernel module.
Switching a CU mask changes scheduling, not memory protection: it is **not** an isolation
boundary between users or containers (for that, use driver-level mechanisms).

## What could go wrong and what the tool does about it

| Risk | Mitigation |
|---|---|
| another local user switches your GPU process | socket directory `0700` owned by the user (refused otherwise); server verifies `SO_PEERCRED` uid; client refuses sockets not owned by the current uid/root |
| spoofed control socket | clients check `S_ISSOCK` and ownership before connecting; the server only ever acts on its own process |
| malicious library loaded via `CUCTRL_SHIM` | this is a `dlopen()` path chosen by the user who starts the application – treat it exactly like `LD_PRELOAD`; the adapter never loads anything unless the variable is set |
| switch while kernels are in flight | switch runs on the application's submission thread at a safe point, drains the old stream first; refused during graph capture |
| runtime silently rewrites a mask (`0`, out-of-range bits) | validation + `hipExtStreamGetCUMask` readback on every create/switch; mismatch ⇒ new stream destroyed, old kept |
| application context destroyed while registered | adapter detaches via `cuctrl_detach_slot` from a guard; the shim never writes through a dangling pointer (heap slot) |
| stale socket after `SIGKILL` | flagged by `cuctrl list`, removed by `cuctrl list --prune`; `atexit` unlink on normal exit |
| request that can never execute (idle app) | explicit `ERR -41` after `CUCTRL_SET_TIMEOUT_MS`; the mask is **not** changed |
| fork + exec of the CLI in scripts | the CLI is a plain client; it never loads the shim into the caller beyond `cuctrl_client_request` |

## Reporting

Report suspected vulnerabilities privately to the maintainers (see the repository's
security advisory page once published). Please include the GPU, ROCm version, `cuctrl doctor`
output and a minimal reproducer. Do not open a public issue for exploitable behaviour.

## Known limitations (by design)

* Same-user control only; no remote control, no cross-user delegation.
* One request in flight per process; the server thread is single-threaded.
* A `set` that cannot be executed occupies the channel until it times out.
* Stream replacement (mechanism A) invalidates the old handle; the application must rebind
  its own state (commit callback). Not a security issue, but a correctness contract.
