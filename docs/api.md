# C API (`include/cuctrl.h`)

One header, C ABI (`extern "C"`), no HIP types in the interface (streams are `void*`), no
third-party dependencies. ABI version macro: `CUCTRL_ABI_VERSION` (1).

## Status codes

| code | meaning | old stream after return |
|---|---|---|
| `CUCTRL_OK` (0) | switch done | destroyed (A) / kept (B) |
| `CUCTRL_NOOP` (1) | same mask, no `FORCE` | current |
| `CUCTRL_E_ARG` (-1) | null / invalid argument | current |
| `CUCTRL_E_HIP` (-2) | HIP runtime error (see `stats.hip_error`) | current |
| `CUCTRL_E_NOSUP` (-3) | CU mask API not functional here | – |
| `CUCTRL_E_MASK_ZERO` (-10) | `0x0` rejected: the runtime would silently bind the **full** mask | current |
| `CUCTRL_E_MASK_RANGE` (-11) | bits outside the physical mask | current |
| `CUCTRL_E_MASK_GLOBAL` (-12) | bits outside the active `ROC_GLOBAL_CU_MASK` domain | current |
| `CUCTRL_E_SYNC` (-20) | old stream could not be drained | current |
| `CUCTRL_E_CREATE` (-21) | replacement stream creation failed | current |
| `CUCTRL_E_READBACK` (-22) | readback ≠ requested; new stream destroyed | current |
| `CUCTRL_E_COMMIT` (-23) | application commit callback refused; rolled back | current |
| `CUCTRL_E_CAPTURE` (-30) | stream is capturing a graph; refused | current |
| `CUCTRL_E_NOT_FOUND` (-40) | mask not in pool / device or pid unknown | current |
| `CUCTRL_E_TIMEOUT` (-41) | no safe point reached within the timeout | current |
| `CUCTRL_E_PERM` (-42) | control channel: uid mismatch / bad socket | – |
| `CUCTRL_E_PROTOCOL` (-43) | malformed request/reply | – |
| `CUCTRL_E_BUSY` (-44) | another request is pending or in flight | current |
| `CUCTRL_E_DESTROY` (-50) | old stream destroy failed **after** commit | new stream is live |

Negative = refused or failed; **before commit the old stream is always current**.

## Capabilities

```c
typedef struct cuctrl_caps {
    int      device;
    char     name[128], gcn_arch[256];
    int      runtime_version, driver_version;   /* hipRuntimeGetVersion / hipDriverGetVersion */
    int      hip_mp_count;                      /* hipDeviceProp_t.multiProcessorCount */
    int      mask_width;                        /* valid mask bits (lowest bit = CU 0) */
    uint32_t phys_mask;                         /* readback of an all-ones request */
    uint32_t global_mask;                       /* ROC_GLOBAL_CU_MASK if active, else phys_mask */
    int      global_mask_active;
    int      cu_mask_supported;                 /* create+readback of a partial mask works */
} cuctrl_caps_t;

int cuctrl_device_count(void);
int cuctrl_get_caps(int device, cuctrl_caps_t *caps);           /* device -1 = current; probes ~10 ms */
int cuctrl_probe_mask(int device, uint32_t mask, uint32_t *readback); /* unvalidated; what does the runtime bind? */
int cuctrl_validate_mask(const cuctrl_caps_t *caps, uint32_t mask);  /* pure */
```

On gfx1151 (Radeon 8060S): `mask_width=20`, `phys_mask=0x000fffff`, `hip_mp_count=20`
(20 mask bits = 20 WGPs = 40 hardware CUs; the HIP runtime maps masks at WGP granularity
on RDNA3+). `cuctrl_probe_mask` is what `cuctrl doctor` uses to show that `0xffffffff`,
`0x00100000` and `0x0` are silently rewritten by the runtime.

## Switch statistics

```c
typedef struct cuctrl_switch_stats {
    int      status, sham, hip_error;
    uint32_t from_mask, to_mask, readback;
    double   sync_us, create_us, readback_us, commit_us, destroy_us, fence_us, total_us;
    double   cmd_to_effective_us;   /* shim only: request receipt -> commit */
} cuctrl_switch_stats_t;
```

All timings are `CLOCK_MONOTONIC` host-side wall time around each HIP call.
`sync_us` is the **drain of the application's in-flight work** – it is a property of the
workload, not of the tool, and is reported separately so it is never hidden in the total.

## Mechanism A – dynamic stream recreation

```c
typedef struct cuctrl_stream cuctrl_stream_t;
typedef int (*cuctrl_commit_fn)(void *old_stream, void *new_stream, void *user_data);

int   cuctrl_stream_create (int device, uint32_t mask, cuctrl_stream_t **out, cuctrl_switch_stats_t *stats);
int   cuctrl_stream_switch (cuctrl_stream_t *s, uint32_t mask, cuctrl_commit_fn commit, void *ud,
                            unsigned flags, cuctrl_switch_stats_t *stats);
void *cuctrl_stream_handle (const cuctrl_stream_t *s);           /* hipStream_t */
int   cuctrl_stream_info   (const cuctrl_stream_t *s, uint32_t *mask, uint32_t *readback);
int   cuctrl_stream_validate(const cuctrl_stream_t *s, uint32_t mask);
int   cuctrl_stream_destroy(cuctrl_stream_t *s);

#define CUCTRL_FLAG_FORCE        0x1u   /* rebuild even if the mask is unchanged (sham control) */
#define CUCTRL_FLAG_FENCE_EVENT  0x2u   /* pool: event fence instead of a host-side sync */
#define CUCTRL_FLAG_NO_VALIDATE  0x4u   /* TEST ONLY: exercise the readback guard */
```

`cuctrl_stream_switch` performs: validate → (capture guard) → `hipStreamSynchronize(old)`
→ `hipExtStreamCreateWithCUMask(new)` → `hipExtStreamGetCUMask(new) == mask?` →
`commit(old, new, ud)` (return ≠ 0 ⇒ rollback) → `hipStreamDestroy(old)`.
The commit callback is where an application rebinds what depends on the stream
(e.g. `hipblasSetStream`). Never enqueue work on the stream from inside the callback.

## Mechanism B – preallocated pool

```c
typedef struct cuctrl_pool cuctrl_pool_t;
int   cuctrl_pool_create (int device, const uint32_t *masks, int n, cuctrl_pool_t **out, cuctrl_switch_stats_t *stats);
int   cuctrl_pool_switch (cuctrl_pool_t *p, uint32_t mask, cuctrl_commit_fn commit, void *ud,
                          unsigned flags, cuctrl_switch_stats_t *stats);
void *cuctrl_pool_handle (const cuctrl_pool_t *p);
int   cuctrl_pool_info   (const cuctrl_pool_t *p, uint32_t *mask, uint32_t *readback);
int   cuctrl_pool_validate(const cuctrl_pool_t *p, uint32_t mask);   /* E_NOT_FOUND if not pooled */
int   cuctrl_pool_destroy(cuctrl_pool_t *p);
```

`cuctrl_pool_switch`: validate/in-pool → (capture guard) → fence (`hipStreamSynchronize(old)`
by default, `hipEventRecord`+`hipStreamWaitEvent` with `CUCTRL_FLAG_FENCE_EVENT`) →
`commit(old, new, ud)`. No stream is created or destroyed. A pool holds one hardware queue
per entry.

## Shim – per-process control and safe points

```c
enum { CUCTRL_MODE_RECREATE = 0, CUCTRL_MODE_POOL = 1 };
typedef struct cuctrl_attach_opts {
    int mode; uint32_t initial_mask; const uint32_t *pool_masks; int n_pool;
} cuctrl_attach_opts_t;

int  cuctrl_attach(int device, void **stream_slot, cuctrl_commit_fn commit, void *ud,
                   const cuctrl_attach_opts_t *opts);   /* opts==NULL -> CUCTRL_MODE, CUCTRL_INITIAL_MASK, CUCTRL_POOL_MASKS */
int  cuctrl_detach_slot(void **stream_slot);             /* when the owning application context dies */
int  cuctrl_detach(void);
int  cuctrl_safe_point(void);                            /* any pending request (execute here) */
int  cuctrl_safe_point_dev(int device);                  /* requests for `device` or ALL */
int  cuctrl_request_mask(uint32_t mask, unsigned flags, int device, cuctrl_switch_stats_t *stats);  /* blocks until executed */
int  cuctrl_switch_now(uint32_t mask, unsigned flags, int device, cuctrl_switch_stats_t *stats);    /* immediate, calling thread */
int  cuctrl_current_mask(int device, uint32_t *mask, uint32_t *readback);
const char *cuctrl_socket_path(void);
const char *cuctrl_runtime_dir(char *buf, int cap);
int  cuctrl_client_request(const char *socket_path, const char *request, char *reply, int reply_cap, int timeout_ms);
```

Integration rules (what the application must guarantee):

1. Call `cuctrl_attach` once per (device, stream-slot); `stream_slot` must point to memory
   that outlives the attachment (or call `cuctrl_detach_slot` before it goes away).
   On success `*stream_slot` holds a verified stream and `commit(NULL, handle, ud)` ran.
2. Use `*stream_slot` as the stream for **all** GPU work of that context.
3. Call `cuctrl_safe_point_dev(device)` on the thread that submits GPU work, between
   submissions, frequently (per operation is fine: idle cost ≈ one atomic load).
4. In the commit callback only rebind state (hipBLAS handles, cached stream pointers);
   never launch work; return non-zero to veto (the old stream stays).
5. Several contexts for one device may each attach; a `SET` then switches **all** of that
   device's slots on the calling thread. This is only safe if those contexts are not
   submitting concurrently from other threads (true for `llama-server -np 1`).

## Minimal use (C)

```c
#include "cuctrl.h"
void *stream_var = NULL;                       /* what the app launches kernels on */
cuctrl_attach_opts_t o = { CUCTRL_MODE_RECREATE, 0 /*full*/, NULL, 0 };
if (cuctrl_attach(0, &stream_var, my_commit_cb, my_ctx, &o) == CUCTRL_OK) {
    for (;;) {                                  /* application loop on the GPU thread */
        launch_work((hipStream_t) stream_var);
        cuctrl_safe_point_dev(0);               /* executes a pending `cuctrl set` here */
    }
}
```

## Minimal use (Python)

`examples/hip_basic/cuctrl_ctypes.py` wraps the Core (`cuctrl_get_caps`,
`cuctrl_validate_mask`, `cuctrl_stream_create/switch/info/destroy`) through ctypes with
no Python package; the ctypes structure mirrors `cuctrl_caps_t`. The control channel needs
no binding at all:

```python
import socket
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.connect(f"/run/user/{os.getuid()}/cuctrl/{pid}.sock")   # or /tmp/cuctrl-<uid>/<pid>.sock
s.sendall(b"SET 0x000003ff\n")
print(s.recv(4096).decode())          # OK mask=0x000003ff readback=0x000003ff ... total_us=...
```
