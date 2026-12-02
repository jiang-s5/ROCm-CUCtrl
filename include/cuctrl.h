/*
 * ROCm-CUCtrl public C ABI (Core + Shim).
 *
 *   Core : device capability, CU-mask validation, managed CU-mask streams
 *          (mechanism A: dynamic stream recreation, mechanism B: preallocated pool).
 *   Shim : per-process control channel (Unix socket, uid-authenticated) and the
 *          safe-point executor that applications call from the thread that
 *          submits GPU work.
 *
 * Streams are passed as void* so that this header does not depend on HIP headers.
 */
#ifndef CUCTRL_H
#define CUCTRL_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CUCTRL_ABI_VERSION 1
#define CUCTRL_MAX_DEVICES 16

/* ---------------------------------------------------------------- status codes */
enum {
    CUCTRL_OK            = 0,
    CUCTRL_NOOP          = 1,   /* nothing to do (same mask, no FORCE)                  */
    CUCTRL_E_ARG         = -1,
    CUCTRL_E_HIP         = -2,  /* HIP runtime call failed (see stats.hip_error)        */
    CUCTRL_E_NOSUP       = -3,  /* CU-mask API not functional on this device/runtime    */
    CUCTRL_E_MASK_ZERO   = -10, /* mask==0: the runtime silently maps 0 to FULL         */
    CUCTRL_E_MASK_RANGE  = -11, /* bits outside the physical mask                       */
    CUCTRL_E_MASK_GLOBAL = -12, /* bits outside the active ROC_GLOBAL_CU_MASK domain    */
    CUCTRL_E_SYNC        = -20, /* old stream could not be drained; old stream kept     */
    CUCTRL_E_CREATE      = -21, /* replacement stream creation failed; old stream kept  */
    CUCTRL_E_READBACK    = -22, /* readback != requested; new stream destroyed, old kept*/
    CUCTRL_E_COMMIT      = -23, /* application commit callback refused; old stream kept */
    CUCTRL_E_CAPTURE     = -30, /* stream is capturing a graph; switch refused          */
    CUCTRL_E_NOT_FOUND   = -40, /* mask not in pool / no such device / pid not found    */
    CUCTRL_E_TIMEOUT     = -41, /* no safe point reached in time                       */
    CUCTRL_E_PERM        = -42, /* control channel: uid mismatch / bad socket ownership */
    CUCTRL_E_PROTOCOL    = -43, /* malformed request or reply                          */
    CUCTRL_E_BUSY        = -44, /* another switch is already pending/in flight         */
    CUCTRL_E_DESTROY     = -50  /* old stream destroy failed after commit (new is live) */
};

const char * cuctrl_strerror(int status);

/* ---------------------------------------------------------------- capabilities */
typedef struct cuctrl_caps {
    int      device;
    char     name[128];
    char     gcn_arch[256];
    int      runtime_version;    /* hipRuntimeGetVersion()                              */
    int      driver_version;     /* hipDriverGetVersion()                               */
    int      hip_mp_count;       /* hipDeviceProp_t.multiProcessorCount (shrinks under a
                                    global mask on current runtimes)                    */
    int      mask_width;         /* valid mask bits: lowest bit = CU 0                  */
    uint32_t phys_mask;          /* readback of an all-ones request (== domain when no
                                    global mask is active)                              */
    uint32_t global_mask;        /* ROC_GLOBAL_CU_MASK when active, else phys_mask      */
    int      global_mask_active; /* 1 if the runtime applies ROC_GLOBAL_CU_MASK          */
    int      cu_mask_supported;  /* 1 if create+readback of a partial mask works        */
} cuctrl_caps_t;

int         cuctrl_device_count(void);
/* device: -1 = current device. Creates/destroys probe streams (a few ms). */
int         cuctrl_get_caps(int device, cuctrl_caps_t * caps);
/* Creates a stream with `mask` (unvalidated) and reports what the runtime bound. */
int         cuctrl_probe_mask(int device, uint32_t mask, uint32_t * readback);
/* Pure function: checks mask against the capability domain. */
int         cuctrl_validate_mask(const cuctrl_caps_t * caps, uint32_t mask);

/* ---------------------------------------------------------------- switch stats */
typedef struct cuctrl_switch_stats {
    int      status;
    int      sham;               /* 1 = rebuilt with the same mask (control)            */
    int      hip_error;          /* hipError_t of the failing call, 0 if none           */
    uint32_t from_mask;
    uint32_t to_mask;
    uint32_t readback;
    /* stage costs in microseconds (CLOCK_MONOTONIC); 0 = stage not executed */
    double   sync_us;            /* drain of the old stream (in-flight work!)          */
    double   create_us;
    double   readback_us;
    double   commit_us;          /* application callback                               */
    double   destroy_us;
    double   fence_us;           /* pool: cross-stream dependency (sync or event)      */
    double   total_us;
    double   cmd_to_effective_us;/* shim: request receipt -> commit (0 if not via channel) */
} cuctrl_switch_stats_t;

/* Application hook: rebind its own state (e.g. cuBLAS/hipBLAS handles) from the
 * old stream to the new stream. Return 0 to accept, non-zero to refuse the
 * switch (the old stream stays current and the new one is destroyed). */
typedef int (*cuctrl_commit_fn)(void * old_stream, void * new_stream, void * user_data);

#define CUCTRL_FLAG_FORCE        0x1u  /* rebuild even if the mask is unchanged (sham)   */
#define CUCTRL_FLAG_FENCE_EVENT  0x2u  /* pool: event-based dependency instead of a sync */
#define CUCTRL_FLAG_NO_VALIDATE  0x4u  /* TEST ONLY: exercise the readback guard         */

/* --------------------------------------------------- mechanism A: recreation */
typedef struct cuctrl_stream cuctrl_stream_t;

int       cuctrl_stream_create(int device, uint32_t mask, cuctrl_stream_t ** out,
                               cuctrl_switch_stats_t * stats /* optional */);
/* sync old -> create new -> readback-verify -> commit(cb) -> destroy old.
 * Any failure before commit leaves the old stream current and intact. */
int       cuctrl_stream_switch(cuctrl_stream_t * s, uint32_t mask, cuctrl_commit_fn commit,
                               void * user_data, unsigned flags, cuctrl_switch_stats_t * stats);
void *    cuctrl_stream_handle(const cuctrl_stream_t * s);      /* hipStream_t */
int       cuctrl_stream_info(const cuctrl_stream_t * s, uint32_t * mask, uint32_t * readback);
/* Validate `mask` against the capability domain this object was created with. */
int       cuctrl_stream_validate(const cuctrl_stream_t * s, uint32_t mask);
int       cuctrl_stream_destroy(cuctrl_stream_t * s);

/* --------------------------------------------------- mechanism B: stream pool */
typedef struct cuctrl_pool cuctrl_pool_t;

int       cuctrl_pool_create(int device, const uint32_t * masks, int n, cuctrl_pool_t ** out,
                             cuctrl_switch_stats_t * stats /* optional: per-stream create */);
/* Fence old -> select pre-created stream -> commit(cb). The old stream is kept. */
int       cuctrl_pool_switch(cuctrl_pool_t * p, uint32_t mask, cuctrl_commit_fn commit,
                             void * user_data, unsigned flags, cuctrl_switch_stats_t * stats);
void *    cuctrl_pool_handle(const cuctrl_pool_t * p);
int       cuctrl_pool_info(const cuctrl_pool_t * p, uint32_t * mask, uint32_t * readback);
int       cuctrl_pool_validate(const cuctrl_pool_t * p, uint32_t mask);
int       cuctrl_pool_destroy(cuctrl_pool_t * p);

/* ---------------------------------------------------------------- shim */
enum { CUCTRL_MODE_RECREATE = 0, CUCTRL_MODE_POOL = 1 };

typedef struct cuctrl_attach_opts {
    int           mode;          /* CUCTRL_MODE_*                                      */
    uint32_t      initial_mask;  /* 0 = full/domain mask                               */
    const uint32_t * pool_masks; /* mode == POOL                                       */
    int           n_pool;
} cuctrl_attach_opts_t;

#define CUCTRL_DEV_ALL (-2)     /* target every attached device                        */

/* Register the application's stream variable for `device` (-1 = current) and start
 * the control channel. On success *stream_slot holds a verified managed stream and
 * commit(NULL, handle, user_data) has been invoked. opts == NULL -> environment:
 * CUCTRL_INITIAL_MASK, CUCTRL_MODE=recreate|pool, CUCTRL_POOL_MASKS=0x..,0x.. */
int        cuctrl_attach(int device, void ** stream_slot, cuctrl_commit_fn commit,
                         void * user_data, const cuctrl_attach_opts_t * opts);
int        cuctrl_detach(void);

/* Call from the thread that submits GPU work, at a boundary where no work is
 * being enqueued. Costs one atomic load when idle. Returns the last switch status. */
int        cuctrl_safe_point(void);            /* executes any pending request     */
int        cuctrl_safe_point_dev(int device);  /* only requests targeting `device` or ALL */

/* Queue a switch request (thread-safe); blocks until a safe point executed it
 * (timeout CUCTRL_SET_TIMEOUT_MS, default 5000) and returns the switch status. */
int        cuctrl_request_mask(uint32_t mask, unsigned flags, int device,
                               cuctrl_switch_stats_t * stats);
/* Execute a switch immediately on the calling thread (no channel, no safe point). */
int        cuctrl_switch_now(uint32_t mask, unsigned flags, int device,
                             cuctrl_switch_stats_t * stats);
const char * cuctrl_socket_path(void);         /* NULL until a channel exists      */
/* Current mask/readback of an attached device (-1 = first slot). */
int        cuctrl_current_mask(int device, uint32_t * mask, uint32_t * readback);
/* Remove every slot registered with `stream_slot` (e.g. when the owning context dies)
 * and destroy its managed stream(s). Safe to call with a pointer that was never attached. */
int        cuctrl_detach_slot(void ** stream_slot);

/* Control-channel client helpers (used by the CLI). */
const char * cuctrl_runtime_dir(char * buf, int cap);   /* $XDG_RUNTIME_DIR/cuctrl or /tmp/cuctrl-<uid> */
int        cuctrl_client_request(const char * socket_path, const char * request,
                                 char * reply, int reply_cap, int timeout_ms);

#ifdef __cplusplus
}
#endif
#endif /* CUCTRL_H */

