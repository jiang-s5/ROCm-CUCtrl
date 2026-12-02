/*
 * ROCm-CUCtrl core: device capability, CU-mask validation, managed CU-mask streams.
 *
 * Uses only public HIP runtime API:
 *   hipExtStreamCreateWithCUMask / hipExtStreamGetCUMask / hipStreamSynchronize /
 *   hipStreamDestroy / hipStreamIsCapturing / hipEventRecord / hipStreamWaitEvent
 *
 * v1 limitations (documented in docs/limitations.md):
 *   - one 32-bit mask word (mask_width <= 32); the public API takes a uint32_t
 *   - a zero mask is rejected by validation (the runtime maps 0 to FULL silently)
 *   - discontiguous masks are accepted if the runtime binds them unchanged
 */
#define _GNU_SOURCE
#include "cuctrl.h"

#include <hip/hip_runtime_api.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CUCTRL_WORDS 1

struct cuctrl_stream {
    cuctrl_caps_t caps;
    uint32_t      mask;
    uint32_t      readback;
    hipStream_t   stream;
};

struct cuctrl_pool {
    cuctrl_caps_t caps;
    int           n;
    uint32_t    * masks;
    uint32_t    * readbacks;
    hipStream_t * streams;
    int           cur;
    hipEvent_t    ev;          /* disable-timing event used for FENCE_EVENT */
};

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec * 1e6 + (double) ts.tv_nsec / 1e3;
}

static int high_bit(uint32_t v) { return v ? 32 - __builtin_clz(v) : 0; }

static void stats_init(cuctrl_switch_stats_t * st, uint32_t from, uint32_t to, int sham) {
    if (!st) return;
    memset(st, 0, sizeof *st);
    st->status = CUCTRL_OK;
    st->sham   = sham;
    st->from_mask = from;
    st->to_mask   = to;
}

static int stats_fail(cuctrl_switch_stats_t * st, int status, hipError_t e) {
    if (!st) return status;
    st->status = status;
    st->hip_error = (int) e;
    return status;
}

/* Create a masked stream on `device` without changing the calling thread's current
 * device. The runtime binds the mask; the caller verifies it by readback. */
static int create_masked(int device, uint32_t mask, hipStream_t * out) {
    int saved = -1;
    int have  = (hipGetDevice(&saved) == hipSuccess);
    if (device >= 0 && (!have || device != saved)) {
        if (hipSetDevice(device) != hipSuccess) return CUCTRL_E_HIP;
    }
    hipError_t e = hipExtStreamCreateWithCUMask(out, CUCTRL_WORDS, &mask);
    if (device >= 0 && have && device != saved) {
        hipSetDevice(saved);
    }
    return (e == hipSuccess && *out) ? CUCTRL_OK : CUCTRL_E_CREATE;
}

static uint32_t stream_readback(hipStream_t s) {
    uint32_t rb[CUCTRL_WORDS] = {0};
    if (hipExtStreamGetCUMask(s, CUCTRL_WORDS, rb) != hipSuccess) return 0;
    return rb[0];
}

int cuctrl_device_count(void) {
    int n = 0;
    return hipGetDeviceCount(&n) == hipSuccess ? n : 0;
}

int cuctrl_probe_mask(int device, uint32_t mask, uint32_t * readback) {
    hipStream_t s = NULL;
    int r = create_masked(device, mask, &s);
    if (r != CUCTRL_OK) { if (readback) *readback = 0; return r; }
    uint32_t rb = stream_readback(s);
    hipStreamDestroy(s);
    if (readback) *readback = rb;
    return CUCTRL_OK;
}

/* The HIP runtime honours ROC_GLOBAL_CU_MASK (hex string) as a process-wide mask
 * domain on current runtimes. We detect whether it is really applied by comparing
 * the all-ones readback with the parsed value. */
static uint32_t env_global_mask(int * active) {
    const char * s = getenv("ROC_GLOBAL_CU_MASK");
    *active = 0;
    if (!s || !*s) return 0;
    uint32_t v = (uint32_t) strtoul(s, NULL, 16);
    *active = 1;
    return v;
}

int cuctrl_get_caps(int device, cuctrl_caps_t * caps) {
    if (!caps) return CUCTRL_E_ARG;
    memset(caps, 0, sizeof *caps);
    int n = 0;
    if (hipGetDeviceCount(&n) != hipSuccess) return CUCTRL_E_HIP;
    if (device < 0) {
        if (hipGetDevice(&device) != hipSuccess) return CUCTRL_E_HIP;
    }
    if (device >= n) return CUCTRL_E_ARG;

    hipDeviceProp_t p;
    memset(&p, 0, sizeof p);
    if (hipGetDeviceProperties(&p, device) != hipSuccess) return CUCTRL_E_HIP;
    caps->device = device;
    snprintf(caps->name, sizeof caps->name, "%s", p.name);
    snprintf(caps->gcn_arch, sizeof caps->gcn_arch, "%s", p.gcnArchName);
    caps->hip_mp_count = p.multiProcessorCount;
    hipRuntimeGetVersion(&caps->runtime_version);
    hipDriverGetVersion(&caps->driver_version);

    int gactive = 0;
    uint32_t gmask = env_global_mask(&gactive);

    hipStream_t s = NULL;
    uint32_t ones = 0xffffffffu;
    if (create_masked(device, ones, &s) != CUCTRL_OK) {
        caps->global_mask_active = gactive;
        caps->global_mask = gactive ? gmask : 0;
        return CUCTRL_OK;                       /* cu_mask_supported = 0 */
    }
    uint32_t rb = stream_readback(s);
    hipStreamDestroy(s);
    caps->phys_mask  = rb;
    caps->mask_width = high_bit(rb);

    if (gactive && (rb & ~gmask)) gactive = 0;  /* env set but not applied by runtime */
    caps->global_mask_active = gactive;
    caps->global_mask = gactive ? (gmask & rb) : rb;

    uint32_t part = rb & (~rb + 1);              /* lowest valid bit */
    uint32_t prb  = 0;
    caps->cu_mask_supported = (cuctrl_probe_mask(device, part, &prb) == CUCTRL_OK && prb == part);
    return CUCTRL_OK;
}

int cuctrl_validate_mask(const cuctrl_caps_t * caps, uint32_t mask) {
    if (!caps) return CUCTRL_E_ARG;
    if (mask == 0) return CUCTRL_E_MASK_ZERO;
    if (mask & ~caps->phys_mask) return CUCTRL_E_MASK_RANGE;
    if (caps->global_mask_active && (mask & ~caps->global_mask)) return CUCTRL_E_MASK_GLOBAL;
    return CUCTRL_OK;
}

/* ------------------------------------------------------------------ mechanism A */

int cuctrl_stream_create(int device, uint32_t mask, cuctrl_stream_t ** out,
                         cuctrl_switch_stats_t * st) {
    if (!out) return CUCTRL_E_ARG;
    *out = NULL;
    stats_init(st, 0, mask, 0);
    cuctrl_stream_t * s = calloc(1, sizeof *s);
    if (!s) return stats_fail(st, CUCTRL_E_ARG, hipSuccess);
    int r = cuctrl_get_caps(device, &s->caps);
    if (r != CUCTRL_OK) { free(s); return stats_fail(st, r, hipSuccess); }
    if (!s->caps.cu_mask_supported) { free(s); return stats_fail(st, CUCTRL_E_NOSUP, hipSuccess); }
    r = cuctrl_validate_mask(&s->caps, mask);
    if (r != CUCTRL_OK) { free(s); return stats_fail(st, r, hipSuccess); }

    double t0 = now_us();
    hipStream_t h = NULL;
    hipError_t e = hipExtStreamCreateWithCUMask(&h, CUCTRL_WORDS, &mask);
    if (st) st->create_us = now_us() - t0;
    if (e != hipSuccess || !h) { free(s); return stats_fail(st, CUCTRL_E_CREATE, e); }

    t0 = now_us();
    uint32_t rb = stream_readback(h);
    if (st) st->readback_us = now_us() - t0;
    if (rb != mask) {
        hipStreamDestroy(h);
        if (st) st->readback = rb;
        free(s);
        return stats_fail(st, CUCTRL_E_READBACK, hipSuccess);
    }
    s->stream = h;
    s->mask = mask;
    s->readback = rb;
    if (st) { st->readback = rb; st->total_us = st->create_us + st->readback_us; }
    *out = s;
    return CUCTRL_OK;
}

static int is_capturing(hipStream_t s) {
    hipStreamCaptureStatus cs = hipStreamCaptureStatusNone;
    return (hipStreamIsCapturing(s, &cs) == hipSuccess && cs != hipStreamCaptureStatusNone);
}

int cuctrl_stream_switch(cuctrl_stream_t * s, uint32_t mask, cuctrl_commit_fn commit,
                         void * ud, unsigned flags, cuctrl_switch_stats_t * st) {
    if (!s) return CUCTRL_E_ARG;
    uint32_t from = s->mask, from_rb = s->readback;
    int sham = (mask == from);
    stats_init(st, from, mask, sham);
    if (!(flags & CUCTRL_FLAG_NO_VALIDATE)) {
        int r = cuctrl_validate_mask(&s->caps, mask);
        if (r != CUCTRL_OK) return stats_fail(st, r, hipSuccess);
    }
    if (sham && !(flags & CUCTRL_FLAG_FORCE)) {
        if (st) { st->status = CUCTRL_NOOP; st->readback = from_rb; }
        return CUCTRL_NOOP;
    }
    if (is_capturing(s->stream)) return stats_fail(st, CUCTRL_E_CAPTURE, hipSuccess);

    /* (1) drain the old stream: every kernel already enqueued on it completes */
    double t0 = now_us();
    hipError_t e = hipStreamSynchronize(s->stream);
    double t1 = now_us();
    if (st) st->sync_us = t1 - t0;
    if (e != hipSuccess) return stats_fail(st, CUCTRL_E_SYNC, e);

    /* (2) create the replacement stream with the requested mask (old still alive) */
    hipStream_t ns = NULL;
    e = hipExtStreamCreateWithCUMask(&ns, CUCTRL_WORDS, &mask);
    double t2 = now_us();
    if (st) st->create_us = t2 - t1;
    if (e != hipSuccess || !ns) return stats_fail(st, CUCTRL_E_CREATE, e);

    /* (3) verify the mask actually bound to the new stream (API status AND value) */
    uint32_t rb = stream_readback(ns);
    double t3 = now_us();
    if (st) st->readback_us = t3 - t2;
    if (rb != mask) {
        hipStreamDestroy(ns);
        if (st) st->readback = rb;
        return stats_fail(st, CUCTRL_E_READBACK, hipSuccess);
    }

    /* (4) COMMIT: new stream becomes current; the application rebinds its state */
    hipStream_t old = s->stream;
    s->stream = ns;
    s->mask = mask;
    s->readback = rb;
    if (commit && commit(old, ns, ud) != 0) {
        s->stream = old;                        /* rollback: old stays current */
        s->mask = from;
        s->readback = from_rb;
        hipStreamDestroy(ns);
        if (st) { st->commit_us = now_us() - t3; st->readback = from_rb; }
        return stats_fail(st, CUCTRL_E_COMMIT, hipSuccess);
    }
    double t4 = now_us();
    if (st) { st->commit_us = t4 - t3; st->readback = rb; }

    /* (5) old stream is drained -> destroying it is safe; cannot affect correctness */
    e = hipStreamDestroy(old);
    double t5 = now_us();
    if (st) { st->destroy_us = t5 - t4; st->total_us = t5 - t0; }
    if (e != hipSuccess) return stats_fail(st, CUCTRL_E_DESTROY, e);
    return CUCTRL_OK;
}

void * cuctrl_stream_handle(const cuctrl_stream_t * s) { return s ? (void *) s->stream : NULL; }

int cuctrl_stream_info(const cuctrl_stream_t * s, uint32_t * mask, uint32_t * readback) {
    if (!s) return CUCTRL_E_ARG;
    if (mask) *mask = s->mask;
    if (readback) *readback = s->readback;
    return CUCTRL_OK;
}

int cuctrl_stream_validate(const cuctrl_stream_t * s, uint32_t mask) {
    return s ? cuctrl_validate_mask(&s->caps, mask) : CUCTRL_E_ARG;
}

int cuctrl_stream_destroy(cuctrl_stream_t * s) {
    if (!s) return CUCTRL_E_ARG;
    int r = CUCTRL_OK;
    if (s->stream && hipStreamDestroy(s->stream) != hipSuccess) r = CUCTRL_E_HIP;
    free(s);
    return r;
}

/* ------------------------------------------------------------------ mechanism B */

int cuctrl_pool_create(int device, const uint32_t * masks, int n, cuctrl_pool_t ** out,
                       cuctrl_switch_stats_t * st) {
    if (!out || !masks || n <= 0 || n > 64) return CUCTRL_E_ARG;
    *out = NULL;
    cuctrl_pool_t * p = calloc(1, sizeof *p);
    if (!p) return CUCTRL_E_ARG;
    p->n = n;
    p->masks = calloc(n, sizeof(uint32_t));
    p->readbacks = calloc(n, sizeof(uint32_t));
    p->streams = calloc(n, sizeof(hipStream_t));
    if (!p->masks || !p->readbacks || !p->streams) { cuctrl_pool_destroy(p); return CUCTRL_E_ARG; }

    int r = cuctrl_get_caps(device, &p->caps);
    if (r != CUCTRL_OK || !p->caps.cu_mask_supported) { cuctrl_pool_destroy(p); return r ? r : CUCTRL_E_NOSUP; }

    double tc = 0, tr = 0;
    for (int i = 0; i < n; ++i) {
        r = cuctrl_validate_mask(&p->caps, masks[i]);
        if (r != CUCTRL_OK) { cuctrl_pool_destroy(p); return r; }
        uint32_t m = masks[i];
        double t0 = now_us();
        hipError_t e = hipExtStreamCreateWithCUMask(&p->streams[i], CUCTRL_WORDS, &m);
        double t1 = now_us();
        tc += t1 - t0;
        if (e != hipSuccess || !p->streams[i]) { cuctrl_pool_destroy(p); return CUCTRL_E_CREATE; }
        p->readbacks[i] = stream_readback(p->streams[i]);
        tr += now_us() - t1;
        if (p->readbacks[i] != masks[i]) { cuctrl_pool_destroy(p); return CUCTRL_E_READBACK; }
        p->masks[i] = masks[i];
    }
    if (hipEventCreateWithFlags(&p->ev, hipEventDisableTiming) != hipSuccess) {
        cuctrl_pool_destroy(p);
        return CUCTRL_E_HIP;
    }
    p->cur = 0;
    if (st) { memset(st, 0, sizeof *st); st->create_us = tc; st->readback_us = tr; st->total_us = tc + tr; }
    *out = p;
    return CUCTRL_OK;
}

int cuctrl_pool_switch(cuctrl_pool_t * p, uint32_t mask, cuctrl_commit_fn commit,
                       void * ud, unsigned flags, cuctrl_switch_stats_t * st) {
    if (!p) return CUCTRL_E_ARG;
    uint32_t from = p->masks[p->cur], from_rb = p->readbacks[p->cur];
    int idx = -1;
    for (int i = 0; i < p->n; ++i) if (p->masks[i] == mask) { idx = i; break; }
    int sham = (idx == p->cur);
    stats_init(st, from, idx >= 0 ? mask : 0, sham);
    if (idx < 0) return stats_fail(st, CUCTRL_E_NOT_FOUND, hipSuccess);
    if (sham) {                                  /* a pool has nothing to rebuild */
        if (st) { st->status = CUCTRL_NOOP; st->readback = from_rb; st->sham = (flags & CUCTRL_FLAG_FORCE) ? 1 : 0; }
        return CUCTRL_NOOP;
    }
    if (is_capturing(p->streams[p->cur])) return stats_fail(st, CUCTRL_E_CAPTURE, hipSuccess);

    /* (1) cross-stream dependency: work on the old stream precedes work on the new */
    double t0 = now_us();
    hipError_t e;
    if (flags & CUCTRL_FLAG_FENCE_EVENT) {
        e = hipEventRecord(p->ev, p->streams[p->cur]);
        if (e == hipSuccess) e = hipStreamWaitEvent(p->streams[idx], p->ev, 0);
        if (st) st->fence_us = now_us() - t0;
        if (e != hipSuccess) return stats_fail(st, CUCTRL_E_SYNC, e);
    } else {
        e = hipStreamSynchronize(p->streams[p->cur]);
        if (st) st->sync_us = now_us() - t0;
        if (e != hipSuccess) return stats_fail(st, CUCTRL_E_SYNC, e);
    }
    double t1 = now_us();
    /* (2) COMMIT: select the pre-created stream; the application rebinds its state */
    int old_idx = p->cur;
    p->cur = idx;
    if (commit && commit(p->streams[old_idx], p->streams[idx], ud) != 0) {
        p->cur = old_idx;
        if (st) st->commit_us = now_us() - t1;
        return stats_fail(st, CUCTRL_E_COMMIT, hipSuccess);
    }
    if (st) { st->commit_us = now_us() - t1; st->readback = p->readbacks[idx]; st->total_us = now_us() - t0; }
    return CUCTRL_OK;
}

void * cuctrl_pool_handle(const cuctrl_pool_t * p) { return p ? (void *) p->streams[p->cur] : NULL; }

int cuctrl_pool_info(const cuctrl_pool_t * p, uint32_t * mask, uint32_t * readback) {
    if (!p) return CUCTRL_E_ARG;
    if (mask) *mask = p->masks[p->cur];
    if (readback) *readback = p->readbacks[p->cur];
    return CUCTRL_OK;
}

int cuctrl_pool_validate(const cuctrl_pool_t * p, uint32_t mask) {
    if (!p) return CUCTRL_E_ARG;
    for (int i = 0; i < p->n; ++i) if (p->masks[i] == mask) return CUCTRL_OK;
    return (cuctrl_validate_mask(&p->caps, mask) != CUCTRL_OK) ? cuctrl_validate_mask(&p->caps, mask) : CUCTRL_E_NOT_FOUND;
}

int cuctrl_pool_destroy(cuctrl_pool_t * p) {
    if (!p) return CUCTRL_E_ARG;
    for (int i = 0; i < p->n; ++i) if (p->streams && p->streams[i]) hipStreamDestroy(p->streams[i]);
    if (p->ev) hipEventDestroy(p->ev);
    free(p->masks);
    free(p->readbacks);
    free(p->streams);
    free(p);
    return CUCTRL_OK;
}

const char * cuctrl_strerror(int status) {
    switch (status) {
    case CUCTRL_OK:          return "ok";
    case CUCTRL_NOOP:        return "noop (mask unchanged)";
    case CUCTRL_E_ARG:       return "invalid argument";
    case CUCTRL_E_HIP:       return "HIP runtime error";
    case CUCTRL_E_NOSUP:     return "CU mask API not supported on this device/runtime";
    case CUCTRL_E_MASK_ZERO: return "mask 0x0 rejected (runtime would silently bind the full mask)";
    case CUCTRL_E_MASK_RANGE:return "mask has bits outside the physical mask";
    case CUCTRL_E_MASK_GLOBAL:return "mask has bits outside the active ROC_GLOBAL_CU_MASK domain";
    case CUCTRL_E_SYNC:      return "failed to drain the old stream; old stream kept";
    case CUCTRL_E_CREATE:    return "stream creation failed; old stream kept";
    case CUCTRL_E_READBACK:  return "mask readback != requested; new stream destroyed, old stream kept";
    case CUCTRL_E_COMMIT:    return "application commit callback refused; old stream kept";
    case CUCTRL_E_CAPTURE:   return "stream is capturing a graph; switch refused";
    case CUCTRL_E_NOT_FOUND: return "not found (pool mask / device / pid)";
    case CUCTRL_E_TIMEOUT:   return "timeout: no safe point reached";
    case CUCTRL_E_PERM:      return "permission denied (control channel)";
    case CUCTRL_E_PROTOCOL:  return "protocol error";
    case CUCTRL_E_BUSY:      return "busy: another switch is pending";
    case CUCTRL_E_DESTROY:   return "old stream destroy failed after commit (new stream is live)";
    default:                 return "unknown status";
    }
}
