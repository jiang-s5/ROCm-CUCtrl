/*
 * cuctrl_basic - minimal example of the ROCm-CUCtrl Core API (no control channel).
 *
 *   1. query capabilities and validate masks
 *   2. mechanism A: create a managed stream, run a step, switch to half, run, sham
 *      rebuild, switch back; print stage costs and readbacks
 *   3. mechanism B: preallocated pool {full, half, quarter}; switch with a sync
 *      fence and with an event fence; show NOT_FOUND for a mask outside the pool
 *
 *   build/examples/hip_basic/cuctrl_basic [--device N]
 */
#include "cuctrl.h"
#include "../../examples/common/workload.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

static void print_stats(const char * tag, const cuctrl_switch_stats_t & s) {
    printf("%-26s status=%d %-40s mask=0x%08x->0x%08x readback=0x%08x sham=%d\n", tag, s.status, cuctrl_strerror(s.status),
           s.from_mask, s.to_mask, s.readback, s.sham);
    printf("%-26s total=%7.1f us | sync=%6.1f create=%6.1f readback=%5.1f commit=%5.1f destroy=%6.1f fence=%5.1f\n", "",
           s.total_us, s.sync_us, s.create_us, s.readback_us, s.commit_us, s.destroy_us, s.fence_us);
}

int main(int argc, char ** argv) {
    int dev = 0;
    if (argc > 2 && !strcmp(argv[1], "--device")) dev = atoi(argv[2]);

    cuctrl_caps_t caps;
    int r = cuctrl_get_caps(dev, &caps);
    if (r != CUCTRL_OK) { fprintf(stderr, "cuctrl_get_caps: %s\n", cuctrl_strerror(r)); return 1; }
    printf("device %d: %s (%s) HIP runtime %d, mask bits=%d phys=0x%08x global=0x%08x%s supported=%d\n",
           caps.device, caps.name, caps.gcn_arch, caps.runtime_version, caps.mask_width, caps.phys_mask,
           caps.global_mask, caps.global_mask_active ? " (ROC_GLOBAL_CU_MASK active)" : "", caps.cu_mask_supported);
    if (!caps.cu_mask_supported) { fprintf(stderr, "CU mask not supported on this device\n"); return 1; }

    uint32_t full = caps.global_mask;
    uint32_t half = full & low_bits(caps.mask_width, caps.mask_width / 2);
    uint32_t quarter = full & low_bits(caps.mask_width, caps.mask_width / 4);
    printf("validate: full=%d half=%d zero=%d(%s) 1<<width=%d(%s)\n", cuctrl_validate_mask(&caps, full),
           cuctrl_validate_mask(&caps, half), cuctrl_validate_mask(&caps, 0), cuctrl_strerror(CUCTRL_E_MASK_ZERO),
           cuctrl_validate_mask(&caps, 1u << caps.mask_width), cuctrl_strerror(CUCTRL_E_MASK_RANGE));

    /* workload calibrated to ~8 ms per step at the full mask */
    hipStream_t raw = nullptr;
    HIPCK(hipStreamCreate(&raw));
    Workload w(caps.mask_width * 8, 256);
    int iters = calibrate_iters(raw, w, 8.0);
    (void) hipStreamDestroy(raw);
    printf("workload: grid=%d block=%d iters=%d (calibrated for ~8 ms at the full mask)\n", w.grid, w.block, iters);

    /* ------------------------------------------------------------ mechanism A */
    cuctrl_switch_stats_t st;
    cuctrl_stream_t * s = nullptr;
    r = cuctrl_stream_create(dev, full, &s, &st);
    print_stats("A: create (full)", st);
    if (r != CUCTRL_OK) return 1;
    hipStream_t h_before = (hipStream_t) cuctrl_stream_handle(s);
    w.prime(h_before);
    w.launch(h_before, iters);
    double sum_full = w.finish(h_before);
    w.prime(h_before);
    w.launch(h_before, iters);        /* in-flight work before the switch */
    double t0 = now_us();
    r = cuctrl_stream_switch(s, half, nullptr, nullptr, 0, &st);
    print_stats("A: switch full->half", st);
    hipStream_t h_half = (hipStream_t) cuctrl_stream_handle(s);
    w.prime(h_half);
    w.launch(h_half, iters);
    double sum_half = w.finish(h_half);
    r = cuctrl_stream_switch(s, half, nullptr, nullptr, CUCTRL_FLAG_FORCE, &st);
    print_stats("A: sham rebuild (half)", st);
    r = cuctrl_stream_switch(s, half, nullptr, nullptr, 0, &st);
    printf("A: switch half->half (no FORCE) status=%d (%s)\n", st.status, cuctrl_strerror(st.status));
    r = cuctrl_stream_switch(s, full, nullptr, nullptr, 0, &st);
    print_stats("A: switch half->full", st);
    hipStream_t h_back = (hipStream_t) cuctrl_stream_handle(s);
    w.prime(h_back);
    w.launch(h_back, iters);
    double sum_back = w.finish(h_back);
    cuctrl_stream_destroy(s);
    printf("A: checksums full=%.6f half=%.6f back=%.6f identical=%d (switch_with_inflight_wall=%.1f us)\n",
           sum_full, sum_half, sum_back, (sum_full == sum_half && sum_half == sum_back), now_us() - t0);

    /* ------------------------------------------------------------ mechanism B */
    uint32_t masks[3] = {full, half, quarter};
    cuctrl_pool_t * p = nullptr;
    r = cuctrl_pool_create(dev, masks, 3, &p, &st);
    print_stats("B: pool create {full,half,q}", st);
    if (r != CUCTRL_OK) return 1;
    r = cuctrl_pool_switch(p, half, nullptr, nullptr, 0, &st);
    print_stats("B: pool switch -> half (sync)", st);
    hipStream_t ph = (hipStream_t) cuctrl_pool_handle(p);
    w.prime(ph);
    w.launch(ph, iters);
    double sum_pool_half = w.finish(ph);
    w.prime(ph);
    w.launch(ph, iters);                        /* in-flight work before the fence */
    r = cuctrl_pool_switch(p, quarter, nullptr, nullptr, CUCTRL_FLAG_FENCE_EVENT, &st);
    print_stats("B: pool switch -> quarter (event)", st);
    hipStream_t pq = (hipStream_t) cuctrl_pool_handle(p);
    w.prime(pq);
    w.launch(pq, iters);
    double sum_pool_q = w.finish(pq);
    r = cuctrl_pool_switch(p, 1u, nullptr, nullptr, 0, &st);
    printf("B: pool switch -> 0x1 (not in pool) status=%d (%s)\n", st.status, cuctrl_strerror(st.status));
    r = cuctrl_pool_switch(p, full, nullptr, nullptr, 0, &st);
    print_stats("B: pool switch -> full", st);
    cuctrl_pool_destroy(p);
    printf("B: checksums half=%.6f quarter=%.6f identical=%d\n", sum_pool_half, sum_pool_q, sum_pool_half == sum_full && sum_pool_q == sum_full);
    return 0;
}
