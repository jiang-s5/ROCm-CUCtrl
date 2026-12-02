/*
 * cuctrl_test_hw - hardware (real AMD GPU) correctness and safety tests.
 *
 *   build/tests/hardware/cuctrl_test_hw [--device N] [--long-switches N]
 *
 * Every check prints PASS/FAIL/SKIP; the exit code is non-zero on any FAIL.
 * Requires a GPU whose runtime supports hipExtStreamCreateWithCUMask.
 */
#include "cuctrl.h"
#include "../../examples/common/workload.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int g_pass = 0, g_fail = 0, g_skip = 0;
#define CHECK(cond, name) do { if (cond) { printf("PASS %s\n", name); g_pass++; } \
    else { printf("FAIL %s (%s:%d)\n", name, __FILE__, __LINE__); g_fail++; } } while (0)
#define CHECKF(cond, fmt, ...) do { char _m[512]; snprintf(_m, sizeof _m, fmt, ##__VA_ARGS__); \
    if (cond) { printf("PASS %s\n", _m); g_pass++; } else { printf("FAIL %s (%s:%d)\n", _m, __FILE__, __LINE__); g_fail++; } } while (0)
#define SKIPF(fmt, ...) do { printf("SKIP "); printf(fmt, ##__VA_ARGS__); printf("\n"); g_skip++; } while (0)
#define INFOF(fmt, ...) do { printf("     "); printf(fmt, ##__VA_ARGS__); printf("\n"); } while (0)

/* kernel A: out[i] = (i & 1023) * 0.5f ; kernel B: out[i] += 1.0f
 * (values exactly representable in float, unlike (float)(2*i+1) beyond 2^23) */
__global__ void fill_kernel(float * out, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) out[i] = (float) (i & 1023) * 0.5f; }
__global__ void incr_kernel(float * out, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) out[i] += 1.0f; }
static inline float expected_value(size_t i) { return (float) (i & 1023) * 0.5f + 1.0f; }

static int commit_accept_calls = 0;
static int commit_accept(void * o, void * n, void * ud) {
    (void) o; (void) n;
    commit_accept_calls++;
    *(void **) ud = n;
    return 0;
}
static int commit_refuse(void * o, void * n, void * ud) { (void) o; (void) n; (void) ud; return 1; }

static double run_step_checksum(Workload & w, hipStream_t s, int iters, double * ms) {
    double t0 = now_us();
    w.prime(s);
    w.launch(s, iters);
    double sum = w.finish(s);                       /* NaN if the kernel did not write */
    if (ms) *ms = (now_us() - t0) / 1e3;
    return sum;
}

int main(int argc, char ** argv) {
    int dev = 0, long_switches = 60;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--device") && i + 1 < argc) dev = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--long-switches") && i + 1 < argc) long_switches = atoi(argv[++i]);
    }
    cuctrl_caps_t caps;
    int r = cuctrl_get_caps(dev, &caps);
    CHECK(r == CUCTRL_OK, "get_caps");
    if (r != CUCTRL_OK) { printf("HW TESTS ABORTED (%d pass, %d fail, %d skip)\n", g_pass, g_fail, g_skip); return 2; }
    CHECKF(caps.cu_mask_supported, "cu_mask_supported (%s %s, runtime %d, mask bits %d)", caps.name, caps.gcn_arch, caps.runtime_version, caps.mask_width);
    CHECK(caps.mask_width >= 2, "mask_width >= 2");
    if (!caps.cu_mask_supported) { printf("HW TESTS ABORTED\n"); return 2; }
    dev = caps.device;
    uint32_t full = caps.global_mask;
    uint32_t half = full & low_bits(caps.mask_width, caps.mask_width / 2);
    uint32_t quarter = full & low_bits(caps.mask_width, caps.mask_width / 4);
    uint32_t discontig = 0x55555555u & full;

    /* ---- validation on live capabilities ---- */
    CHECK(cuctrl_validate_mask(&caps, 0) == CUCTRL_E_MASK_ZERO, "validate: reject 0x0");
    CHECK(cuctrl_validate_mask(&caps, 1u << caps.mask_width) == CUCTRL_E_MASK_RANGE, "validate: reject bit above width");
    CHECK(cuctrl_validate_mask(&caps, full) == CUCTRL_OK && cuctrl_validate_mask(&caps, half) == CUCTRL_OK, "validate: accept full/half");
    CHECK(cuctrl_validate_mask(&caps, discontig) == CUCTRL_OK, "validate: accept discontiguous (runtime binds it unchanged, see doctor)");

    /* ---- mechanism A: create / switch / correctness ---- */
    cuctrl_switch_stats_t st;
    cuctrl_stream_t * s = nullptr;
    r = cuctrl_stream_create(dev, full, &s, &st);
    CHECK(r == CUCTRL_OK && s, "stream_create(full)");
    CHECK(st.readback == full && st.readback == st.to_mask, "stream_create readback == requested");
    if (!s) { printf("HW TESTS ABORTED\n"); return 2; }
    Workload w(caps.mask_width * 8, 256);
    int iters = calibrate_iters((hipStream_t) cuctrl_stream_handle(s), w, 4.0);
    double ms_full = 0, ms_half = 0;
    double sum_ref = run_step_checksum(w, (hipStream_t) cuctrl_stream_handle(s), iters, nullptr);   /* warm-up */
    sum_ref = run_step_checksum(w, (hipStream_t) cuctrl_stream_handle(s), iters, &ms_full);
    hipStream_t h_before = (hipStream_t) cuctrl_stream_handle(s);
    w.prime(h_before);
    w.launch(h_before, iters);                                        /* in-flight work when switching */
    r = cuctrl_stream_switch(s, half, nullptr, nullptr, 0, &st);
    CHECKF(r == CUCTRL_OK && st.readback == half && st.sham == 0, "switch full->half (in-flight work drained, sync_us=%.1f)", st.sync_us);
    CHECKF(st.total_us > 0 && st.create_us > 0 && st.readback_us > 0 && st.destroy_us > 0, "switch stats: stages measured (total=%.1f us)", st.total_us);
    double sum_half = run_step_checksum(w, (hipStream_t) cuctrl_stream_handle(s), iters, nullptr);   /* first step on the new stream */
    CHECK(sum_half == sum_ref, "bit-identical results after full->half");
    CHECK((hipStream_t) cuctrl_stream_handle(s) != h_before, "handle changed after switch");
    run_step_checksum(w, (hipStream_t) cuctrl_stream_handle(s), iters, &ms_half);                    /* steady-state timing */
    INFOF("step time full=%.2f ms half=%.2f ms -> x%.2f on half the CUs (compute-bound kernel)", ms_full, ms_half, ms_half / ms_full);
    r = cuctrl_stream_switch(s, full, nullptr, nullptr, 0, &st);
    CHECK(r == CUCTRL_OK && st.readback == full, "switch half->full");
    CHECK(run_step_checksum(w, (hipStream_t) cuctrl_stream_handle(s), iters, nullptr) == sum_ref, "bit-identical results after half->full");
    r = cuctrl_stream_switch(s, full, nullptr, nullptr, CUCTRL_FLAG_FORCE, &st);
    CHECK(r == CUCTRL_OK && st.sham == 1 && st.readback == full, "sham rebuild (FORCE, same mask)");
    r = cuctrl_stream_switch(s, full, nullptr, nullptr, 0, &st);
    CHECK(r == CUCTRL_NOOP && st.status == CUCTRL_NOOP, "same mask without FORCE -> NOOP");
    r = cuctrl_stream_switch(s, 0, nullptr, nullptr, 0, &st);
    CHECK(r == CUCTRL_E_MASK_ZERO, "switch to 0x0 rejected by validation");

    /* ---- failure paths: old stream must stay current and intact ---- */
    hipStream_t h0 = (hipStream_t) cuctrl_stream_handle(s);
    r = cuctrl_stream_switch(s, 0xffffffffu, nullptr, nullptr, CUCTRL_FLAG_NO_VALIDATE, &st);
    CHECK(r == CUCTRL_E_READBACK && st.readback == full && (hipStream_t) cuctrl_stream_handle(s) == h0, "NO_VALIDATE 0xffffffff -> E_READBACK (runtime truncated to full), old stream kept");
    r = cuctrl_stream_switch(s, 0u, nullptr, nullptr, CUCTRL_FLAG_NO_VALIDATE, &st);
    CHECK(r == CUCTRL_E_READBACK && (hipStream_t) cuctrl_stream_handle(s) == h0, "NO_VALIDATE 0x0 -> E_READBACK (runtime would bind FULL), old stream kept");
    r = cuctrl_stream_switch(s, half, commit_refuse, nullptr, 0, &st);
    CHECK(r == CUCTRL_E_COMMIT && (hipStream_t) cuctrl_stream_handle(s) == h0 && st.readback == full, "commit callback refusal -> E_COMMIT, rolled back");
    CHECK(run_step_checksum(w, h0, iters, nullptr) == sum_ref, "stream still usable after refused/failed switches");
    void * slot = h0;
    commit_accept_calls = 0;
    r = cuctrl_stream_switch(s, half, commit_accept, &slot, 0, &st);
    CHECK(r == CUCTRL_OK && commit_accept_calls == 1 && slot == cuctrl_stream_handle(s), "commit callback receives (old,new) and the slot is updated");
    r = cuctrl_stream_switch(s, full, nullptr, nullptr, 0, &st);
    CHECK(r == CUCTRL_OK, "switch back to full before pool tests");

    /* ---- capture guard ---- */
    hipStreamCaptureStatus cs = hipStreamCaptureStatusNone;
    hipError_t ce = hipStreamBeginCapture((hipStream_t) cuctrl_stream_handle(s), hipStreamCaptureModeGlobal);
    if (ce == hipSuccess) {
        r = cuctrl_stream_switch(s, half, nullptr, nullptr, 0, &st);
        CHECK(r == CUCTRL_E_CAPTURE && (hipStream_t) cuctrl_stream_handle(s) == h0, "switch refused while capturing (E_CAPTURE), stream unchanged");
        hipGraph_t g = nullptr;
        (void) hipStreamEndCapture((hipStream_t) cuctrl_stream_handle(s), &g);
        if (g) (void) hipGraphDestroy(g);
        (void) hipStreamIsCapturing((hipStream_t) cuctrl_stream_handle(s), &cs);
        r = cuctrl_stream_switch(s, half, nullptr, nullptr, 0, &st);
        CHECK(r == CUCTRL_OK, "switch works again after capture ends");
        r = cuctrl_stream_switch(s, full, nullptr, nullptr, 0, &st);
    } else {
        SKIPF("capture guard (hipStreamBeginCapture not available on this stream: %s)", hipGetErrorString(ce));
    }
    cuctrl_stream_destroy(s);

    /* ---- mechanism B: pool + cross-stream data dependency ---- */
    uint32_t masks[3] = {full, half, quarter};
    cuctrl_pool_t * p = nullptr;
    r = cuctrl_pool_create(dev, masks, 3, &p, &st);
    CHECKF(r == CUCTRL_OK && p, "pool_create {full, half, quarter} (create_us=%.1f for 3 streams)", st.create_us);
    const int N = 32 << 20;                                           /* 32M floats = 128 MB */
    float * buf = nullptr;
    HIPCK(hipMalloc(&buf, (size_t) N * sizeof(float)));
    std::vector<float> host((size_t) N);
    int blocks = (N + 255) / 256;
    auto dep_test = [&](const char * name, uint32_t to, unsigned flags) {
        hipStream_t old_s = (hipStream_t) cuctrl_pool_handle(p);
        fill_kernel<<<blocks, 256, 0, old_s>>>(buf, N);              /* producer on the old stream */
        cuctrl_switch_stats_t s2;
        int rr = cuctrl_pool_switch(p, to, nullptr, nullptr, flags, &s2);
        hipStream_t new_s = (hipStream_t) cuctrl_pool_handle(p);
        incr_kernel<<<blocks, 256, 0, new_s>>>(buf, N);              /* consumer on the new stream */
        HIPCK(hipStreamSynchronize(new_s));
        HIPCK(hipMemcpy(host.data(), buf, (size_t) N * sizeof(float), hipMemcpyDeviceToHost));
        size_t bad = 0;
        for (size_t i = 0; i < (size_t) N; ++i) if (host[i] != expected_value(i)) bad++;
        CHECKF(rr == CUCTRL_OK && s2.readback == to && bad == 0, "%s: cross-stream dependency honoured (to=0x%08x, %zu wrong values, fence/sync=%.1f us)", name, to, bad, s2.sync_us + s2.fence_us);
    };
    dep_test("pool sync-fence ", half, 0);
    dep_test("pool event-fence", quarter, CUCTRL_FLAG_FENCE_EVENT);
    dep_test("pool event-fence", full, CUCTRL_FLAG_FENCE_EVENT);
    uint32_t pm = 0, prb = 0;
    cuctrl_pool_info(p, &pm, &prb);
    CHECK(pm == full && prb == full, "pool_info reports current mask/readback");
    if (quarter != 1) { r = cuctrl_pool_switch(p, 1u, nullptr, nullptr, 0, &st); CHECK(r == CUCTRL_E_NOT_FOUND && st.status == CUCTRL_E_NOT_FOUND, "pool: mask outside pool -> E_NOT_FOUND"); }
    r = cuctrl_pool_switch(p, full, nullptr, nullptr, CUCTRL_FLAG_FORCE, &st);
    CHECK(r == CUCTRL_NOOP, "pool: same mask -> NOOP (nothing to rebuild)");

    /* graph captured on one pool stream, launched on another */
    {
        hipStream_t cap_s = (hipStream_t) cuctrl_pool_handle(p);      /* full */
        hipError_t ge = hipStreamBeginCapture(cap_s, hipStreamCaptureModeGlobal);
        if (ge == hipSuccess) {
            fill_kernel<<<blocks, 256, 0, cap_s>>>(buf, N);
            incr_kernel<<<blocks, 256, 0, cap_s>>>(buf, N);
            hipGraph_t g = nullptr;
            hipGraphExec_t gexec = nullptr;
            (void) hipStreamEndCapture(cap_s, &g);
            bool ok = (g != nullptr) && (hipGraphInstantiate(&gexec, g, nullptr, nullptr, 0) == hipSuccess);
            if (ok) {
                cuctrl_pool_switch(p, half, nullptr, nullptr, 0, &st);   /* launch on a different stream */
                (void) hipGraphLaunch(gexec, (hipStream_t) cuctrl_pool_handle(p));
                (void) hipStreamSynchronize((hipStream_t) cuctrl_pool_handle(p));
                HIPCK(hipMemcpy(host.data(), buf, (size_t) N * sizeof(float), hipMemcpyDeviceToHost));
                size_t bad = 0;
                for (size_t i = 0; i < (size_t) N; ++i) if (host[i] != expected_value(i)) bad++;
                CHECKF(bad == 0, "HIP graph captured on pool stream A launched on pool stream B: results correct (%zu wrong)", bad);
                (void) hipGraphExecDestroy(gexec);
                cuctrl_pool_switch(p, full, nullptr, nullptr, 0, &st);
            } else SKIPF("HIP graph launch across pool streams (instantiate failed)");
            if (g) (void) hipGraphDestroy(g);
        } else SKIPF("HIP graph across pool streams (capture not available: %s)", hipGetErrorString(ge));
    }
    (void) hipFree(buf);
    cuctrl_pool_destroy(p);

    /* ---- long loop: many switches, checksum every step ---- */
    r = cuctrl_stream_create(dev, full, &s, nullptr);
    std::vector<double> totals;
    int bad = 0;
    for (int i = 0; i < long_switches; ++i) {
        uint32_t target = (i % 2 == 0) ? half : full;
        if (cuctrl_stream_switch(s, target, nullptr, nullptr, 0, &st) != CUCTRL_OK) bad++;
        totals.push_back(st.total_us);
        if (run_step_checksum(w, (hipStream_t) cuctrl_stream_handle(s), iters, nullptr) != sum_ref) bad++;
    }
    CHECKF(bad == 0, "long loop: %d switches, 0 failures, bit-identical every step (total p50=%.1f us p99=%.1f us)", long_switches, pct(totals, .5), pct(totals, .99));
    cuctrl_stream_destroy(s);

    /* ---- shim smoke test: attach / switch_now / current_mask / detach ---- */
    void * shim_slot = nullptr;
    r = cuctrl_attach(dev, &shim_slot, nullptr, nullptr, nullptr);
    CHECKF(r == CUCTRL_OK && shim_slot != nullptr, "shim attach (slot populated, socket=%s)", cuctrl_socket_path() ? cuctrl_socket_path() : "none");
    if (r == CUCTRL_OK) {
        r = cuctrl_switch_now(half, 0, dev, &st);
        uint32_t cm = 0, crb = 0;
        cuctrl_current_mask(dev, &cm, &crb);
        CHECK(r == CUCTRL_OK && cm == half && crb == half, "shim switch_now(half) + current_mask");
        CHECK(run_step_checksum(w, (hipStream_t) shim_slot, iters, nullptr) == sum_ref, "shim-managed stream produces identical results");
        CHECK(cuctrl_detach() == CUCTRL_OK, "shim detach");
    }
    printf("HW TESTS %s: %d passed, %d failed, %d skipped\n", g_fail ? "FAILED" : "PASSED", g_pass, g_fail, g_skip);
    return g_fail ? 1 : 0;
}
