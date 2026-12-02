/*
 * workload.h - shared compute-bound step kernel used by examples, tests and the
 * benchmark (header-only, compiled with hipcc).
 *
 * The kernel is a serial FMA dependency chain per thread with one float written at
 * the end: runtime scales with the number of CUs available to the stream, unlike a
 * bandwidth-bound copy kernel which saturates the memory system with a few CUs.
 * Results are deterministic (no atomics, no cross-thread order), so a checksum is a
 * valid correctness criterion across masks and mechanisms.
 */
#pragma once

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <vector>

#define HIPCK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    fprintf(stderr, "HIP error: %s at %s:%d -> %s\n", #x, __FILE__, __LINE__, hipGetErrorString(e_)); exit(2); } } while (0)

inline double now_us() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec * 1e6 + (double) ts.tv_nsec / 1e3;
}

__global__ void step_kernel(float * __restrict__ out, int iters) {
    float a = 1.000001f * (float) threadIdx.x + 0.5f;
    float c = 0.0f;
    for (int i = 0; i < iters; ++i) c = fmaf(a, 1.0000001f, c);
    if (out) out[blockIdx.x * blockDim.x + threadIdx.x] = c;
}

struct Workload {
    int grid, block, n;
    int untouched = 0;                 /* values still equal to the prime sentinel after a step */
    float * d_out = nullptr;
    std::vector<float> h_out;
    Workload(int grid_ = 160, int block_ = 256) : grid(grid_), block(block_), n(grid_ * block_), h_out((size_t) n) {
        HIPCK(hipMalloc(&d_out, (size_t) n * sizeof(float)));
    }
    ~Workload() { (void) hipFree(d_out); }
    /* Fill the output with 0 (a value the kernel never produces) so that a step that
     * did not execute is detected instead of being mistaken for "identical results". */
    void prime(hipStream_t s) { HIPCK(hipMemsetAsync(d_out, 0, (size_t) n * sizeof(float), s)); }
    void launch(hipStream_t s, int iters) { step_kernel<<<grid, block, 0, s>>>(d_out, iters); }
    /* Synchronize + copy back; returns the checksum (NaN if the kernel did not write). */
    double finish(hipStream_t s) {
        HIPCK(hipStreamSynchronize(s));
        HIPCK(hipMemcpy(h_out.data(), d_out, (size_t) n * sizeof(float), hipMemcpyDeviceToHost));
        double sum = 0;
        untouched = 0;
        for (float v : h_out) { if (v == 0.0f) untouched++; sum += (double) v; }
        return untouched ? NAN : sum;
    }
};

/* Sustained load for `ms` so that GPU clocks reach their steady state before any
 * timing (APUs idle at a few hundred MHz and ramp up under load). */
inline void warm_up_gpu(hipStream_t s, Workload & w, double ms) {
    double t0 = now_us();
    while (now_us() - t0 < ms * 1e3) {
        w.launch(s, 2000);
        HIPCK(hipStreamSynchronize(s));
    }
}

/* Calibrate `iters` so that one step takes ~target_ms on the given stream. A warm-up
 * launch is discarded first: the first kernel launch of a process includes code-object
 * loading and would otherwise skew the calibration. Two fine measurements are taken
 * and the median used, to be robust against clock ramping. */
inline int calibrate_iters(hipStream_t s, Workload & w, double target_ms) {
    w.launch(s, 500);
    HIPCK(hipStreamSynchronize(s));
    warm_up_gpu(s, w, 300);
    int iters = 2000;
    double t0 = now_us();
    w.launch(s, iters);
    HIPCK(hipStreamSynchronize(s));
    double ms = (now_us() - t0) / 1e3;
    iters = std::max(100, (int) ((double) iters * target_ms / std::max(ms, 1e-3)));
    double a = 0, b = 0;
    for (int k = 0; k < 2; ++k) {
        t0 = now_us();
        w.launch(s, iters);
        HIPCK(hipStreamSynchronize(s));
        double m = (now_us() - t0) / 1e3;
        if (k == 0) a = m; else b = m;
    }
    double med = (a + b) / 2;
    int fine = std::max(100, (int) ((double) iters * target_ms / std::max(med, 1e-3)));
    return (int) ((iters + fine) / 2);
}

inline double pct(std::vector<double> v, double p) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    double k = (v.size() - 1) * p;
    size_t lo = (size_t) k, hi = std::min(lo + 1, v.size() - 1);
    return v[lo] + (v[hi] - v[lo]) * (k - (double) lo);
}

inline uint32_t low_bits(int width, int nbits) { return (nbits >= 32) ? 0xffffffffu : ((1u << nbits) - 1u); }
