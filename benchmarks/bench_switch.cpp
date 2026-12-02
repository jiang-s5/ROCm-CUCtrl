/*
 * cuctrl_bench - switch-cost benchmark for the two mechanisms (plus sham control).
 *
 *   cuctrl_bench [--mode recreate|pool|pool-event] [--switches N] [--step-ms 8]
 *                [--sham] [--via-socket] [--req-delay-ms X] [--json out.json] [--device N]
 *
 * Workload: compute-bound steps (~step-ms at the full mask) on the managed stream.
 * At every step boundary the switch is executed (directly via cuctrl_switch_now, or
 * with --via-socket via the control channel and cuctrl_safe_point, which also
 * measures command->effective latency with a request arriving mid-step).
 *
 * Reported per switch: stage costs (us), step time, inter-boundary gap, and the
 * stall = gap - expected step time of the mask the preceding step ran on.
 * Results are deterministic; a checksum is compared across every step.
 */
#include "cuctrl.h"
#include "../examples/common/workload.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

struct Sample {
    double total = 0, sync = 0, create = 0, readback = 0, commit = 0, destroy = 0, fence = 0, cmd = 0;
    double step_ms = 0, gap_ms = 0, stall_ms = 0;
    uint32_t from = 0, to = 0, rb = 0;
    int status = 0, sham = 0;
};

static std::string kv(const std::string & rep, const char * key) {
    std::string k = std::string(key) + "=";
    size_t p = rep.find(k);
    if (p == std::string::npos) return "";
    size_t e = rep.find(' ', p);
    return rep.substr(p + k.size(), e == std::string::npos ? std::string::npos : e - p - k.size());
}

static void usage() {
    fprintf(stderr, "usage: cuctrl_bench [--mode recreate|pool|pool-event] [--switches N] [--step-ms 8] [--sham] "
                    "[--via-socket] [--req-delay-ms X] [--json out.json] [--device N] [--warmup N]\n");
}

int main(int argc, char ** argv) {
    std::string mode = "recreate", json_path;
    int n_switch = 40, dev = -1, warmup = 3;
    double step_ms = 8.0, req_delay_ms = -1.0;
    bool sham = false, via_socket = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--switches" && i + 1 < argc) n_switch = atoi(argv[++i]);
        else if (a == "--step-ms" && i + 1 < argc) step_ms = atof(argv[++i]);
        else if (a == "--sham") sham = true;
        else if (a == "--via-socket") via_socket = true;
        else if (a == "--req-delay-ms" && i + 1 < argc) req_delay_ms = atof(argv[++i]);
        else if (a == "--json" && i + 1 < argc) json_path = argv[++i];
        else if (a == "--device" && i + 1 < argc) dev = atoi(argv[++i]);
        else if (a == "--warmup" && i + 1 < argc) warmup = atoi(argv[++i]);
        else { usage(); return 1; }
    }
    const bool pool = (mode == "pool" || mode == "pool-event");
    unsigned flags = (mode == "pool-event") ? CUCTRL_FLAG_FENCE_EVENT : 0;

    cuctrl_caps_t caps;
    int r = cuctrl_get_caps(dev, &caps);
    if (r != CUCTRL_OK || !caps.cu_mask_supported) { fprintf(stderr, "cuctrl_bench: CU mask unavailable: %s\n", cuctrl_strerror(r)); return 1; }
    dev = caps.device;
    uint32_t full = caps.global_mask;
    uint32_t half = full & low_bits(caps.mask_width, caps.mask_width / 2);

    /* ---- baselines on plain masked streams: step time per mask + determinism ---- */
    Workload w(caps.mask_width * 8, 256);
    double base_full = 0, base_half = 0, ref_sum = 0;
    int iters = 0;
    {
        cuctrl_stream_t * sf = nullptr, * sh = nullptr;
        if (cuctrl_stream_create(dev, full, &sf, nullptr) != CUCTRL_OK || cuctrl_stream_create(dev, half, &sh, nullptr) != CUCTRL_OK) {
            fprintf(stderr, "cuctrl_bench: cannot create baseline streams\n");
            return 1;
        }
        iters = calibrate_iters((hipStream_t) cuctrl_stream_handle(sf), w, step_ms);
        std::vector<double> a, b;
        for (int i = 0; i < 12; ++i) {
            hipStream_t fs = (hipStream_t) cuctrl_stream_handle(sf), hs = (hipStream_t) cuctrl_stream_handle(sh);
            double t0 = now_us();
            w.prime(fs);
            w.launch(fs, iters);
            double s1 = w.finish(fs);
            double t1 = now_us();
            w.prime(hs);
            w.launch(hs, iters);
            double s2 = w.finish(hs);
            double t2 = now_us();
            if (i >= 2) { a.push_back((t1 - t0) / 1e3); b.push_back((t2 - t1) / 1e3); }
            if (ref_sum == 0) ref_sum = s1;
            if (s1 != ref_sum || s2 != ref_sum) { fprintf(stderr, "cuctrl_bench: NON-DETERMINISTIC results across masks (%.6f vs %.6f vs %.6f)\n", ref_sum, s1, s2); return 2; }
        }
        base_full = pct(a, 0.5);
        base_half = pct(b, 0.5);
        cuctrl_stream_destroy(sf);
        cuctrl_stream_destroy(sh);
    }

    /* ---- attach (creates the control channel too) ---- */
    void * slot = nullptr;
    cuctrl_attach_opts_t opts;
    memset(&opts, 0, sizeof opts);
    opts.mode = pool ? CUCTRL_MODE_POOL : CUCTRL_MODE_RECREATE;
    opts.initial_mask = full;
    uint32_t pm[2] = {full, half};
    opts.pool_masks = pm;
    opts.n_pool = 2;
    r = cuctrl_attach(dev, &slot, nullptr, nullptr, &opts);
    if (r != CUCTRL_OK) { fprintf(stderr, "cuctrl_bench: attach failed: %s\n", cuctrl_strerror(r)); return 1; }
    std::string path = cuctrl_socket_path() ? cuctrl_socket_path() : "";
    if (via_socket && path.empty()) { fprintf(stderr, "cuctrl_bench: --via-socket needs a control channel\n"); return 1; }

    printf("cuctrl_bench mode=%s sham=%d via_socket=%d switches=%d step_ms=%.1f dev=%d %s (%s) runtime=%d mask_bits=%d full=0x%08x half=0x%08x\n",
           mode.c_str(), (int) sham, (int) via_socket, n_switch, step_ms, dev, caps.name, caps.gcn_arch, caps.runtime_version,
           caps.mask_width, full, half);
    printf("baseline step time: full=%.2f ms half=%.2f ms (x%.2f slower on half the CUs)\n", base_full, base_half, base_half / base_full);
    fflush(stdout);

    /* ---- main loop ---- */
    std::vector<Sample> samples;
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    uint32_t cur = full;
    double t0 = now_us();
    int checksum_ok = 1, fails = 0;
    for (int i = 0; i < n_switch + warmup; ++i) {
        uint32_t before = cur;                      /* the mask this iteration's step runs on */
        uint32_t target = sham ? cur : ((i % 2 == 0) ? half : full);
        hipStream_t s = (hipStream_t) slot;
        w.prime(s);
        w.launch(s, iters);
        std::future<int> fut;
        char rep[1024] = {0};
        if (via_socket) {
            double delay = req_delay_ms >= 0 ? req_delay_ms : uni(rng) * step_ms;
            usleep((useconds_t) (delay * 1000));
            char req[64];
            snprintf(req, sizeof req, "SET 0x%08x%s", target, sham ? " FORCE" : "");
            std::string p = path;
            fut = std::async(std::launch::async, [p, req, &rep] { return cuctrl_client_request(p.c_str(), req, rep, sizeof rep, 15000); });
        }
        double sum = w.finish(s);
        double t1 = now_us();
        cuctrl_switch_stats_t st;
        memset(&st, 0, sizeof st);
        int rr;
        if (via_socket) {
            /* Like a real application, keep calling the safe point until the pending
             * request has been executed and answered (a request that arrives after a
             * safe point simply waits for the next one). */
            int spin = 0;
            for (;;) {
                rr = cuctrl_safe_point();
                if (fut.wait_for(std::chrono::seconds(0)) == std::future_status::ready) break;
                if (++spin > 40000) break;          /* ~2 s guard */
                usleep(50);
            }
            int cr = fut.get();
            if (cr != CUCTRL_OK) { fprintf(stderr, "cuctrl_bench: SET failed: %s (status %d)\n", rep, cr); fails++; }
            st.total_us = atof(kv(rep, "total_us").c_str());
            st.sync_us = atof(kv(rep, "sync_us").c_str());
            st.create_us = atof(kv(rep, "create_us").c_str());
            st.readback_us = atof(kv(rep, "readback_us").c_str());
            st.commit_us = atof(kv(rep, "commit_us").c_str());
            st.destroy_us = atof(kv(rep, "destroy_us").c_str());
            st.fence_us = atof(kv(rep, "fence_us").c_str());
            st.cmd_to_effective_us = atof(kv(rep, "cmd_to_effective_us").c_str());
            st.readback = (uint32_t) strtoul(kv(rep, "readback").c_str(), nullptr, 16);
            st.sham = atoi(kv(rep, "sham").c_str());
            st.to_mask = (uint32_t) strtoul(kv(rep, "mask").c_str(), nullptr, 16);
        } else {
            rr = cuctrl_switch_now(target, flags | (sham ? CUCTRL_FLAG_FORCE : 0), dev, &st);
            if (rr < 0) { fprintf(stderr, "cuctrl_bench: switch failed: %s\n", cuctrl_strerror(rr)); fails++; }
        }
        double t2 = now_us();
        if (sum != ref_sum) checksum_ok = 0;
        cur = target;
        if (i < warmup) { t0 = t2; continue; }
        Sample x;
        x.total = st.total_us; x.sync = st.sync_us; x.create = st.create_us; x.readback = st.readback_us;
        x.commit = st.commit_us; x.destroy = st.destroy_us; x.fence = st.fence_us; x.cmd = st.cmd_to_effective_us;
        x.step_ms = (t1 - t0) / 1e3;                 /* the step that preceded the switch ran on `cur` */
        x.gap_ms = (t2 - t0) / 1e3;
        x.stall_ms = x.gap_ms - (before == half ? base_half : base_full);   /* extra boundary time caused by the switch */
        x.from = before; x.to = target; x.rb = st.readback; x.status = rr; x.sham = st.sham;
        samples.push_back(x);
        t0 = t2;
    }

    /* ---- aggregate ---- */
    std::vector<double> v_total, v_sync, v_create, v_readback, v_commit, v_destroy, v_fence, v_cmd, v_stall, v_gap;
    int readback_ok = 1;
    for (auto & x : samples) {
        v_total.push_back(x.total); v_sync.push_back(x.sync); v_create.push_back(x.create); v_readback.push_back(x.readback);
        v_commit.push_back(x.commit); v_destroy.push_back(x.destroy); v_fence.push_back(x.fence); v_cmd.push_back(x.cmd);
        v_stall.push_back(x.stall_ms); v_gap.push_back(x.gap_ms);
        if (x.rb != x.to) readback_ok = 0;
        if (x.status < 0) fails++;
    }
    printf("switches=%d fails=%d readback_all_match=%d checksum_identical=%d\n", (int) samples.size(), fails, readback_ok, checksum_ok);
    printf("%-14s %10s %10s %10s %10s\n", "metric", "p50", "p95", "p99", "mean");
    auto row = [](const char * n, std::vector<double> & v, double scale) {
        double m = 0;
        for (double d : v) m += d;
        m = v.empty() ? 0 : m / v.size();
        printf("%-14s %10.1f %10.1f %10.1f %10.1f\n", n, pct(v, .5) * scale, pct(v, .95) * scale, pct(v, .99) * scale, m * scale);
    };
    row("total_us", v_total, 1);
    row("sync_us", v_sync, 1);
    row("create_us", v_create, 1);
    row("readback_us", v_readback, 1);
    row("commit_us", v_commit, 1);
    row("destroy_us", v_destroy, 1);
    row("fence_us", v_fence, 1);
    if (via_socket) row("cmd_eff_us", v_cmd, 1);
    row("stall_ms", v_stall, 1);
    row("gap_ms", v_gap, 1);
    std::vector<double> obs_full, obs_half;
    for (auto & x : samples) (x.from == half ? obs_half : obs_full).push_back(x.step_ms);
    double obs_f = pct(obs_full, .5), obs_h = pct(obs_half, .5);
    printf("observed step time during the loop: full=%.2f ms half=%.2f ms (baseline before the loop: %.2f / %.2f ms)\n", obs_f, obs_h, base_full, base_half);
    printf("stall_ms = inter-boundary gap minus the step time expected for the mask the preceding step ran on\n");

    if (!json_path.empty()) {
        FILE * f = fopen(json_path.c_str(), "w");
        if (f) {
            auto ts = std::chrono::system_clock::now();
            time_t tt = std::chrono::system_clock::to_time_t(ts);
            char tbuf[64];
            strftime(tbuf, sizeof tbuf, "%Y-%m-%dT%H:%M:%SZ", gmtime(&tt));
            auto jrow = [&](const char * n, std::vector<double> & v) {
                double m = 0;
                for (double d : v) m += d;
                m = v.empty() ? 0 : m / v.size();
                fprintf(f, "    \"%s\": {\"p50\": %.1f, \"p95\": %.1f, \"p99\": %.1f, \"mean\": %.1f},\n", n, pct(v, .5), pct(v, .95), pct(v, .99), m);
            };
            fprintf(f, "{\n  \"tool\": \"cuctrl_bench\",\n  \"timestamp_utc\": \"%s\",\n  \"mode\": \"%s\",\n  \"sham\": %s,\n  \"via_socket\": %s,\n", tbuf, mode.c_str(), sham ? "true" : "false", via_socket ? "true" : "false");
            fprintf(f, "  \"environment\": {\"device\": %d, \"name\": \"%s\", \"gcn_arch\": \"%s\", \"hip_runtime_version\": %d, \"hip_mp_count\": %d, \"mask_width\": %d, \"full_mask\": \"0x%08x\", \"half_mask\": \"0x%08x\"},\n",
                    dev, caps.name, caps.gcn_arch, caps.runtime_version, caps.hip_mp_count, caps.mask_width, full, half);
            fprintf(f, "  \"workload\": {\"step_ms_target\": %.1f, \"step_ms_full_median\": %.3f, \"step_ms_half_median\": %.3f, \"grid\": %d, \"block\": %d, \"iters\": %d},\n",
                    step_ms, base_full, base_half, w.grid, w.block, iters);
            fprintf(f, "  \"n_switches\": %d,\n  \"fails\": %d,\n  \"readback_all_match\": %s,\n  \"checksum_identical\": %s,\n",
                    (int) samples.size(), fails, readback_ok ? "true" : "false", checksum_ok ? "true" : "false");
            fprintf(f, "  \"switch_us\": {\n");
            jrow("total", v_total); jrow("sync", v_sync); jrow("create", v_create); jrow("readback", v_readback);
            jrow("commit", v_commit); jrow("destroy", v_destroy); jrow("fence", v_fence);
            if (via_socket) jrow("cmd_to_effective", v_cmd);
            fprintf(f, "    \"_\": 0},\n  \"observed_ms\": {\n");
            jrow("stall", v_stall); jrow("gap", v_gap);
            fprintf(f, "    \"step_full_median\": %.3f,\n    \"step_half_median\": %.3f,\n    \"_\": 0}\n}\n", obs_f, obs_h);
            fclose(f);
            printf("wrote %s\n", json_path.c_str());
        }
    }
    cuctrl_detach();
    return (fails || !readback_ok || !checksum_ok) ? 3 : 0;
}
