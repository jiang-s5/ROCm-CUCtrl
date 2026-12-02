/*
 * cuctrl_worker - a long-running managed process for the shim/control-channel demo.
 *
 * It attaches its stream variable to the shim (libcuctrl_shim), then runs compute
 * steps in a loop and calls cuctrl_safe_point_dev() at every step boundary, i.e.
 * exactly the integration an application needs. Masks are then changed from the CLI:
 *
 *   cuctrl_worker --step-ms 8 --steps 1000 &          # prints its pid and socket
 *   cuctrl set --pid <pid> --mask 0x3ff
 *   cuctrl status --pid <pid>
 *
 * Options: --mode recreate|pool  --initial 0x..  --pool 0x..,0x..  --step-ms 8 --steps N --device D
 * Output: one line per step:  step=<i> mask=0x.. readback=0x.. step_ms=<ms> gap_ms=<ms> checksum=<..>
 */
#include "cuctrl.h"
#include "../common/workload.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <signal.h>
#include <unistd.h>

static std::atomic<int> g_stop{0};
static std::atomic<int> g_pause{0};
static void on_signal(int) { g_stop = 1; }
static void on_usr1(int) { g_pause = 1; }

static uint32_t parse_mask(const char * s, uint32_t dflt) {
    return (s && *s) ? (uint32_t) strtoull(s, nullptr, 0) : dflt;
}

int main(int argc, char ** argv) {
    int mode = CUCTRL_MODE_RECREATE, steps = 100000, dev = -1;
    double step_ms = 8.0, idle_ms = 0.0, pause_ms = 0.0;
    uint32_t initial = 0;
    uint32_t pool[8];
    int npool = 0;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--mode") && i + 1 < argc) mode = !strcmp(argv[i + 1], "pool") ? CUCTRL_MODE_POOL : CUCTRL_MODE_RECREATE, ++i;
        else if (!strcmp(argv[i], "--initial") && i + 1 < argc) initial = parse_mask(argv[++i], 0);
        else if (!strcmp(argv[i], "--pool") && i + 1 < argc) {
            char buf[256];
            snprintf(buf, sizeof buf, "%s", argv[++i]);
            for (char * tok = strtok(buf, ","); tok && npool < 8; tok = strtok(nullptr, ",")) pool[npool++] = (uint32_t) strtoull(tok, nullptr, 0);
        }
        else if (!strcmp(argv[i], "--step-ms") && i + 1 < argc) step_ms = atof(argv[++i]);
        else if (!strcmp(argv[i], "--idle-ms") && i + 1 < argc) idle_ms = atof(argv[++i]);
        else if (!strcmp(argv[i], "--pause-ms") && i + 1 < argc) pause_ms = atof(argv[++i]);
        else if (!strcmp(argv[i], "--steps") && i + 1 < argc) steps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--device") && i + 1 < argc) dev = atoi(argv[++i]);
        else { fprintf(stderr, "usage: cuctrl_worker [--mode recreate|pool] [--initial M] [--pool M,M] [--step-ms 8] [--idle-ms 0] "
                               "[--pause-ms X] [--steps N] [--device D]\n"); return 1; }
    }
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    signal(SIGUSR1, on_usr1);                      /* pause (no safe points) for --pause-ms */

    cuctrl_caps_t caps;
    if (cuctrl_get_caps(dev, &caps) != CUCTRL_OK || !caps.cu_mask_supported) {
        fprintf(stderr, "cuctrl_worker: CU mask not supported\n");
        return 1;
    }
    dev = caps.device;
    uint32_t full = caps.global_mask;
    uint32_t half = full & low_bits(caps.mask_width, caps.mask_width / 2);
    if (npool == 0) { pool[npool++] = full; pool[npool++] = half; }
    if (!initial) initial = (mode == CUCTRL_MODE_POOL) ? pool[0] : full;

    void * stream_slot = nullptr;
    cuctrl_attach_opts_t opts;
    memset(&opts, 0, sizeof opts);
    opts.mode = mode;
    opts.initial_mask = initial;
    opts.pool_masks = pool;
    opts.n_pool = npool;
    int r = cuctrl_attach(dev, &stream_slot, nullptr, nullptr, &opts);
    if (r != CUCTRL_OK) {
        fprintf(stderr, "cuctrl_worker: attach failed: %s\n", cuctrl_strerror(r));
        return 1;
    }

    Workload w(caps.mask_width * 8, 256);
    int iters = calibrate_iters((hipStream_t) stream_slot, w, step_ms);
    printf("READY pid=%d dev=%d socket=%s mode=%s mask=0x%08x iters=%d\n", (int) getpid(), dev,
           cuctrl_socket_path() ? cuctrl_socket_path() : "(none)", mode == CUCTRL_MODE_POOL ? "pool" : "recreate",
           initial, iters);
    fflush(stdout);

    double t0 = now_us();
    for (int i = 0; i < steps && !g_stop; ++i) {
        if (g_pause.exchange(0)) {                           /* SIGUSR1: simulate an app that stops submitting work */
            printf("PAUSE step=%d ms=%.0f\n", i, pause_ms);
            fflush(stdout);
            usleep((useconds_t) (pause_ms * 1000));
            t0 = now_us();
        }
        hipStream_t s = (hipStream_t) stream_slot;      /* re-read: it changes at every switch */
        w.prime(s);
        w.launch(s, iters);
        double sum = w.finish(s);
        double t1 = now_us();
        int spr = cuctrl_safe_point_dev(dev);            /* <- the safe execution boundary */
        double t2 = now_us();
        uint32_t m = 0, rb = 0;
        cuctrl_current_mask(dev, &m, &rb);
        printf("step=%d mask=0x%08x readback=0x%08x step_ms=%.3f gap_ms=%.3f safe_point_us=%.1f safe_status=%d checksum=%.6f\n",
               i, m, rb, (t1 - t0) / 1e3, (t2 - t0) / 1e3, t2 - t1, spr, sum);
        fflush(stdout);
        t0 = t2;
        if (idle_ms > 0) {                                   /* duty cycle: leave the GPU to others */
            usleep((useconds_t) (idle_ms * 1000));
            t0 = now_us();
        }
    }
    printf("DONE pid=%d steps=%d\n", (int) getpid(), steps);
    cuctrl_detach();
    return 0;
}
