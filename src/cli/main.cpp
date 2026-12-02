/*
 * cuctrl - command line front end for ROCm-CUCtrl.
 *
 *   cuctrl doctor [--probe]            GPU / runtime / CU-mask capability report
 *   cuctrl devices                     list GPUs with their mask domain
 *   cuctrl list [--prune]              managed processes (control channel STATUS)
 *   cuctrl status --pid N              status of one managed process
 *   cuctrl set --pid N --mask 0x3ff [--force] [--dev N]
 *   cuctrl reset --pid N [--dev N]     back to the full mask
 *   cuctrl sham --pid N                rebuild the current mask (control experiment)
 *   cuctrl benchmark [...]             runs cuctrl_bench from the same directory
 *
 * Exit status: 0 on OK, 1 on error (the cuctrl status code is printed).
 */
#include "cuctrl.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <strings.h>
#include <vector>

#include <dirent.h>
#include <libgen.h>
#include <sys/stat.h>
#include <unistd.h>

static void usage(FILE * f) {
    fprintf(f,
        "usage: cuctrl <command> [options]\n"
        "  doctor [--probe]                  GPU, runtime and CU-mask capability (probe runs a compute kernel)\n"
        "  devices                           list GPUs\n"
        "  list [--prune]                    managed processes; --prune removes stale sockets\n"
        "  status --pid N                    status of a managed process\n"
        "  set --pid N --mask M [--force] [--dev N]\n"
        "  reset --pid N [--dev N]\n"
        "  sham --pid N                      rebuild the current mask (control)\n"
        "  benchmark [bench options]         run cuctrl_bench (see: cuctrl benchmark --help)\n");
}

static const char * hx(uint32_t m, char * buf, size_t n) {
    snprintf(buf, n, "0x%08x", m);
    return buf;
}

static std::string runtime_dir() {
    char buf[256];
    cuctrl_runtime_dir(buf, sizeof buf);
    return buf;
}

static int parse_mask_arg(const char * s, uint32_t * out) {
    if (!s || !*s) return -1;
    char * end = nullptr;
    unsigned long long v = strtoull(s, &end, 0);
    if (end == s || *end || v > 0xffffffffull) return -1;
    *out = (uint32_t) v;
    return 0;
}

/* ------------------------------------------------------------ compute probe (doctor --probe) */
__global__ void probe_kernel(float * out, int iters) {
    float a = 1.000001f * (float) threadIdx.x + 0.5f;
    float c = 0.0f;
    for (int i = 0; i < iters; ++i) c = fmaf(a, 1.0000001f, c);
    out[blockIdx.x * blockDim.x + threadIdx.x] = c;
}

static double time_probe_ms(hipStream_t s, float * out, int iters, int grid, int block) {
    hipEvent_t e0, e1;
    (void) hipEventCreate(&e0);
    (void) hipEventCreate(&e1);
    probe_kernel<<<grid, block, 0, s>>>(out, iters);
    (void) hipStreamSynchronize(s);
    (void) hipEventRecord(e0, s);
    for (int i = 0; i < 3; ++i) probe_kernel<<<grid, block, 0, s>>>(out, iters);
    (void) hipEventRecord(e1, s);
    (void) hipEventSynchronize(e1);
    float ms = 0;
    (void) hipEventElapsedTime(&ms, e0, e1);
    (void) hipEventDestroy(e0);
    (void) hipEventDestroy(e1);
    return ms / 3.0;
}

/* Runs the same compute-bound kernel under full / half / single-bit masks. */
static int compute_probe(const cuctrl_caps_t & caps) {
    const int grid = std::max(64, caps.mask_width * 8), block = 256;
    float * out = nullptr;
    if (hipMalloc(&out, (size_t) grid * block * sizeof(float)) != hipSuccess) {
        printf("  compute probe: hipMalloc failed\n");
        return 1;
    }
    uint32_t full = caps.global_mask;
    int hw = caps.mask_width / 2;
    uint32_t half = (hw >= 1) ? ((1u << hw) - 1u) & full : full;
    uint32_t one  = full & (~full + 1);
    hipStream_t raw = nullptr;
    (void) hipStreamCreate(&raw);
    /* calibrate: ~20 ms at the full mask */
    int iters = 2000;
    double ms = time_probe_ms(raw, out, iters, grid, block);
    iters = std::max(100, (int) (iters * 20.0 / std::max(ms, 1e-3)));
    (void) hipStreamDestroy(raw);
    double base = 0;
    struct { const char * tag; uint32_t m; } cases[] = {{"full", full}, {"half", half}, {"single-bit", one}};
    for (auto & c : cases) {
        cuctrl_stream_t * st = nullptr;
        if (cuctrl_stream_create(caps.device, c.m, &st, nullptr) != CUCTRL_OK) {
            printf("  compute probe %-11s mask=0x%08x : stream creation failed\n", c.tag, c.m);
            continue;
        }
        double t = time_probe_ms((hipStream_t) cuctrl_stream_handle(st), out, iters, grid, block);
        if (base == 0) base = t;
        printf("  compute probe %-11s mask=0x%08x : %6.2f ms  (%.2fx slower than full)\n", c.tag, c.m, t, t / base);
        cuctrl_stream_destroy(st);
    }
    (void) hipFree(out);
    printf("  -> if 'half' is not ~2x slower, the kernel is not compute-bound or the mask is not enforced\n");
    return 0;
}

/* ------------------------------------------------------------ doctor / devices */
static void print_caps(const cuctrl_caps_t & c) {
    char b[32];
    printf("device %d : %s (%s)\n", c.device, c.name, c.gcn_arch);
    printf("  HIP runtime %d, driver %d; hipDeviceProp.multiProcessorCount=%d\n",
           c.runtime_version, c.driver_version, c.hip_mp_count);
    printf("  CU mask   : %s; valid mask bits=%d; physical mask=%s\n",
           c.cu_mask_supported ? "supported (create+readback verified)" : "NOT supported",
           c.mask_width, hx(c.phys_mask, b, sizeof b));
    if (c.global_mask_active)
        printf("  global    : ROC_GLOBAL_CU_MASK active -> allowed domain %s (physical width not observable)\n",
               hx(c.global_mask, b, sizeof b));
}

static void mask_domain_report(const cuctrl_caps_t & c) {
    char b[32], b2[32];
    uint32_t rb = 0;
    int hw = c.mask_width / 2;
    struct { const char * tag; uint32_t m; } probes[] = {
        {"all-ones      ", 0xffffffffu},
        {"zero          ", 0x00000000u},
        {"lowest half   ", (hw >= 1 ? ((1u << hw) - 1u) : 1u) & c.phys_mask},
        {"highest half  ", (hw >= 1 ? (c.phys_mask & ~((1u << hw) - 1u)) : c.phys_mask)},
        {"alternating   ", 0x55555555u & c.phys_mask},
        {"one bit above ", (c.mask_width < 32 ? (1u << c.mask_width) : 0u)},
    };
    printf("  mask probe (unvalidated create -> readback):\n");
    for (auto & p : probes) {
        int r = cuctrl_probe_mask(c.device, p.m, &rb);
        if (r != CUCTRL_OK) { printf("    %s req=%s : create failed (%s)\n", p.tag, hx(p.m, b, sizeof b), cuctrl_strerror(r)); continue; }
        printf("    %s req=%s -> readback=%s%s\n", p.tag, hx(p.m, b, sizeof b), hx(rb, b2, sizeof b2),
               (rb == p.m) ? "" : "   (SILENTLY CHANGED by runtime -> rejected by validation)");
    }
}

static int cmd_doctor(bool probe) {
    int n = cuctrl_device_count();
    printf("ROCm-CUCtrl doctor (ABI %d)\n", CUCTRL_ABI_VERSION);
    if (n <= 0) { printf("no HIP devices visible (check GPU group membership / /dev/kfd)\n"); return 1; }
    for (int d = 0; d < n; ++d) {
        cuctrl_caps_t c;
        int r = cuctrl_get_caps(d, &c);
        if (r != CUCTRL_OK) { printf("device %d : cuctrl_get_caps failed: %s\n", d, cuctrl_strerror(r)); continue; }
        print_caps(c);
        if (c.cu_mask_supported) mask_domain_report(c);
        if (probe) compute_probe(c);
    }
    printf("control channel: runtime dir %s (0700); one socket per pid; peers must share the uid\n", runtime_dir().c_str());
    printf("application integration: link libcuctrl_shim (or dlopen it) and call cuctrl_attach() + "
           "cuctrl_safe_point*() on the GPU submission thread. LD_PRELOAD is NOT used.\n");
    printf("static per-process masking without any code: ROC_GLOBAL_CU_MASK=0x3ff (runtime env; see docs/compatibility.md)\n");
    return 0;
}

static int cmd_devices() {
    int n = cuctrl_device_count();
    if (n <= 0) { printf("no HIP devices visible\n"); return 1; }
    printf("%-3s %-40s %-8s %-9s %-11s %s\n", "id", "name", "arch", "mask bits", "physical", "global");
    for (int d = 0; d < n; ++d) {
        cuctrl_caps_t c;
        if (cuctrl_get_caps(d, &c) != CUCTRL_OK) { printf("%-3d (get_caps failed)\n", d); continue; }
        char b[32], b2[32];
        printf("%-3d %-40s %-8s %-9d %-11s %s\n", d, c.name, c.gcn_arch, c.mask_width, hx(c.phys_mask, b, sizeof b),
               c.global_mask_active ? hx(c.global_mask, b2, sizeof b2) : "-");
    }
    return 0;
}

/* ------------------------------------------------------------ managed processes */
static std::string kv(const std::string & rep, const char * key) {
    std::string k = std::string(key) + "=";
    size_t p = rep.find(k);
    if (p == std::string::npos) return "";
    size_t e = rep.find(' ', p);
    return rep.substr(p + k.size(), e == std::string::npos ? std::string::npos : e - p - k.size());
}

static std::vector<std::string> list_sockets() {
    std::vector<std::string> v;
    DIR * d = opendir(runtime_dir().c_str());
    if (!d) return v;
    while (dirent * e = readdir(d)) {
        std::string n = e->d_name;
        if (n.size() > 5 && n.substr(n.size() - 5) == ".sock") v.push_back(runtime_dir() + "/" + n);
    }
    closedir(d);
    std::sort(v.begin(), v.end());
    return v;
}

static int cmd_list(bool prune) {
    auto socks = list_sockets();
    if (socks.empty()) { printf("no managed processes (runtime dir %s)\n", runtime_dir().c_str()); return 0; }
    printf("%-8s %-4s %-9s %-11s %-11s %-9s %-6s %s\n", "PID", "DEV", "MODE", "MASK", "READBACK", "SWITCHES", "FAILS", "POOL");
    for (auto & s : socks) {
        char rep[1024];
        int r = cuctrl_client_request(s.c_str(), "STATUS", rep, sizeof rep, 1500);
        std::string pid = s.substr(s.rfind('/') + 1);
        pid = pid.substr(0, pid.size() - 5);
        if (r != CUCTRL_OK) {
            printf("%-8s %s\n", pid.c_str(), r == CUCTRL_E_NOT_FOUND ? "(stale: not running)" : cuctrl_strerror(r));
            if (prune && r == CUCTRL_E_NOT_FOUND) { unlink(s.c_str()); printf("         pruned\n"); }
            continue;
        }
        std::string R = rep;
        printf("%-8s %-4s %-9s %-11s %-11s %-9s %-6s %s\n", kv(R, "pid").c_str(), kv(R, "dev0").c_str(),
               kv(R, "mode0").c_str(), kv(R, "mask0").c_str(), kv(R, "readback0").c_str(),
               kv(R, "switches0").c_str(), kv(R, "fails0").c_str(), kv(R, "pool0").c_str());
    }
    return 0;
}

static int cmd_status(long pid) {
    char path[512];
    snprintf(path, sizeof path, "%s/%ld.sock", runtime_dir().c_str(), pid);
    char rep[1024];
    int r = cuctrl_client_request(path, "STATUS", rep, sizeof rep, 1500);
    if (r != CUCTRL_OK) { fprintf(stderr, "cuctrl: pid %ld: %s (%s)\n", pid, cuctrl_strerror(r), rep); return 1; }
    std::string R = rep;                       /* one key=value per line */
    size_t p = 0;
    while (p < R.size()) {
        size_t e = R.find(' ', p);
        printf("  %s\n", R.substr(p, (e == std::string::npos ? R.size() : e) - p).c_str());
        p = (e == std::string::npos) ? R.size() : e + 1;
    }
    return 0;
}

static int send_and_print(long pid, const std::string & req) {
    char path[512];
    snprintf(path, sizeof path, "%s/%ld.sock", runtime_dir().c_str(), pid);
    char rep[1024];
    int r = cuctrl_client_request(path, req.c_str(), rep, sizeof rep, 15000);
    if (r != CUCTRL_OK) { fprintf(stderr, "cuctrl: pid %ld: %s\n           %s\n", pid, cuctrl_strerror(r), rep); return 1; }
    std::string R = rep;
    if (R.rfind("OK", 0) != 0) { fprintf(stderr, "%s\n", R.c_str()); return 1; }
    printf("%s\n", R.c_str());
    if (R.find("total_us=") != std::string::npos)
        printf("  switch total %s us (sync %s, create %s, readback %s, commit %s, destroy %s, fence %s); "
               "command->effective %s us\n",
               kv(R, "total_us").c_str(), kv(R, "sync_us").c_str(), kv(R, "create_us").c_str(),
               kv(R, "readback_us").c_str(), kv(R, "commit_us").c_str(), kv(R, "destroy_us").c_str(),
               kv(R, "fence_us").c_str(), kv(R, "cmd_to_effective_us").c_str());
    return 0;
}

static int cmd_benchmark(int argc, char ** argv) {
    char exe[4096];
    ssize_t n = readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (n <= 0) { fprintf(stderr, "cuctrl: cannot locate cuctrl_bench\n"); return 1; }
    exe[n] = 0;
    std::string bench = std::string(dirname(exe)) + "/cuctrl_bench";
    std::vector<char *> args;
    args.push_back(const_cast<char *>(bench.c_str()));
    for (int i = 0; i < argc; ++i) args.push_back(argv[i]);
    args.push_back(nullptr);
    execv(bench.c_str(), args.data());
    fprintf(stderr, "cuctrl: cannot exec %s (build with CUCTRL_BUILD_HIP=ON)\n", bench.c_str());
    return 1;
}

int main(int argc, char ** argv) {
    if (argc < 2) { usage(stderr); return 1; }
    std::string cmd = argv[1];
    if (cmd == "-h" || cmd == "--help" || cmd == "help") { usage(stdout); return 0; }
    if (cmd == "doctor")    { return cmd_doctor(argc > 2 && !strcmp(argv[2], "--probe")); }
    if (cmd == "devices")   { return cmd_devices(); }
    if (cmd == "list")      { return cmd_list(argc > 2 && !strcmp(argv[2], "--prune")); }
    if (cmd == "benchmark") { return cmd_benchmark(argc - 2, argv + 2); }

    /* --pid based commands */
    long pid = -1;
    int dev = -1;
    bool force = false, have_mask = false;
    uint32_t mask = 0;
    for (int i = 2; i < argc; ++i) {
        if (!strcmp(argv[i], "--pid") && i + 1 < argc) pid = atol(argv[++i]);
        else if (!strcmp(argv[i], "--mask") && i + 1 < argc) {
            if (parse_mask_arg(argv[i + 1], &mask) != 0) { fprintf(stderr, "cuctrl: bad mask '%s'\n", argv[i + 1]); return 1; }
            have_mask = true;
            ++i;
        }
        else if (!strcmp(argv[i], "--force")) force = true;
        else if (!strcmp(argv[i], "--dev") && i + 1 < argc) dev = atoi(argv[++i]);
        else { fprintf(stderr, "cuctrl: unknown option '%s'\n\n", argv[i]); usage(stderr); return 1; }
    }
    if (pid <= 0) { fprintf(stderr, "cuctrl: --pid N is required\n"); return 1; }
    if (cmd == "status") return cmd_status(pid);
    if (cmd == "set") {
        if (!have_mask) { fprintf(stderr, "cuctrl: set requires --mask\n"); return 1; }
        char m[32];
        snprintf(m, sizeof m, "0x%08x", mask);
        std::string req = std::string("SET ") + m + (force ? " FORCE" : "") + (dev >= 0 ? " dev=" + std::to_string(dev) : "");
        return send_and_print(pid, req);
    }
    if (cmd == "reset") return send_and_print(pid, std::string("RESET") + (dev >= 0 ? " dev=" + std::to_string(dev) : ""));
    if (cmd == "sham")  return send_and_print(pid, std::string("SHAM") + (dev >= 0 ? " dev=" + std::to_string(dev) : ""));
    fprintf(stderr, "cuctrl: unknown command '%s'\n\n", cmd.c_str());
    usage(stderr);
    return 1;
}
