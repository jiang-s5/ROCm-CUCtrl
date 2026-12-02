/*
 * ROCm-CUCtrl shim: per-process control channel + safe-point executor.
 *
 * Threading model
 *   server thread : accepts CLI connections on a Unix socket, checks the peer uid
 *                   (SO_PEERCRED), parks a request and waits for its execution.
 *   application   : calls cuctrl_safe_point*() on the thread that submits GPU work.
 *                   Idle cost = one atomic load. A pending request is executed
 *                   inline (Core switch) and its result is handed back.
 *   in-process    : cuctrl_request_mask() behaves like the server side (blocks
 *                   until a safe point runs); cuctrl_switch_now() runs immediately
 *                   on the calling thread.
 *
 * Security: runtime directory 0700 owned by the user; peer uid must match; clients
 * verify socket ownership before connecting. No LD_PRELOAD is involved: nothing in
 * an unmodified application can be switched safely, and nothing pretends otherwise.
 */
#define _GNU_SOURCE
#include "cuctrl.h"

#include <pthread.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/stat.h>
#include <unistd.h>
#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <time.h>

#define REPLY_CAP 1024
#define MAX_SLOTS CUCTRL_MAX_DEVICES
#define MAX_POOL  64
#define DEFAULT_SET_TIMEOUT_MS 5000

typedef struct {
    int              device;
    void           * slot;        /* the application's stream variable */
    cuctrl_commit_fn  app_commit;
    void           * ud;
    int              mode;
    cuctrl_stream_t * st;         /* mode RECREATE */
    cuctrl_pool_t   * pool;       /* mode POOL */
    uint32_t         full_mask;   /* domain mask used by RESET */
    char             pool_list[512]; /* "0x..,0x.." for STATUS (POOL mode) */
    uint32_t         mask, readback;
    uint64_t         switches, fails, shams;
} slot_t;

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_cv;
static pthread_once_t  g_once = PTHREAD_ONCE_INIT;
static slot_t  g_slots[MAX_SLOTS];
static int     g_nslots;
static int     g_pending, g_inflight, g_done, g_stop, g_channel_ok;
static struct { uint32_t mask; unsigned flags; int dev; double req_us; } g_req;
static cuctrl_switch_stats_t g_last;
static uint64_t g_safe_points;
static uint64_t g_sp_calls;                     /* diagnostic: safe-point invocations (opt-in) */
static int      g_count_sp = -1;
static double   g_t0_us;
static int      g_log = -1;
static pthread_t g_tid;
static int      g_lfd = -1;
static char     g_path[100];

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec * 1e6 + (double) ts.tv_nsec / 1e3;
}

static void logf_(const char * fmt, ...) {
    if (g_log < 0) {
        const char * e = getenv("CUCTRL_LOG");
        g_log = (e && *e) ? atoi(e) : 1;
    }
    if (!g_log) return;
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "[cuctrl pid=%d] ", (int) getpid());
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    fflush(stderr);
}

static void once_init(void) {
    pthread_condattr_t a;
    pthread_condattr_init(&a);
    pthread_condattr_setclock(&a, CLOCK_MONOTONIC);
    pthread_cond_init(&g_cv, &a);
    pthread_condattr_destroy(&a);
    g_t0_us = now_us();
}

/* Commit wrapper: make the new handle visible to the application first, then let
 * the application rebind its own state; restore the old handle if it refuses. */
static int shim_commit(void * old_h, void * new_h, void * ud) {
    slot_t * s = (slot_t *) ud;
    if (s->slot) *(void **) s->slot = new_h;
    if (s->app_commit && s->app_commit(old_h, new_h, s->ud) != 0) {
        if (s->slot) *(void **) s->slot = old_h;
        return 1;
    }
    return 0;
}

static void slot_refresh(slot_t * s) {
    if (s->mode == CUCTRL_MODE_POOL) cuctrl_pool_info(s->pool, &s->mask, &s->readback);
    else                              cuctrl_stream_info(s->st, &s->mask, &s->readback);
}

/* Only real switch-stage failures count (validation rejections are refused requests). */
static int is_stage_failure(int r) {
    return r == CUCTRL_E_SYNC || r == CUCTRL_E_CREATE || r == CUCTRL_E_READBACK || r == CUCTRL_E_COMMIT ||
           r == CUCTRL_E_DESTROY || r == CUCTRL_E_HIP || r == CUCTRL_E_CAPTURE;
}

static int slot_switch(slot_t * s, uint32_t mask, unsigned flags, cuctrl_switch_stats_t * st) {
    int r = (s->mode == CUCTRL_MODE_POOL)
        ? cuctrl_pool_switch(s->pool, mask, shim_commit, s, flags, st)
        : cuctrl_stream_switch(s->st, mask, shim_commit, s, flags, st);
    slot_refresh(s);
    if (r == CUCTRL_OK) {
        s->switches++;
        if (st && st->sham) s->shams++;
    } else if (is_stage_failure(r)) {
        s->fails++;
    }
    return r;
}

/* Execute a switch on the calling thread for every slot matching `dev`. */
static int execute(uint32_t mask, unsigned flags, int dev, double req_us, cuctrl_switch_stats_t * out) {
    cuctrl_switch_stats_t acc;
    memset(&acc, 0, sizeof acc);
    acc.status = CUCTRL_OK;
    acc.to_mask = mask;
    int first = 1, nexec = 0;
    for (int i = 0; i < g_nslots; ++i) {
        slot_t * s = &g_slots[i];
        if (dev != CUCTRL_DEV_ALL && dev != s->device) continue;
        cuctrl_switch_stats_t st;
        int r = slot_switch(s, mask, flags, &st);
        nexec++;
        if (first) { acc = st; first = 0; }
        if (r < 0 && acc.status >= 0) { acc.status = r; acc.hip_error = st.hip_error; }
        if (st.total_us > acc.total_us) acc.total_us = st.total_us;
    }
    if (nexec == 0) acc.status = CUCTRL_E_NOT_FOUND;
    acc.cmd_to_effective_us = (now_us() - req_us) - acc.destroy_us;
    *out = acc;
    logf_("switch dev=%d mask=0x%08x->0x%08x readback=0x%08x sham=%d status=%d hip_err=%d "
          "sync_us=%.1f create_us=%.1f readback_us=%.1f commit_us=%.1f destroy_us=%.1f fence_us=%.1f "
          "total_us=%.1f cmd_to_effective_us=%.1f",
          dev, acc.from_mask, acc.to_mask, acc.readback, acc.sham, acc.status, acc.hip_error,
          acc.sync_us, acc.create_us, acc.readback_us, acc.commit_us, acc.destroy_us, acc.fence_us,
          acc.total_us, acc.cmd_to_effective_us);
    return acc.status;
}

static int safe_point_impl(int dev_filter) {
    if (g_count_sp < 0) { const char * e = getenv("CUCTRL_COUNT_SAFE_POINTS"); g_count_sp = (e && *e) ? 1 : 0; }
    if (g_count_sp) __atomic_add_fetch(&g_sp_calls, 1, __ATOMIC_RELAXED);
    if (!__atomic_load_n(&g_pending, __ATOMIC_RELAXED)) return CUCTRL_OK;
    pthread_once(&g_once, once_init);
    pthread_mutex_lock(&g_mu);
    if (!g_pending || (dev_filter >= 0 && g_req.dev != dev_filter && g_req.dev != CUCTRL_DEV_ALL)) {
        pthread_mutex_unlock(&g_mu);
        return CUCTRL_OK;
    }
    uint32_t mask = g_req.mask;
    unsigned flags = g_req.flags;
    int dev = g_req.dev;
    double req_us = g_req.req_us;
    g_pending = 0;
    g_inflight = 1;
    g_safe_points++;
    pthread_mutex_unlock(&g_mu);

    cuctrl_switch_stats_t st;
    int r = execute(mask, flags, dev, req_us, &st);

    pthread_mutex_lock(&g_mu);
    g_last = st;
    g_inflight = 0;
    g_done = 1;
    pthread_cond_broadcast(&g_cv);
    pthread_mutex_unlock(&g_mu);
    return r;
}

int cuctrl_safe_point(void) { return safe_point_impl(-1); }
int cuctrl_safe_point_dev(int device) { return safe_point_impl(device); }

static int set_timeout_ms(void) {
    const char * e = getenv("CUCTRL_SET_TIMEOUT_MS");
    int v = (e && *e) ? atoi(e) : DEFAULT_SET_TIMEOUT_MS;
    return v > 0 ? v : DEFAULT_SET_TIMEOUT_MS;
}

/* Park a request and block until a safe point executes it (or time out). */
static int submit_and_wait(uint32_t mask, unsigned flags, int dev, cuctrl_switch_stats_t * out) {
    pthread_once(&g_once, once_init);
    if (out) memset(out, 0, sizeof *out);
    int timeout_ms = set_timeout_ms();
    pthread_mutex_lock(&g_mu);
    if (g_nslots == 0) { pthread_mutex_unlock(&g_mu); return CUCTRL_E_NOT_FOUND; }
    if (g_pending || g_inflight) { pthread_mutex_unlock(&g_mu); return CUCTRL_E_BUSY; }
    if (dev == -1) dev = g_slots[0].device;
    g_req.mask = mask;
    g_req.flags = flags;
    g_req.dev = dev;
    g_req.req_us = now_us();
    g_pending = 1;
    g_done = 0;
    struct timespec dl;
    clock_gettime(CLOCK_MONOTONIC, &dl);
    dl.tv_sec  += timeout_ms / 1000;
    dl.tv_nsec += (long) (timeout_ms % 1000) * 1000000L;
    if (dl.tv_nsec >= 1000000000L) { dl.tv_sec++; dl.tv_nsec -= 1000000000L; }
    int rc = 0;
    while (!g_done && (rc = pthread_cond_timedwait(&g_cv, &g_mu, &dl)) != ETIMEDOUT) {}
    if (!g_done) {
        g_pending = 0;                         /* a safe point may still be running it */
        pthread_mutex_unlock(&g_mu);
        if (out) { out->status = CUCTRL_E_TIMEOUT; out->to_mask = mask; }
        return CUCTRL_E_TIMEOUT;
    }
    g_done = 0;
    int st = g_last.status;
    if (out) *out = g_last;
    pthread_mutex_unlock(&g_mu);
    return st;
}

int cuctrl_request_mask(uint32_t mask, unsigned flags, int device, cuctrl_switch_stats_t * stats) {
    return submit_and_wait(mask, flags, device, stats);
}

int cuctrl_switch_now(uint32_t mask, unsigned flags, int device, cuctrl_switch_stats_t * stats) {
    pthread_once(&g_once, once_init);
    pthread_mutex_lock(&g_mu);
    if (g_nslots == 0) { pthread_mutex_unlock(&g_mu); return CUCTRL_E_NOT_FOUND; }
    if (g_pending || g_inflight) { pthread_mutex_unlock(&g_mu); return CUCTRL_E_BUSY; }
    g_inflight = 1;
    if (device == -1) device = g_slots[0].device;
    pthread_mutex_unlock(&g_mu);
    cuctrl_switch_stats_t st;
    int r = execute(mask, flags, device, now_us(), &st);
    pthread_mutex_lock(&g_mu);
    g_last = st;
    g_inflight = 0;
    pthread_mutex_unlock(&g_mu);
    if (stats) *stats = st;
    return r;
}

/* ------------------------------------------------------------------ protocol */

static int appf(char * buf, int cap, const char * fmt, ...) {
    size_t len = strlen(buf);
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf + len, (size_t) (cap - (int) len), fmt, ap);
    va_end(ap);
    return (n < 0 || len + (size_t) n >= (size_t) cap) ? -1 : 0;
}

static void format_status(char * rep, int cap) {
    rep[0] = 0;
    pthread_mutex_lock(&g_mu);
    appf(rep, cap, "OK pid=%d abi=%d slots=%d uptime_s=%.1f safe_points=%llu pending=%d channel=%d",
         (int) getpid(), CUCTRL_ABI_VERSION, g_nslots, (now_us() - g_t0_us) / 1e6,
         (unsigned long long) g_safe_points, g_pending, g_channel_ok);
    if (g_count_sp > 0) appf(rep, cap, " sp_calls=%llu", (unsigned long long) __atomic_load_n(&g_sp_calls, __ATOMIC_RELAXED));
    for (int i = 0; i < g_nslots; ++i) {
        slot_t * s = &g_slots[i];
        appf(rep, cap, " dev%d=%d mode%d=%s mask%d=0x%08x readback%d=0x%08x full%d=0x%08x "
                      "switches%d=%llu fails%d=%llu shams%d=%llu pool%d=%s",
             i, s->device, i, s->mode == CUCTRL_MODE_POOL ? "pool" : "recreate",
             i, s->mask, i, s->readback, i, s->full_mask, i, (unsigned long long) s->switches,
             i, (unsigned long long) s->fails, i, (unsigned long long) s->shams, i, s->pool_list);
    }
    pthread_mutex_unlock(&g_mu);
}

static void format_switch_reply(char * rep, int cap, int status, const cuctrl_switch_stats_t * st) {
    uint64_t sw = 0, fl = 0, sh = 0;
    pthread_mutex_lock(&g_mu);
    for (int i = 0; i < g_nslots; ++i) { sw += g_slots[i].switches; fl += g_slots[i].fails; sh += g_slots[i].shams; }
    pthread_mutex_unlock(&g_mu);
    if (status >= 0) {
        snprintf(rep, cap,
                 "OK mask=0x%08x readback=0x%08x sham=%d status=%d sync_us=%.1f create_us=%.1f readback_us=%.1f "
                 "commit_us=%.1f destroy_us=%.1f fence_us=%.1f total_us=%.1f cmd_to_effective_us=%.1f "
                 "switches=%llu fails=%llu shams=%llu slots=%d",
                 st->to_mask, st->readback, st->sham, st->status, st->sync_us, st->create_us, st->readback_us,
                 st->commit_us, st->destroy_us, st->fence_us, st->total_us, st->cmd_to_effective_us,
                 (unsigned long long) sw, (unsigned long long) fl, (unsigned long long) sh, g_nslots);
    } else {
        snprintf(rep, cap, "ERR %d %s (mask=0x%08x readback=0x%08x hip_err=%d sync_us=%.1f create_us=%.1f "
                           "readback_us=%.1f commit_us=%.1f fence_us=%.1f total_us=%.1f)",
                 status, cuctrl_strerror(status), st->to_mask, st->readback, st->hip_error, st->sync_us,
                 st->create_us, st->readback_us, st->commit_us, st->fence_us, st->total_us);
    }
}

static int parse_u32(const char * s, uint32_t * out) {
    if (!s || !*s) return -1;
    char * end = NULL;
    errno = 0;
    unsigned long long v = strtoull(s, &end, 0);    /* accepts 0x.., decimal, octal */
    if (errno || end == s || *end || v > 0xffffffffull) return -1;
    *out = (uint32_t) v;
    return 0;
}

/* Request line: PING | STATUS | SET <mask> [FORCE] [dev=N|all] | RESET [dev=N|all] | SHAM [dev=N|all] */
static void handle_request(char * line, char * rep, int cap) {
    char * save = NULL;
    rep[0] = 0;
    char * cmd = strtok_r(line, " \t\r\n", &save);
    if (!cmd) { snprintf(rep, cap, "ERR %d empty request", CUCTRL_E_PROTOCOL); return; }
    if (!strcasecmp(cmd, "PING")) {
        snprintf(rep, cap, "OK pong abi=%d pid=%d", CUCTRL_ABI_VERSION, (int) getpid());
        return;
    }
    if (!strcasecmp(cmd, "STATUS")) { format_status(rep, cap); return; }
    if (!strcasecmp(cmd, "SET") || !strcasecmp(cmd, "RESET") || !strcasecmp(cmd, "SHAM")) {
        int is_set = !strcasecmp(cmd, "SET");
        uint32_t mask = 0;
        unsigned flags = 0;
        int dev = -1;
        char * a = strtok_r(NULL, " \t\r\n", &save);
        if (is_set) {
            if (!a || parse_u32(a, &mask) != 0) {
                snprintf(rep, cap, "ERR %d usage: SET <mask> [FORCE] [dev=N|all]", CUCTRL_E_PROTOCOL);
                return;
            }
        }
        while ((a = strtok_r(NULL, " \t\r\n", &save)) != NULL) {
            uint32_t d;
            if (!strcasecmp(a, "FORCE")) flags |= CUCTRL_FLAG_FORCE;
            else if (!strcasecmp(a, "all")) dev = CUCTRL_DEV_ALL;
            else if (!strncasecmp(a, "dev=", 4) && parse_u32(a + 4, &d) == 0 && d < 1024) dev = (int) d;
            else { snprintf(rep, cap, "ERR %d bad argument '%s'", CUCTRL_E_PROTOCOL, a); return; }
        }
        if (!is_set) {                            /* resolve mask from current state */
            pthread_mutex_lock(&g_mu);
            if (g_nslots == 0) { pthread_mutex_unlock(&g_mu); snprintf(rep, cap, "ERR %d no attached stream", CUCTRL_E_NOT_FOUND); return; }
            slot_t * s = &g_slots[0];
            if (dev >= 0) {
                s = NULL;
                for (int i = 0; i < g_nslots; ++i) if (g_slots[i].device == dev) s = &g_slots[i];
                if (!s) { pthread_mutex_unlock(&g_mu); snprintf(rep, cap, "ERR %d device %d not attached", CUCTRL_E_NOT_FOUND, dev); return; }
            }
            if (!strcasecmp(cmd, "RESET")) mask = s->full_mask;
            else { mask = s->mask; flags |= CUCTRL_FLAG_FORCE; }
            pthread_mutex_unlock(&g_mu);
        }
        if (dev >= 0) {                            /* fail fast: no safe point could ever run this */
            pthread_mutex_lock(&g_mu);
            int found = 0;
            for (int i = 0; i < g_nslots; ++i) if (g_slots[i].device == dev) found = 1;
            int n = g_nslots;
            pthread_mutex_unlock(&g_mu);
            if (n == 0) { snprintf(rep, cap, "ERR %d no attached stream", CUCTRL_E_NOT_FOUND); return; }
            if (!found) { snprintf(rep, cap, "ERR %d device %d not attached", CUCTRL_E_NOT_FOUND, dev); return; }
        }
        if (is_set) {                             /* refuse invalid masks before parking the request */
            pthread_mutex_lock(&g_mu);
            int vr = CUCTRL_OK;
            int target = (dev == -1 && g_nslots > 0) ? g_slots[0].device : dev;
            for (int i = 0; i < g_nslots && vr == CUCTRL_OK; ++i) {
                if (target != CUCTRL_DEV_ALL && target != g_slots[i].device) continue;
                slot_t * sl = &g_slots[i];
                vr = (sl->mode == CUCTRL_MODE_POOL) ? cuctrl_pool_validate(sl->pool, mask) : cuctrl_stream_validate(sl->st, mask);
            }
            pthread_mutex_unlock(&g_mu);
            if (vr != CUCTRL_OK) { snprintf(rep, cap, "ERR %d %s", vr, cuctrl_strerror(vr)); return; }
        }
        cuctrl_switch_stats_t st;
        int r = submit_and_wait(mask, flags, dev, &st);
        format_switch_reply(rep, cap, r, &st);
        return;
    }
    snprintf(rep, cap, "ERR %d unknown command '%s'", CUCTRL_E_PROTOCOL, cmd);
}

static int send_all(int fd, const char * s, size_t n) {
    while (n > 0) {
        ssize_t k = send(fd, s, n, MSG_NOSIGNAL);
        if (k <= 0) return -1;
        s += k;
        n -= (size_t) k;
    }
    return 0;
}

static void handle_conn(int fd) {
    struct ucred cr;
    socklen_t cl = sizeof cr;
    static const char denied[] = "ERR -42 permission denied (uid mismatch)\n";
    if (getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &cr, &cl) != 0 || cr.uid != getuid()) {
        send_all(fd, denied, sizeof denied - 1);
        return;
    }
    struct timeval tv = { 2, 0 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
    char buf[256];
    ssize_t n = recv(fd, buf, sizeof buf - 1, 0);
    if (n <= 0) return;
    buf[n] = 0;
    char rep[REPLY_CAP];
    handle_request(buf, rep, sizeof rep);
    size_t len = strlen(rep);
    if (len + 1 < sizeof rep) { rep[len++] = '\n'; rep[len] = 0; }
    send_all(fd, rep, len);
}

static void * server_main(void * arg) {
    (void) arg;
    for (;;) {
        int fd = accept(g_lfd, NULL, NULL);
        if (fd < 0) {
            if (__atomic_load_n(&g_stop, __ATOMIC_RELAXED)) break;
            if (errno == EINTR) continue;
            usleep(1000);
            continue;
        }
        handle_conn(fd);
        close(fd);
    }
    return NULL;
}

static void channel_close(void) {
    if (g_lfd >= 0) {
        int fd = g_lfd;
        g_lfd = -1;
        shutdown(fd, SHUT_RDWR);
        close(fd);
        unlink(g_path);
        g_channel_ok = 0;
    }
}

static void channel_atexit(void) { channel_close(); }

/* Called with g_mu held. */
static int channel_start(void) {
    if (g_lfd >= 0) return CUCTRL_OK;
    char dir[96];
    cuctrl_runtime_dir(dir, sizeof dir);
    struct stat st;
    if (mkdir(dir, 0700) != 0 && errno != EEXIST) {
        logf_("control channel disabled: mkdir %s failed: %s", dir, strerror(errno));
        return CUCTRL_E_PERM;
    }
    if (stat(dir, &st) != 0 || !S_ISDIR(st.st_mode) || st.st_uid != getuid() || (st.st_mode & 0077)) {
        logf_("control channel disabled: %s must be a directory owned by uid %d with mode 0700", dir, (int) getuid());
        return CUCTRL_E_PERM;
    }
    snprintf(g_path, sizeof g_path, "%s/%d.sock", dir, (int) getpid());
    unlink(g_path);                               /* stale socket of a recycled pid */
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) { logf_("control channel disabled: socket(): %s", strerror(errno)); return CUCTRL_E_PERM; }
    struct sockaddr_un a;
    memset(&a, 0, sizeof a);
    a.sun_family = AF_UNIX;
    strncpy(a.sun_path, g_path, sizeof a.sun_path - 1);
    if (bind(fd, (struct sockaddr *) &a, sizeof a) != 0 || listen(fd, 8) != 0) {
        logf_("control channel disabled: bind/listen %s: %s", g_path, strerror(errno));
        close(fd);
        unlink(g_path);
        return CUCTRL_E_PERM;
    }
    chmod(g_path, 0600);
    g_lfd = fd;
    if (pthread_create(&g_tid, NULL, server_main, NULL) != 0) {
        logf_("control channel disabled: pthread_create failed");
        channel_close();
        return CUCTRL_E_PERM;
    }
    pthread_detach(g_tid);
    atexit(channel_atexit);
    g_channel_ok = 1;
    return CUCTRL_OK;
}

/* ------------------------------------------------------------------ attach */

static void pool_list_str(char * dst, int cap, const uint32_t * m, int n) {
    dst[0] = 0;
    for (int i = 0; i < n; ++i) {
        size_t len = strlen(dst);
        if ((int) len >= cap - 12) break;
        snprintf(dst + len, (size_t) (cap - (int) len), "%s0x%08x", i ? "," : "", m[i]);
    }
}

int cuctrl_attach(int device, void ** stream_slot, cuctrl_commit_fn commit, void * user_data,
                  const cuctrl_attach_opts_t * opts) {
    if (!stream_slot) return CUCTRL_E_ARG;
    cuctrl_attach_opts_t o;
    memset(&o, 0, sizeof o);
    o.mode = CUCTRL_MODE_RECREATE;
    const char * e = getenv("CUCTRL_MODE");
    if (e && *e && !strcasecmp(e, "pool")) o.mode = CUCTRL_MODE_POOL;
    if (opts) o = *opts;
    pthread_once(&g_once, once_init);

    cuctrl_caps_t caps;
    int r = cuctrl_get_caps(device, &caps);
    if (r != CUCTRL_OK) return r;
    if (!caps.cu_mask_supported) return CUCTRL_E_NOSUP;

    uint32_t init = o.initial_mask;
    if (!init) {
        const char * im = getenv("CUCTRL_INITIAL_MASK");
        init = (im && *im) ? (uint32_t) strtoul(im, NULL, 0) : caps.global_mask;
    }
    uint32_t pm[MAX_POOL];
    int npm = 0;
    if (o.mode == CUCTRL_MODE_POOL) {
        if (o.pool_masks && o.n_pool > 0) {
            for (; npm < o.n_pool && npm < MAX_POOL; ++npm) pm[npm] = o.pool_masks[npm];
        } else {
            const char * pe = getenv("CUCTRL_POOL_MASKS");   /* "0xfffff,0x3ff,0xffc00" */
            if (pe && *pe) {
                char buf[512];
                snprintf(buf, sizeof buf, "%s", pe);
                char * save = NULL;
                for (char * tok = strtok_r(buf, ",; ", &save); tok && npm < MAX_POOL; tok = strtok_r(NULL, ",; ", &save)) {
                    if (parse_u32(tok, &pm[npm]) == 0) npm++;
                }
            }
        }
        if (npm == 0) pm[npm++] = caps.global_mask;
        int have = 0;
        for (int i = 0; i < npm; ++i) if (pm[i] == init) have = 1;
        if (!have && npm < MAX_POOL) pm[npm++] = init;
        for (int i = 1; i < npm; ++i) if (pm[i] == init) { pm[i] = pm[0]; pm[0] = init; }   /* current = init */
    }

    pthread_mutex_lock(&g_mu);
    /* Several application contexts may submit work for the same device (llama.cpp creates
     * one ggml_backend_cuda_context for loading and another for inference): every context
     * gets its own managed stream; requests target all slots of the device. */
    if (g_nslots >= MAX_SLOTS) { pthread_mutex_unlock(&g_mu); return CUCTRL_E_ARG; }

    slot_t s;
    memset(&s, 0, sizeof s);
    s.device     = caps.device;
    s.slot       = stream_slot;
    s.app_commit = commit;
    s.ud         = user_data;
    s.mode       = o.mode;
    s.full_mask  = caps.global_mask;
    double t0 = now_us();
    if (o.mode == CUCTRL_MODE_POOL) {
        cuctrl_switch_stats_t pst;
        r = cuctrl_pool_create(caps.device, pm, npm, &s.pool, &pst);
        if (r == CUCTRL_OK) {
            cuctrl_pool_info(s.pool, &s.mask, &s.readback);
            pool_list_str(s.pool_list, sizeof s.pool_list, pm, npm);
        }
    } else {
        r = cuctrl_stream_create(caps.device, init, &s.st, NULL);
        if (r == CUCTRL_OK) {
            cuctrl_stream_info(s.st, &s.mask, &s.readback);
            snprintf(s.pool_list, sizeof s.pool_list, "-");
        }
    }
    double attach_us = now_us() - t0;
    if (r != CUCTRL_OK) {
        pthread_mutex_unlock(&g_mu);
        logf_("attach dev=%d FAILED status=%d (%s) mode=%s mask=0x%08x", caps.device, r, cuctrl_strerror(r),
              o.mode == CUCTRL_MODE_POOL ? "pool" : "recreate", init);
        return r;
    }
    void * h = (o.mode == CUCTRL_MODE_POOL) ? cuctrl_pool_handle(s.pool) : cuctrl_stream_handle(s.st);
    *stream_slot = h;
    if (commit && commit(NULL, h, user_data) != 0) {
        *stream_slot = NULL;
        if (o.mode == CUCTRL_MODE_POOL) cuctrl_pool_destroy(s.pool); else cuctrl_stream_destroy(s.st);
        pthread_mutex_unlock(&g_mu);
        logf_("attach dev=%d refused by application commit callback", caps.device);
        return CUCTRL_E_COMMIT;
    }
    g_slots[g_nslots] = s;
    int slot_idx = g_nslots;
    g_nslots++;
    int cr = channel_start();
    pthread_mutex_unlock(&g_mu);
    logf_("attach dev=%d slot=%d mode=%s mask=0x%08x readback=0x%08x full=0x%08x attach_us=%.0f pool=%s channel=%s",
          caps.device, slot_idx, o.mode == CUCTRL_MODE_POOL ? "pool" : "recreate", s.mask, s.readback, s.full_mask, attach_us,
          s.pool_list, cr == CUCTRL_OK ? g_path : "DISABLED");
    return CUCTRL_OK;
}

int cuctrl_detach(void) {
    pthread_once(&g_once, once_init);
    pthread_mutex_lock(&g_mu);
    for (int i = 0; i < g_nslots; ++i) {
        slot_t * s = &g_slots[i];
        if (s->slot) *(void **) s->slot = NULL;  /* the application must fall back to its own stream */
        if (s->mode == CUCTRL_MODE_POOL) cuctrl_pool_destroy(s->pool); else cuctrl_stream_destroy(s->st);
    }
    g_nslots = 0;
    __atomic_store_n(&g_stop, 1, __ATOMIC_RELAXED);
    channel_close();
    pthread_cond_broadcast(&g_cv);
    pthread_mutex_unlock(&g_mu);
    return CUCTRL_OK;
}

const char * cuctrl_socket_path(void) { return g_channel_ok ? g_path : NULL; }

int cuctrl_detach_slot(void ** stream_slot) {
    if (!stream_slot) return CUCTRL_E_ARG;
    pthread_once(&g_once, once_init);
    int removed = 0;
    pthread_mutex_lock(&g_mu);
    for (int i = 0; i < g_nslots; ) {
        if (g_slots[i].slot != stream_slot) { ++i; continue; }
        slot_t * s = &g_slots[i];
        if (s->mode == CUCTRL_MODE_POOL) cuctrl_pool_destroy(s->pool); else cuctrl_stream_destroy(s->st);
        logf_("detach dev=%d slot=%d (application context gone)", s->device, i);
        for (int j = i; j + 1 < g_nslots; ++j) g_slots[j] = g_slots[j + 1];
        g_nslots--;
        removed++;
    }
    pthread_mutex_unlock(&g_mu);
    *stream_slot = NULL;
    return removed ? CUCTRL_OK : CUCTRL_E_NOT_FOUND;
}

int cuctrl_current_mask(int device, uint32_t * mask, uint32_t * readback) {
    pthread_mutex_lock(&g_mu);
    slot_t * s = (g_nslots > 0) ? &g_slots[0] : NULL;
    if (device >= 0) {
        s = NULL;
        for (int i = 0; i < g_nslots; ++i) if (g_slots[i].device == device) s = &g_slots[i];
    }
    if (!s) { pthread_mutex_unlock(&g_mu); return CUCTRL_E_NOT_FOUND; }
    if (mask) *mask = s->mask;
    if (readback) *readback = s->readback;
    pthread_mutex_unlock(&g_mu);
    return CUCTRL_OK;
}

/* ------------------------------------------------------------------ client */

const char * cuctrl_runtime_dir(char * buf, int cap) {
    const char * x = getenv("XDG_RUNTIME_DIR");
    if (x && *x) snprintf(buf, cap, "%s/cuctrl", x);
    else         snprintf(buf, cap, "/tmp/cuctrl-%d", (int) getuid());
    return buf;
}

int cuctrl_client_request(const char * socket_path, const char * request,
                          char * reply, int reply_cap, int timeout_ms) {
    if (!socket_path || !request || !reply || reply_cap <= 1) return CUCTRL_E_ARG;
    reply[0] = 0;
    struct stat st;
    if (stat(socket_path, &st) != 0) return CUCTRL_E_NOT_FOUND;
    if (!S_ISSOCK(st.st_mode) || (st.st_uid != getuid() && geteuid() != 0)) return CUCTRL_E_PERM;
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return CUCTRL_E_PERM;
    struct timeval tv = { timeout_ms / 1000, (timeout_ms % 1000) * 1000 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
    struct sockaddr_un a;
    memset(&a, 0, sizeof a);
    a.sun_family = AF_UNIX;
    strncpy(a.sun_path, socket_path, sizeof a.sun_path - 1);
    if (connect(fd, (struct sockaddr *) &a, sizeof a) != 0) { close(fd); return CUCTRL_E_NOT_FOUND; }
    char line[320];
    int n = snprintf(line, sizeof line, "%s\n", request);
    if (n < 0 || n >= (int) sizeof line) { close(fd); return CUCTRL_E_PROTOCOL; }
    if (send_all(fd, line, (size_t) n) != 0) { close(fd); return CUCTRL_E_PROTOCOL; }
    ssize_t got = recv(fd, reply, (size_t) reply_cap - 1, 0);
    int err = errno;
    close(fd);
    if (got <= 0) return (err == EAGAIN || err == EWOULDBLOCK) ? CUCTRL_E_TIMEOUT : CUCTRL_E_PROTOCOL;
    reply[got] = 0;
    for (ssize_t i = got - 1; i >= 0 && (reply[i] == '\n' || reply[i] == '\r'); --i) reply[i] = 0;
    if (!strncmp(reply, "OK", 2)) return CUCTRL_OK;
    if (!strncmp(reply, "ERR ", 4)) return atoi(reply + 4);
    return CUCTRL_E_PROTOCOL;
}
