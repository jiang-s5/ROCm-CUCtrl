#!/usr/bin/env python3
"""Dual-instance control test for ROCm-CUCtrl (real GPU): two managed processes, the
CLI as the controller. Checks independent switching, exclusive masks, illegal-mask
rejection, concurrent commands, a killed client, reset, sham, stale socket pruning.

    python3 tests/hardware/test_dual.py --build build [--out results/test_dual.json]

Exit status 0 = all checks passed.
"""
import argparse, json, os, re, signal, subprocess, sys, threading, time

FULL, LOW, HIGH = 0x000fffff, 0x000003ff, 0x000ffc00
STEP_RE = re.compile(r"step=(\d+) mask=0x([0-9a-f]+) readback=0x([0-9a-f]+) step_ms=([0-9.]+) gap_ms=([0-9.]+) "
                     r"safe_point_us=([0-9.]+) safe_status=(-?\d+) checksum=([0-9.a-z]+)")
READY_RE = re.compile(r"READY pid=(\d+) dev=(\d+) socket=(\S+) mode=(\w+) mask=0x([0-9a-f]+)")


class Worker:
    """Runs cuctrl_worker and collects its step lines in a reader thread."""
    def __init__(self, exe, env, args, tag):
        self.tag, self.lines, self.steps, self.ready = tag, [], [], None
        self.p = subprocess.Popen([exe, "--step-ms", "4", "--steps", "100000"] + args,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True, bufsize=1)
        threading.Thread(target=self._reader, daemon=True).start()
        dl = time.time() + 60
        while time.time() < dl and self.ready is None:
            time.sleep(0.05)
        if self.ready is None:
            raise RuntimeError("worker %s did not become ready" % tag)

    def _reader(self):
        for ln in self.p.stdout:
            self.lines.append(ln.rstrip("\n"))
            m = READY_RE.search(ln)
            if m:
                self.ready = m
                continue
            m = STEP_RE.search(ln)
            if m:
                self.steps.append(dict(i=int(m.group(1)), mask=int(m.group(2), 16), readback=int(m.group(3), 16),
                                       step_ms=float(m.group(4)), gap_ms=float(m.group(5)), sp_us=float(m.group(6)),
                                       sp_status=int(m.group(7)), checksum=m.group(8)))

    def steps_after(self, idx):
        return [s for s in self.steps if s["i"] >= idx]

    def stop(self, sig=signal.SIGTERM):
        if self.p.poll() is None:
            self.p.send_signal(sig)
            try:
                self.p.wait(15)
            except subprocess.TimeoutExpired:
                self.p.kill()


def cli(build, *args, timeout=20):
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = build + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    r = subprocess.run([os.path.join(build, "cuctrl")] + list(args), capture_output=True, text=True, timeout=timeout, env=env)
    return r.returncode, (r.stdout + r.stderr).strip()


def kv(reply, key):
    m = re.search(r"(?<![0-9a-z])%s=(\S+)" % re.escape(key), reply)
    return m.group(1) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", default="build")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    build = os.path.abspath(a.build)
    exe = os.path.join(build, "cuctrl_worker")
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = build + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    env["CUCTRL_LOG"] = "0"
    results = []

    def check(cond, name, detail=""):
        results.append(dict(check=name, ok=bool(cond), detail=str(detail)))
        print(("PASS " if cond else "FAIL ") + name + (("  [" + str(detail) + "]") if detail else ""))
        return cond

    wa = Worker(exe, env, ["--mode", "recreate", "--initial", hex(FULL), "--idle-ms", "150", "--pause-ms", "3000"], "A")
    wb = Worker(exe, env, ["--mode", "pool", "--initial", hex(FULL), "--pool", "%s,%s,%s" % (hex(FULL), hex(LOW), hex(HIGH)),
                           "--idle-ms", "150"], "B")
    pa, pb = int(wa.ready.group(1)), int(wb.ready.group(1))
    sock_a = wa.ready.group(3)
    t_full_a = t_low_a = t_full_b = t_high_b = 0.0
    try:
        time.sleep(1.0)
        rc, out = cli(build, "list")
        check(rc == 0 and str(pa) in out and str(pb) in out, "list shows both managed processes", out.replace("\n", " | ")[:160])
        rc, out = cli(build, "status", "--pid", str(pa))
        check(rc == 0 and kv(out, "mask0") == "0x%08x" % FULL, "A status: full mask", kv(out, "mask0"))
        rc, out = cli(build, "status", "--pid", str(pb))
        check(rc == 0 and kv(out, "mode0") == "pool" and kv(out, "mask0") == "0x%08x" % FULL, "B status: pool mode, full mask",
              out.replace("\n", " ")[:120])
        base_a, base_b = wa.steps[-5:], wb.steps[-5:]
        ref_a, ref_b = base_a[0]["checksum"], base_b[0]["checksum"]
        t_full_a = sum(s["step_ms"] for s in base_a) / len(base_a)
        t_full_b = sum(s["step_ms"] for s in base_b) / len(base_b)

        # --- exclusive masks, switched independently ---
        ia, ib = len(wa.steps), len(wb.steps)
        rc, out = cli(build, "set", "--pid", str(pa), "--mask", hex(LOW))
        check(rc == 0 and kv(out, "readback") == "0x%08x" % LOW, "set A -> 0x3ff (low half)", out.split("\n")[0][:140])
        rc, out = cli(build, "set", "--pid", str(pb), "--mask", hex(HIGH))
        check(rc == 0 and kv(out, "readback") == "0x%08x" % HIGH, "set B -> 0xffc00 (high half)", out.split("\n")[0][:140])
        time.sleep(1.5)
        rc, out = cli(build, "status", "--pid", str(pa))
        check(kv(out, "mask0") == "0x%08x" % LOW and kv(out, "readback0") == "0x%08x" % LOW, "A readback == 0x3ff", kv(out, "readback0"))
        rc, out = cli(build, "status", "--pid", str(pb))
        check(kv(out, "mask0") == "0x%08x" % HIGH and kv(out, "readback0") == "0x%08x" % HIGH, "B readback == 0xffc00", kv(out, "readback0"))
        sa = [s for s in wa.steps_after(ia) if s["mask"] == LOW][-5:]
        sb = [s for s in wb.steps_after(ib) if s["mask"] == HIGH][-5:]
        check(len(sa) > 0 and len(sb) > 0, "both workers observed their new masks in-process", "A=%d B=%d steps" % (len(sa), len(sb)))
        t_low_a = sum(s["step_ms"] for s in sa) / max(1, len(sa))
        t_high_b = sum(s["step_ms"] for s in sb) / max(1, len(sb))
        # Directional check only: with two processes and a low duty cycle the GPU clocks
        # and co-scheduling vary between steps; the exact ~2x ratio is measured by
        # cuctrl_bench / cuctrl doctor --probe under continuous single-process load.
        print("     A compute step on the half mask: x%.2f of full (informational; clocks/co-scheduling vary)" % (t_low_a / t_full_a))
        print("     B compute step on the half mask: x%.2f of full (informational)" % (t_high_b / t_full_b))
        check(t_low_a > t_full_a and t_high_b > t_full_b, "both workers' compute steps are slower on the half mask (direction)")
        check(all(s["checksum"] == ref_a for s in wa.steps_after(ia)), "A results bit-identical across the switch")
        check(all(s["checksum"] == ref_b for s in wb.steps_after(ib)), "B results bit-identical across the switch")

        # --- illegal masks are refused and change nothing ---
        for bad, code in (("0x0", -10), ("0xffffffff", -11), ("0x100000", -11)):
            rc, out = cli(build, "set", "--pid", str(pa), "--mask", bad)
            check(rc != 0 and ("ERR %d" % code) in out, "illegal mask %s refused (ERR %d)" % (bad, code), out.split("\n")[0][:120])
        rc, out = cli(build, "status", "--pid", str(pa))
        check(kv(out, "mask0") == "0x%08x" % LOW and kv(out, "fails0") == "0", "A unchanged after refusals, fails=0",
              "mask=%s fails=%s" % (kv(out, "mask0"), kv(out, "fails0")))
        rc, out = cli(build, "set", "--pid", str(pb), "--mask", "0x1")
        check(rc != 0 and "ERR -40" in out, "pool: mask outside the pool refused (ERR -40)", out.split("\n")[0][:120])
        rc, out = cli(build, "set", "--pid", "999999", "--mask", "0x3ff")
        check(rc != 0, "unknown pid -> error", out.split("\n")[0][:120])

        # --- concurrent control commands ---
        outs = {}
        def run(k, pid, m):
            outs[k] = cli(build, "set", "--pid", str(pid), "--mask", m)
        ts = [threading.Thread(target=run, args=("a", pa, hex(FULL))), threading.Thread(target=run, args=("b", pb, hex(FULL)))]
        for t in ts: t.start()
        for t in ts: t.join()
        check(all(outs[k][0] == 0 for k in outs), "concurrent set on A and B both succeed", str({k: v[0] for k, v in outs.items()}))

        # --- a request for an unattached device is refused immediately (no 5 s wait) ---
        t0 = time.time()
        rc, out = cli(build, "set", "--pid", str(pa), "--mask", "0x3ff", "--dev", "7", timeout=30)
        check(rc != 0 and "ERR -40" in out and time.time() - t0 < 1.0, "unattached device refused immediately (ERR -40)",
              "%.2f s %s" % (time.time() - t0, out.split("\n")[0][:100]))

        # --- a client killed while its request waits for a safe point ---
        n_pause = len(wa.lines)
        os.kill(pa, signal.SIGUSR1)                 # A stops submitting work for 3 s (no safe points)
        dl = time.time() + 3
        while time.time() < dl and not any(l.startswith("PAUSE") for l in wa.lines[n_pause:]):
            time.sleep(0.02)
        check(any(l.startswith("PAUSE") for l in wa.lines[n_pause:]), "worker A paused (no safe points)")
        p = subprocess.Popen([os.path.join(build, "cuctrl"), "set", "--pid", str(pa), "--mask", "0x3ff"],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        time.sleep(1.0)
        p.kill()
        p.wait()
        t0 = time.time()
        rc, out = cli(build, "set", "--pid", str(pa), "--mask", hex(FULL), timeout=30)   # queues behind the pending one
        check(rc == 0, "server survives a client killed mid-wait; next set succeeds", "%.1f s" % (time.time() - t0))
        rc, out = cli(build, "status", "--pid", str(pa))
        check(kv(out, "mask0") == "0x%08x" % FULL and kv(out, "fails0") == "0", "A ends at full with fails=0 after the episode",
              "mask=%s fails=%s" % (kv(out, "mask0"), kv(out, "fails0")))

        # --- reset / sham ---
        rc, out = cli(build, "reset", "--pid", str(pa))
        check(rc == 0 and kv(out, "readback") == "0x%08x" % FULL, "reset A -> full", out.split("\n")[0][:120])
        rc, out = cli(build, "sham", "--pid", str(pb))
        check(rc == 0 and kv(out, "sham") == "1", "sham B (pool: same mask -> NOOP)", out.split("\n")[0][:140])
        rc, out = cli(build, "sham", "--pid", str(pa))
        check(rc == 0 and kv(out, "sham") == "1" and "total_us=" in out, "sham A (real rebuild, same mask)", out.split("\n")[0][:160])

        # --- stale socket handling ---
        check(os.path.exists(sock_a), "A's socket exists while A runs", sock_a)
        wb.stop(signal.SIGKILL)
        time.sleep(0.3)
        rc, out = cli(build, "list")
        check("stale" in out, "SIGKILLed worker leaves a stale socket that list flags", out.replace("\n", " | ")[:160])
        rc, out = cli(build, "list", "--prune")
        check("pruned" in out, "list --prune removes the stale socket", out.replace("\n", " | ")[:160])
        rc, out = cli(build, "set", "--pid", str(pb), "--mask", "0x3ff")
        check(rc != 0, "control of a dead pid fails cleanly", out.split("\n")[0][:120])
    finally:
        wa.stop(signal.SIGTERM)
        wb.stop(signal.SIGKILL)
    time.sleep(0.5)
    check(not os.path.exists(sock_a), "graceful (SIGTERM) exit removes A's socket", sock_a)
    check(any("DONE pid=%d" % pa in l for l in wa.lines), "A finished its loop cleanly after SIGTERM")

    n_ok = sum(1 for r in results if r["ok"])
    print("DUAL TESTS %s: %d/%d checks passed" % ("PASSED" if n_ok == len(results) else "FAILED", n_ok, len(results)))
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(dict(timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), checks=results,
                       step_ms=dict(a_full=t_full_a, a_low=t_low_a, b_full=t_full_b, b_high=t_high_b)), open(a.out, "w"), indent=1)
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
