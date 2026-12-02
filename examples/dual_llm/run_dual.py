#!/usr/bin/env python3
"""Dual llama.cpp (HIP backend, adapter-patched) integration test for ROCm-CUCtrl.

Two llama-server instances are started with CUCTRL_SHIM=<libcuctrl_shim.so> so that the
adapter attaches a CU-mask managed stream. Masks are then changed independently through
the CLI while requests are streaming; outputs must stay bit-identical to a no-switch
baseline, every switch must report a matching readback, and the token-timing stall is
measured around each switch.

    python3 examples/dual_llm/run_dual.py --server /path/llama-server --shim /path/libcuctrl_shim.so \
           --cuctrl /path/cuctrl --model /path/model.gguf [--trials 3] [--out results/dual_llm.json]

stdlib only. Exit status 0 = all checks passed.
"""
import argparse, http.client, json, math, os, re, statistics, subprocess, sys, threading, time

FULL, LOW, HIGH = 0x000fffff, 0x000003ff, 0x000ffc00
PROMPT = "The history of computing began in the 19th century when Charles Babbage designed"
CTX = 2048


def pct(v, p):
    if not v:
        return float("nan")
    v = sorted(v)
    k = (len(v) - 1) * p
    lo, hi = int(math.floor(k)), min(int(math.floor(k)) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def kv(reply, key):
    m = re.search(r"(?<![0-9a-z])%s=([^\s)]+)" % re.escape(key), reply)
    return m.group(1) if m else None


class Server:
    def __init__(self, server, model, port, tag, env_extra, logdir, mode="recreate", initial=FULL):
        self.port, self.tag, self.server, self.model = port, tag, server, model
        self.mode, self.initial = mode, initial
        self.env = dict(os.environ)
        self.env.update(env_extra)
        self.env["CUCTRL_INITIAL_MASK"] = "0x%08x" % initial
        self.env["CUCTRL_MODE"] = mode
        self.log = os.path.join(logdir, "%s.log" % tag)
        self.p = None

    def start(self, timeout=240):
        os.makedirs(os.path.dirname(self.log), exist_ok=True)
        cmd = [self.server, "-m", self.model, "-ngl", "99", "-c", str(CTX), "-np", "1", "--host", "127.0.0.1",
               "--port", str(self.port), "-s", "42"]
        self.f = open(self.log, "w")
        self.p = subprocess.Popen(cmd, stdout=self.f, stderr=subprocess.STDOUT, env=self.env, stdin=subprocess.DEVNULL)
        dl = time.time() + timeout
        while time.time() < dl:
            try:
                c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2)
                c.request("GET", "/health")
                r = c.getresponse()
                c.close()
                if r.status == 200:
                    return True
            except Exception:
                pass
            if self.p.poll() is not None:
                return False
            time.sleep(0.2)
        return False

    def log_text(self):
        try:
            return open(self.log, errors="replace").read()
        except OSError:
            return ""

    def stop(self):
        if self.p and self.p.poll() is None:
            self.p.terminate()
            try:
                self.p.wait(20)
            except subprocess.TimeoutExpired:
                self.p.kill()
        try:
            self.f.close()
        except Exception:
            pass


def cli(cuctrl, libdir, *args, timeout=30):
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = libdir + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    r = subprocess.run([cuctrl] + list(args), capture_output=True, text=True, timeout=timeout, env=env)
    return r.returncode, (r.stdout + r.stderr).strip()


def stream_request(port, n, cuctrl, libdir, pid, switches=None):
    """Stream one completion. switches: {token_index: (mask, label)} -> the CLI `set` is
    launched from a separate thread when that token arrives, so the reader is not blocked."""
    sw = dict(switches or {})
    results = []
    body = dict(prompt=PROMPT, n_predict=n, temperature=0.0, ignore_eos=True, stream=True, seed=42, cache_prompt=False)
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=900)
    c.request("POST", "/completion", body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    r = c.getresponse()
    status = r.status
    toks, fin, threads = [], None, []
    while True:
        ln = r.readline()
        if not ln:
            break
        ln = ln.decode("utf-8", "replace").strip()
        if not ln.startswith("data:"):
            continue
        pl = ln[5:].strip()
        if pl == "[DONE]":
            break
        try:
            o = json.loads(pl)
        except Exception:
            continue
        if o.get("stop"):
            fin = o
        ct = o.get("content", "")
        if ct:
            toks.append((len(toks), ct, time.time()))
            for k in [k for k in sw if len(toks) - 1 >= k]:
                mask, label = sw.pop(k)
                rec = dict(token=k, label=label, mask=mask, t_send=time.time())
                results.append(rec)
                th = threading.Thread(target=lambda rec=rec, mask=mask: rec.update(
                    t_done=time.time(), reply=cli(cuctrl, libdir, "set", "--pid", str(pid), "--mask", "0x%08x" % mask)), daemon=True)
                th.start()
                threads.append(th)
    c.close()
    for th in threads:
        th.join()
    gaps = [(toks[i][2] - toks[i - 1][2]) * 1e3 for i in range(1, len(toks))]
    for rec in results:
        rep = rec.get("reply", (1, ""))
        rec["rc"] = rep[0]
        rec["reply_head"] = rep[1].split("\n")[0][:160]
        rec["readback"] = kv(rep[1], "readback")
        rec["total_us"] = float(kv(rep[1], "total_us") or "nan")
        rec["cmd_to_effective_us"] = float(kv(rep[1], "cmd_to_effective_us") or "nan")
        k = rec["token"]
        window = gaps[max(0, k - 1):k + 6]                   # gaps right after the trigger token
        rec["max_gap_ms"] = max(window) if window else float("nan")
    return dict(status=status, text="".join(t[1] for t in toks), ntok=len(toks), gaps=gaps, switches=results,
                timings=(fin or {}).get("timings") or {}, t_req=time.time(), t_end=time.time())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True, help="adapter-patched llama-server (HIP build)")
    ap.add_argument("--shim", required=True, help="libcuctrl_shim.so")
    ap.add_argument("--cuctrl", required=True, help="cuctrl CLI binary")
    ap.add_argument("--model", required=True, help="GGUF model path (never hard-coded)")
    ap.add_argument("--port-a", type=int, default=8081)
    ap.add_argument("--port-b", type=int, default=8082)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--switch-at", default="32,64", help="token indices: first -> exclusive halves, second -> full")
    ap.add_argument("--mode-a", default="recreate")
    ap.add_argument("--mode-b", default="recreate")
    ap.add_argument("--out", default=None)
    ap.add_argument("--logdir", default=None)
    a = ap.parse_args()
    sw_at = [int(x) for x in a.switch_at.split(",")]
    libdir = os.path.dirname(os.path.abspath(a.shim))
    logdir = a.logdir or os.path.join(os.path.dirname(os.path.abspath(a.out or "dual_llm.json")), "logs")
    results = []

    def check(cond, name, detail=""):
        results.append(dict(check=name, ok=bool(cond), detail=str(detail)))
        print(("PASS " if cond else "FAIL ") + name + (("  [" + str(detail) + "]") if detail else ""))
        return cond

    env_extra = dict(CUCTRL_SHIM=os.path.abspath(a.shim), CUCTRL_LOG="1")
    env_extra["LD_LIBRARY_PATH"] = libdir + (":" + os.environ["LD_LIBRARY_PATH"] if os.environ.get("LD_LIBRARY_PATH") else "")
    sa = Server(a.server, a.model, a.port_a, "A", env_extra, logdir, a.mode_a, FULL)
    sb = Server(a.server, a.model, a.port_b, "B", env_extra, logdir, a.mode_b, FULL)
    all_sw, med_gap, base = [], {}, {}
    try:
        ok_a, ok_b = sa.start(), sb.start()
        check(ok_a and ok_b, "both llama-server instances healthy", "A=%s B=%s" % (ok_a, ok_b))
        if not (ok_a and ok_b):
            print(sa.log_text()[-2000:], sb.log_text()[-2000:])
            return 1
        check("[cuctrl pid=%d] attach dev=0" % sa.p.pid in sa.log_text(), "adapter attached in A (shim log: attach dev=0)")
        check("[cuctrl pid=%d] attach dev=0" % sb.p.pid in sb.log_text(), "adapter attached in B")
        rc, out = cli(a.cuctrl, libdir, "list")
        check(rc == 0 and str(sa.p.pid) in out and str(sb.p.pid) in out, "cuctrl list shows both servers", out.replace("\n", " | ")[:160])
        rc, out = cli(a.cuctrl, libdir, "status", "--pid", str(sa.p.pid))
        check(kv(out, "mask0") == "0x%08x" % FULL and kv(out, "readback0") == "0x%08x" % FULL, "A starts at the full mask")

        # ---- baseline (no switches): determinism floor and cross-instance identity ----
        for tag, srv in (("A", sa), ("B", sb)):
            r1 = stream_request(srv.port, a.n, a.cuctrl, libdir, srv.p.pid)
            r2 = stream_request(srv.port, a.n, a.cuctrl, libdir, srv.p.pid)
            base[tag] = r1
            check(r1["status"] == 200 and r1["ntok"] == a.n and r1["text"] == r2["text"], "%s baseline: %d tokens, deterministic" % (tag, a.n))
        check(base["A"]["text"] == base["B"]["text"], "A and B produce identical text for the same prompt")
        med_gap = {tag: statistics.median(base[tag]["gaps"]) for tag in base}

        # ---- trials: concurrent requests with independent mid-stream switches ----
        for t in range(a.trials):
            box = {}
            def run(tag, srv, plan):
                box[tag] = stream_request(srv.port, a.n, a.cuctrl, libdir, srv.p.pid, plan)
            ta = threading.Thread(target=run, args=("A", sa, {sw_at[0]: (LOW, "to-low-half"), sw_at[1]: (FULL, "back-to-full")}))
            tb = threading.Thread(target=run, args=("B", sb, {sw_at[0]: (HIGH, "to-high-half"), sw_at[1]: (FULL, "back-to-full")}))
            ta.start(); tb.start(); ta.join(); tb.join()
            for tag in ("A", "B"):
                r = box[tag]
                check(r["status"] == 200 and r["ntok"] == a.n, "trial %d %s: request completed (%d tokens)" % (t, tag, r["ntok"]))
                check(r["text"] == base[tag]["text"], "trial %d %s: output bit-identical to the no-switch baseline" % (t, tag))
                for s in r["switches"]:
                    s["trial"], s["inst"] = t, tag
                    s["stall_ms"] = s["max_gap_ms"] - med_gap[tag]
                    all_sw.append(s)
                    check(s["rc"] == 0 and s["readback"] == "0x%08x" % s["mask"],
                          "trial %d %s: switch@%d %s -> readback %s" % (t, tag, s["token"], s["label"], s["readback"]), s.get("reply_head", "")[:120])
        rc, out = cli(a.cuctrl, libdir, "status", "--pid", str(sa.p.pid))
        check(kv(out, "fails0") == "0" and int(kv(out, "switches0") or 0) == 2 * a.trials, "A: %d switches, 0 failures" % (2 * a.trials), out.replace("\n", " ")[:120])
        rc, out = cli(a.cuctrl, libdir, "status", "--pid", str(sb.p.pid))
        check(kv(out, "fails0") == "0" and int(kv(out, "switches0") or 0) == 2 * a.trials, "B: %d switches, 0 failures" % (2 * a.trials), out.replace("\n", " ")[:120])
        if all_sw:
            tot = [s["total_us"] for s in all_sw]
            cmd = [s["cmd_to_effective_us"] for s in all_sw]
            stall = [s["stall_ms"] for s in all_sw]
            print("switch total_us     p50=%.0f p95=%.0f p99=%.0f" % (pct(tot, .5), pct(tot, .95), pct(tot, .99)))
            print("cmd->effective_us   p50=%.0f p95=%.0f p99=%.0f" % (pct(cmd, .5), pct(cmd, .95), pct(cmd, .99)))
            print("token-timing stall  p50=%.1f p95=%.1f p99=%.1f ms (baseline median ITL A %.1f / B %.1f ms)" % (
                pct(stall, .5), pct(stall, .95), pct(stall, .99), med_gap["A"], med_gap["B"]))

        # ---- idle semantics, independence, illegal masks over the channel ----
        t0 = time.time()
        rc, out = cli(a.cuctrl, libdir, "set", "--pid", str(sa.p.pid), "--mask", "0x3ff", timeout=30)
        check(rc != 0 and "ERR -41" in out, "idle server: no GPU submission -> no safe point -> honest timeout (ERR -41)",
              "%.1f s" % (time.time() - t0))
        rc, out = cli(a.cuctrl, libdir, "status", "--pid", str(sa.p.pid))
        check(kv(out, "mask0") == "0x%08x" % FULL, "A unchanged after the timed-out request")
        rc, out = cli(a.cuctrl, libdir, "status", "--pid", str(sb.p.pid))
        check(kv(out, "mask0") == "0x%08x" % FULL, "B unaffected by A (independent processes)")
        for bad, code in (("0x0", -10), ("0xffffffff", -11)):
            t0 = time.time()
            rc, out = cli(a.cuctrl, libdir, "set", "--pid", str(sa.p.pid), "--mask", bad, timeout=30)
            check(rc != 0 and ("ERR %d" % code) in out and time.time() - t0 < 1.0, "illegal mask %s refused immediately" % bad, out.split("\n")[0][:100])
        rc, out = cli(a.cuctrl, libdir, "status", "--pid", str(sa.p.pid))
        check(kv(out, "mask0") == "0x%08x" % FULL and kv(out, "fails0") == "0", "A unchanged after refusals, fails=0")

        # a switch on an *active* server while the request runs in another thread
        box = {}
        th = threading.Thread(target=lambda: box.update(r=stream_request(sa.port, a.n, a.cuctrl, libdir, sa.p.pid)))
        th.start()
        time.sleep(0.4)
        rc, out = cli(a.cuctrl, libdir, "set", "--pid", str(sa.p.pid), "--mask", "0x3ff")
        check(rc == 0 and kv(out, "readback") == "0x000003ff", "set A -> 0x3ff while a request is running", out.split("\n")[0][:120])
        time.sleep(0.3)
        rc, out = cli(a.cuctrl, libdir, "reset", "--pid", str(sa.p.pid))
        check(rc == 0 and kv(out, "readback") == "0x%08x" % FULL, "reset A -> full while the request is running", out.split("\n")[0][:120])
        th.join()
        check(box["r"]["text"] == base["A"]["text"], "A output bit-identical across set+reset during the request")
        r = stream_request(sa.port, a.n, a.cuctrl, libdir, sa.p.pid)
        check(r["text"] == base["A"]["text"], "A still bit-identical after all switches")
    finally:
        sa.stop()
        sb.stop()
    n_ok = sum(1 for r in results if r["ok"])
    print("DUAL LLM TESTS %s: %d/%d checks passed" % ("PASSED" if n_ok == len(results) else "FAILED", n_ok, len(results)))
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(dict(timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), checks=results, switches=all_sw,
                       baseline_median_itl_ms=med_gap, server=os.path.basename(a.server), trials=a.trials, n_tokens=a.n),
                  open(a.out, "w"), indent=1)
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
