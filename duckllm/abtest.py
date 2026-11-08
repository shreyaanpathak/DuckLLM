#!/usr/bin/env python3
"""DuckLLM A/B tests against a running llama-server (build-dev) started with LLAMA_MOE_PREFETCH=K and --moe-cache-mib.

  correctness: greedy outputs with prefetch off/on must be identical
  speed:       decode tok/s and cache stats per prompt with prefetch off / on (alternating, same server)
  warm:        step 2, cold cache vs idle-time warm (needs the "clear" control action)
usage: abtest.py PORT {correct,speed,warm} [--n N] [--ks 0,8] [--prompts ...] [--hot hot.json]
"""
import argparse
import json
import time
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("port", type=int)
ap.add_argument("mode")
ap.add_argument("--n", type=int, default=128)
ap.add_argument("--ks", default="0,8")
ap.add_argument("--reps", type=int, default=1)
ap.add_argument("--prompts", nargs="+", default=["duckllm/prompts/py_lru.txt", "duckllm/prompts/rs_dedup.txt",
                                                  "duckllm/prompts/ts_debounce.txt", "duckllm/prompts/py_explain.txt"])
ap.add_argument("--hot", default=None, help="JSON list of [layer, expert] pairs, best first, for the warm test")
a = ap.parse_args()
base = f"http://127.0.0.1:{a.port}"


def post(path, body):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.loads(r.read())


def control(**kw):
    return post("/moe-cache/control", {"action": "control", **kw})


def complete(p, n, greedy):
    body = {"prompt": open(p).read(), "n_predict": n, "cache_prompt": False, "ignore_eos": True, "seed": 1}
    body.update({"temperature": 0.0} if greedy else {"temperature": 0.3, "top_p": 0.9})
    return post("/completion", body)


def run(p, n, k, greedy=False):
    control(prefetch_k=k, reset=True)
    r = complete(p, n, greedy)
    st = control(reset=True)
    tm = r["timings"]
    return r["content"], tm["predicted_per_second"], st


if a.mode == "correct":
    ks = [int(x) for x in a.ks.split(",")]
    for p in a.prompts:
        outs = {}
        for k in ks + ks[:1]:  # first config again at the end: the baseline must also be deterministic
            text, tps, st = run(p, a.n, k, greedy=True)
            outs.setdefault(k, []).append(text)
            print(f"{p.split('/')[-1]} k={k}: {tps:.2f} t/s, hit {100*st['hit_rate']:.1f}%, prefetched {st['prefetched']} used {st['prefetch_used']}", flush=True)
        texts = [t for v in outs.values() for t in v]
        same = all(t == texts[0] for t in texts)
        print(f"  IDENTICAL: {same}" + ("" if same else "  " + json.dumps({k: [t[:80] for t in v] for k, v in outs.items()})), flush=True)
elif a.mode == "speed":
    ks = [int(x) for x in a.ks.split(",")]
    agg = {k: [0, 0.0, 0, 0, 0, 0] for k in ks}
    for rep in range(a.reps):
        for p in a.prompts:
            for k in ks:
                _, tps, st = run(p, a.n, k)
                g = agg[k]
                g[0] += a.n; g[1] += a.n / tps; g[2] += st["hits"]; g[3] += st["misses"]; g[4] += st["prefetched"]; g[5] += st["prefetch_used"]
                print(f"{p.split('/')[-1]} k={k}: {tps:.2f} t/s, hit {100*st['hit_rate']:.1f}%, uploaded {st['uploaded_mib']:.0f} MiB, "
                      f"prefetched {st['prefetched']} ({st['prefetched_mib']:.0f} MiB) used {st['prefetch_used']}", flush=True)
    for k, g in agg.items():
        print(f"SUMMARY k={k}: {g[0]/g[1]:.2f} t/s, demand hit {100*g[2]/max(g[2]+g[3],1):.1f}%, prefetched {g[4]}, used {g[5]} "
              f"({100*g[5]/max(g[4],1):.1f}%)", flush=True)
elif a.mode == "warm":
    # first n tokens of a request right after the cache is cleared (server start), with and without an idle-time warm
    hot = json.load(open(a.hot)) if a.hot else None
    for p in a.prompts:
        for label, warm in (("cold", None), ("warm-list", {"source": "list", "experts": hot, "max_mib": 1e6, "max_frac": 1.0}),
                            ("cold", None)):
            if warm is not None and hot is None:
                continue
            control(clear=True, prefetch_k=0, reset=True)
            info = ""
            if warm:
                t0 = time.time()
                w = post("/moe-cache/warm", warm)
                info = f" (warm {w.get('uploaded')} experts in {w.get('ms', 0):.0f} ms)"
                control(reset=True)
            _, tps, st = run(p, a.n, 0)
            print(f"{p.split('/')[-1]} {label}{info}: first {a.n} tokens {tps:.2f} t/s, hit {100*st['hit_rate']:.1f}%, "
                  f"uploaded {st['uploaded_mib']:.0f} MiB", flush=True)
