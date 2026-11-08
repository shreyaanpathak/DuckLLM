#!/usr/bin/env python3
"""Send DuckyCode-style raw prompts to a llama-server /completion endpoint, print decode tok/s per request.
usage: client.py PORT N_PREDICT prompt1.txt [prompt2.txt ...] [--warm-between MODE] [--gap S]"""
import argparse, json, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("port", type=int)
ap.add_argument("n", type=int)
ap.add_argument("prompts", nargs="+")
ap.add_argument("--gap", type=float, default=0.0, help="idle seconds between requests (TTS speaking)")
ap.add_argument("--warm", default=None, help="POST /moe-cache/warm with this JSON body during each gap")
ap.add_argument("--repeat", type=int, default=1)
a = ap.parse_args()
base = f"http://127.0.0.1:{a.port}"


def post(path, body):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.loads(r.read())


tot_n = tot_t = 0
for rep in range(a.repeat):
    for p in a.prompts:
        if a.gap > 0 or a.warm:
            t0 = time.time()
            if a.warm:
                w = post("/moe-cache/warm", json.loads(a.warm))
                print("  warm:", json.dumps(w))
            time.sleep(max(0.0, a.gap - (time.time() - t0)))
        r = post("/completion", {"prompt": open(p).read(), "n_predict": a.n, "temperature": 0.3, "top_p": 0.9, "seed": 1,
                                 "cache_prompt": False, "ignore_eos": True})
        tm = r["timings"]
        tot_n += tm["predicted_n"]; tot_t += tm["predicted_ms"]
        print(f"{p.split('/')[-1]}: prompt {tm['prompt_n']} tok {tm['prompt_per_second']:.1f} t/s, decode {tm['predicted_n']} tok "
              f"{tm['predicted_per_second']:.2f} t/s", flush=True)
print(f"TOTAL decode {tot_n} tok {1000*tot_n/tot_t:.2f} t/s")
