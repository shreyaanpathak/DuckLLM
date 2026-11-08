#!/usr/bin/env python3
"""Raw Qwen3 chat prompts shaped like DuckyCode's (system prompt, open file, cursor, request, assistant prefill)."""
import os
SYS = open("/scratch/pathak.shr/prompts_candidate.txt").read().strip()
LRU_PY = '''import time


def slow_lookup(key):
    """Pretend this hits a database."""
    time.sleep(0.5)
    return key.upper()
'''
TASKS = {
 "py_lru": ("python", LRU_PY, "line 8, at the end of the file",
            "Add an LRU cache with a time-to-live in front of slow_lookup, with a max size, and a small demo in main."),
 "rs_dedup": ("rust", "use std::path::Path;\n\nfn main() {\n}\n", "line 4, inside main",
              "Write a tool that walks a directory, hashes every file with SHA-256 and prints groups of duplicate files. Use only the standard library plus the sha2 crate."),
 "ts_debounce": ("typescript", "export interface SearchProps {\n  onSearch: (q: string) => void;\n}\n", "line 4, at the end of the file",
                 "Write a React search box component with a debounced input, a clear button, and keyboard support for Escape."),
 "py_explain": ("python", LRU_PY + '''

class TTLCache:
    def __init__(self, max_size=128, ttl=60.0):
        self.max_size = max_size
        self.ttl = ttl
        self.data = {}
        self.order = []

    def get(self, key):
        item = self.data.get(key)
        if item is None:
            return None
        value, stamp = item
        if time.time() - stamp > self.ttl:
            del self.data[key]
            self.order.remove(key)
            return None
        self.order.remove(key)
        self.order.append(key)
        return value

    def put(self, key, value):
        if key in self.data:
            self.order.remove(key)
        elif len(self.data) >= self.max_size:
            oldest = self.order.pop(0)
            del self.data[oldest]
        self.data[key] = (value, time.time())
        self.order.append(key)
''', "line 1", "Explain how this cache works and point out what is slow about it."),
}
FENCE = {"python": "python", "rust": "rust", "typescript": "typescript"}
for name, (lang, ctx, cursor, req) in TASKS.items():
    label = "Request (explain mode)" if "explain" in name else "Request"
    user = f"File:\n```{FENCE[lang]}\n{ctx}\n```\n\nCursor: {cursor}\n\n{label}: {req}"
    p = (f"<|im_start|>system\n{SYS}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
         f"<|im_start|>assistant\n```{FENCE[lang]}\n")
    open(os.path.join("prompts", name + ".txt"), "w").write(p)
    print(name, len(p))
