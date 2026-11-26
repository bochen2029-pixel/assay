"""Throwaway oracle: whole real tensors, assay's values against the reference decoders, bit for bit.

For each (file, tensor) it computes the SHA-256 of the tensor's values as float32
  - with gguf-py's quants.dequantize (numpy), and
  - with the compiled C reference (llama.cpp b9627 ggml-base.dll, dequantize_row_*) where it applies,
and compares both with `assay info FILE --tensor NAME --json` (values.f32_sha256).  Not part of assay.

Run:  python -B tests/oracle/real_tensors.py      (paths: tests/paths.local.env)
"""
import ctypes
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _paths import ASSAY, path as cfg  # noqa: E402

sys.path.insert(0, cfg("GGUF_PY"))
import gguf  # noqa: E402
from gguf import quants  # noqa: E402

SHIPPED = cfg("SHIPPED")
STOCK = cfg("STOCK")
COMPLETE = cfg("SWEEP") + "/merged/Qwen3.5-9B-emit-v11-complete128-Q5_K_M.gguf"
MODELS = cfg("MODELS_DIR")
C_NAME = {"Q4_0": "q4_0", "Q4_1": "q4_1", "Q5_0": "q5_0", "Q5_1": "q5_1", "Q8_0": "q8_0", "Q2_K": "q2_K", "Q3_K": "q3_K", "Q4_K": "q4_K", "Q5_K": "q5_K", "Q6_K": "q6_K"}
dll = ctypes.CDLL(cfg("GGML_BASE_DLL"))

# (file, how many tensors of each storage type to check, largest tensor to take in values)
PLAN = [
    (SHIPPED, 3, 60_000_000),
    (COMPLETE, 2, 60_000_000),
    (STOCK, 3, 60_000_000),
    (MODELS + "/Qwen3-1.7B-STOCK-Q4_K_M.gguf", 2, 60_000_000),
    (MODELS + "/qwen3-embedding-0.6b-q8_0.gguf", 2, 60_000_000),
    (MODELS + "/all-MiniLM-L6-v2-ggml-model-f16.gguf", 2, 60_000_000),
    (MODELS + "/mmproj-Qwen3.5-9B-BF16.gguf", 2, 60_000_000),
]


def assay_sha(path, name):
    p = subprocess.run([ASSAY, "info", path, "--tensor", name, "--json"], capture_output=True, text=True)
    if p.returncode != 0:
        return None, p.stdout[:300] + p.stderr[:300]
    t = json.loads(p.stdout)["result"]["tensors"][0]
    return (t["values"] or {}).get("f32_sha256"), t["type"]


total = bad = 0
for path, per_type, limit in PLAN:
    try:
        rd = gguf.GGUFReader(path)
    except Exception as e:  # noqa: BLE001
        print("%s: cannot read (%r)" % (path, e))
        continue
    seen = {}
    picks = []
    # spread the picks through the file: every tensor of a type is a candidate, take them evenly
    by_type = {}
    for t in rd.tensors:
        if t.n_elements <= limit:
            by_type.setdefault(t.tensor_type.name, []).append(t)
    for tname, ts in sorted(by_type.items()):
        step = max(1, len(ts) // per_type)
        picks += ts[::step][:per_type]
    print("%s: %d tensors; checking %d" % (path.split("/")[-1], len(rd.tensors), len(picks)))
    for t in picks:
        t0 = time.time()
        tn = t.tensor_type.name
        try:
            ref = quants.dequantize(np.asarray(t.data), t.tensor_type).astype("<f4").reshape(-1)
        except NotImplementedError:
            print("   %-44s %-6s no reference decoder in gguf-py; skipped" % (t.name, tn))
            continue
        ref_sha = hashlib.sha256(ref.tobytes()).hexdigest()
        c_note = ""
        if tn in C_NAME:
            fn = getattr(dll, "dequantize_row_" + C_NAME[tn])
            fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
            fn.restype = None
            src = np.ascontiguousarray(np.asarray(t.data).reshape(-1))
            out = np.zeros(t.n_elements, dtype="<f4")
            fn(src.ctypes.data, out.ctypes.data, t.n_elements)
            c_same = hashlib.sha256(out.tobytes()).hexdigest() == ref_sha
            c_note = "C reference %s" % ("same" if c_same else "DIFFERS")
            if not c_same:
                bad += 1
        mine, mtype = assay_sha(path, t.name)
        ok = mine == ref_sha
        total += 1
        bad += 0 if ok else 1
        print("   %-44s %-6s %11d values  assay %s gguf-py  %s  (%.1f s)" % (t.name, tn, t.n_elements, "==" if ok else "!=", c_note, time.time() - t0))
        del ref
print("%d tensors checked, %d mismatches" % (total, bad))
sys.exit(1 if bad else 0)
