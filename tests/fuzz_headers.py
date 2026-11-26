"""Throwaway robustness check: damaged model files must end in an answer or a clean error, never a crash.

Takes the small valid files the selftest writes, damages them (truncation, flipped header bytes, huge
length fields) and runs assay on each. Every run must exit 0, 1 or 2; anything else (an access violation
shows up as exit 3221225477) is a bug. Not part of assay.

Run:  python -B tests/fuzz_headers.py [iterations]
"""
import glob
import json
import os
import random
import struct
import subprocess
import sys

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace("\\", "/")
ASSAY = os.environ.get("ASSAY_EXE", _REPO + "/assay.exe")
ROOT = _REPO + "/tmp/fuzz"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 600

os.makedirs(ROOT, exist_ok=True)
subprocess.run([ASSAY, "--selftest", "--keep", "--tmp", ROOT], capture_output=True, check=True)
src_dir = sorted(glob.glob(ROOT + "/selftest-*"))[-1]
seeds = [src_dir + "/plain.gguf", src_dir + "/plain.safetensors", src_dir + "/merged_q.gguf", src_dir + "/adapter.gguf",
         src_dir + "/adapter/adapter_model.safetensors", src_dir + "/base/model-00001-of-00002.safetensors"]
rng = random.Random(20261126)
bad = []
counts = {}


def run(args):
    try:
        p = subprocess.run([ASSAY] + args, capture_output=True, timeout=60)
    except subprocess.TimeoutExpired:
        return "timeout", b""
    return p.returncode, p.stdout


for it in range(N):
    seed = rng.choice(seeds)
    data = bytearray(open(seed, "rb").read())
    head = min(len(data), 4096 if seed.endswith(".gguf") else 8 + struct.unpack("<Q", data[:8])[0])
    kind = rng.choice(["truncate", "flip", "flip_many", "huge", "zero_run"])
    if kind == "truncate":
        data = data[:rng.randrange(0, len(data))]
    elif kind == "flip":
        i = rng.randrange(0, head)
        data[i] ^= 1 << rng.randrange(8)
    elif kind == "flip_many":
        for _ in range(rng.randrange(2, 40)):
            data[rng.randrange(0, head)] = rng.randrange(256)
    elif kind == "huge":
        i = rng.randrange(0, max(1, head - 8))
        data[i:i + 8] = struct.pack("<Q", rng.choice([2**63, 2**64 - 1, 2**40, 2**32, len(data) + 1]))
    else:
        i = rng.randrange(0, head)
        n = rng.randrange(1, 64)
        data[i:i + n] = bytes(n)
    mut = ROOT + "/mut" + os.path.splitext(seed)[1]
    open(mut, "wb").write(data)
    for args in (["info", mut, "--json"], ["diff", seed, mut, "--json"]):
        rc, out = run(args)
        counts[rc] = counts.get(rc, 0) + 1
        if rc not in (0, 1, 2):
            bad.append((it, kind, seed, args[0], rc))
            open(ROOT + "/crash_%d_%s%s" % (it, args[0], os.path.splitext(seed)[1]), "wb").write(data)
        else:
            try:
                json.loads(out)
            except Exception:  # noqa: BLE001
                bad.append((it, kind, seed, args[0], "output is not JSON"))
    # a damaged merged file or adapter inside a census
    if seed.endswith("merged_q.gguf") or seed.endswith("adapter.gguf"):
        merged = mut if seed.endswith("merged_q.gguf") else src_dir + "/merged_q.gguf"
        adapter = mut if seed.endswith("adapter.gguf") else src_dir + "/adapter.gguf"
        rc, out = run(["gate", "--base", src_dir + "/base", "--adapter", adapter, "--merged", merged, "--rows", "32", "--json"])
        counts[rc] = counts.get(rc, 0) + 1
        if rc not in (0, 1, 2):
            bad.append((it, kind, seed, "gate", rc))
            open(ROOT + "/crash_%d_gate.gguf" % it, "wb").write(data)
print("%d damaged files, exit codes seen: %s" % (N, dict(sorted(counts.items(), key=lambda kv: str(kv[0])))))
for b in bad[:20]:
    print("  PROBLEM:", b)
print("FUZZ: %s" % ("no crash, no hang, every answer is JSON" if not bad else "%d problems" % len(bad)))
sys.exit(1 if bad else 0)
