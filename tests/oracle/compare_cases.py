"""Throwaway oracle check: run assay on the eight census cases of the reference census ($ASSAY_SWEEP/oracle)
and compare every matrix's c with the reference's case_N.json. Not part of assay. Paths: tests/paths.local.env.

Run:  python -B tests/oracle/compare_cases.py [case numbers...]
"""
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _paths import ASSAY, path  # noqa: E402

S = path("SWEEP")
BASE = path("BASE_HF")
SHIPPED = path("SHIPPED")
STOCK = path("STOCK")
COMPLETE = S + "/merged/Qwen3.5-9B-emit-v11-complete128-Q5_K_M.gguf"
TRAINED = path("ADAPTER")
CASES = {
    1: (BASE, TRAINED, SHIPPED),
    2: (STOCK, TRAINED, SHIPPED),
    3: (STOCK, TRAINED, COMPLETE),
    4: (BASE, S + "/adapters/svd_r4", SHIPPED),
    5: (BASE, S + "/adapters/sham_r4", SHIPPED),
    6: (BASE, S + "/adapters/as_shipped_51_r32", SHIPPED),
    7: (BASE, S + "/adapters/missing_77_r32", SHIPPED),
    8: (BASE, TRAINED, STOCK),
}
want = [int(x) for x in sys.argv[1:]] or sorted(CASES)
all_ok = True
for n in want:
    base, adapter, merged = CASES[n]
    t0 = time.time()
    p = subprocess.run([ASSAY, "census", "--base", base, "--adapter", adapter, "--merged", merged, "--json"], capture_output=True, text=True)
    dt = time.time() - t0
    if p.returncode != 0:
        print("case %d: assay exit %d: %s" % (n, p.returncode, (p.stdout + p.stderr)[:400]))
        all_ok = False
        continue
    res = json.loads(p.stdout)["result"]
    ref = json.load(open("%s/oracle/case_%d.json" % (S, n)))
    mine = {(r["layer"], r["kind"]): r for r in res["records"]}
    worst, worst_ratio, missing = 0.0, 0.0, 0
    for r in ref["records"]:
        m = mine.get((r["layer"], r["matrix"]))
        if m is None:
            missing += 1
            continue
        worst = max(worst, abs(m["c"] - r["c"]))
        worst_ratio = max(worst_ratio, abs(m["ratio"] - r["ratio"]))
    t = res["totals"]
    same_counts = (t["merged"], t["absent"], t["other"]) == (ref["merged"], ref["absent"], ref["other"])
    same_scale = res["adapter"]["scale"] == ref["expected_scale"]
    rng_ok = True
    for key, refkey in (("c_merged", "c_merged"), ("c_absent", "c_absent")):
        a, b = res[key], ref[refkey]
        if (a is None) != (b is None) or (a is not None and (abs(a[0] - b[0]) > 1e-9 or abs(a[1] - b[1]) > 1e-9)):
            rng_ok = False
    ok = same_counts and same_scale and rng_ok and missing == 0 and len(mine) == len(ref["records"]) and worst < 1e-9
    all_ok = all_ok and ok
    print("case %d: %s  assay %d/%d/%d  reference %d/%d/%d  scale %s vs %s  matrices %d vs %d  max |c - c_ref| %.2e  (%.1f s)" % (
        n, "MATCH" if ok else "DIFFERS", t["merged"], t["absent"], t["other"], ref["merged"], ref["absent"], ref["other"],
        res["adapter"]["scale"], ref["expected_scale"], len(mine), len(ref["records"]), worst, dt))
print("ALL EIGHT MATCH" if all_ok and len(want) == 8 else ("all requested match" if all_ok else "SOMETHING DIFFERS"))
sys.exit(0 if all_ok else 1)
