"""Throwaway check of the MCP server on the real files: feeds tests/mcp_requests.jsonl to `assay --mcp` and
prints one line per answer. Not part of assay.

Run:  python -B tests/mcp_check.py      (paths: tests/paths.local.env; ${ASSAY_...} in the requests are filled in)
"""
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "oracle"))
from _paths import ASSAY, TESTS, path  # noqa: E402

raw = open(os.path.join(TESTS, "mcp_requests.jsonl"), "r", encoding="utf-8").read()
req = re.sub(r"\$\{ASSAY_([A-Z_]+)\}", lambda m: path(m.group(1)), raw).encode("utf-8")
p = subprocess.run([ASSAY, "--mcp"], input=req, capture_output=True)
lines = [json.loads(x) for x in p.stdout.decode("utf-8").splitlines() if x.strip()]
print("server exit %d, %d answers to %d lines sent" % (p.returncode, len(lines), len(req.splitlines())))
ok = p.returncode == 0 and len(lines) == 7
for a in lines:
    i = a.get("id")
    r = a.get("result", {})
    if i == 1:
        print(" 1 initialize: protocol %s, server %s" % (r.get("protocolVersion"), r.get("serverInfo")))
        ok &= r.get("protocolVersion") == "2025-11-25"
    elif i == 2:
        names = [t["name"] for t in r["tools"]]
        print(" 2 tools/list:", names)
        ok &= names == ["info", "diff", "census", "gate"]
    elif i == 3:
        s = r["structuredContent"]["result"]
        print(" 3 info svd_r4.gguf: format %s, %d tensors, tensors_listed %s, isError %s" % (s["format"], s["tensor_count"], s["tensors_listed"], r["isError"]))
        ok &= s["tensor_count"] == 256 and not r["isError"]
    elif i in (4, 5):
        s = r["structuredContent"]["result"]
        print(" %d gate: totals %s, gate %s, receipt %s, resultType %s" % (i, s["totals"], s["gate"], r["structuredContent"]["receipt"]["id"], r.get("resultType")))
        ok &= s["gate"]["pass"] == (i == 5) and json.loads(r["content"][0]["text"]) == r["structuredContent"]
    elif i == 6:
        e = r["structuredContent"]["error"]
        print(" 6 census with a missing base: isError %s, %s: %s" % (r["isError"], e["code"], e["message"]))
        ok &= r["isError"] and e["code"] == "E_OPEN"
    elif i == 7:
        print(" 7 ping:", r)
        ok &= r == {}
print("MCP CHECK: %s" % ("ok" if ok else "PROBLEM"))
sys.exit(0 if ok else 1)
