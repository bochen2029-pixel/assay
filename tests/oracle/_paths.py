"""Where the oracle scripts find the reference files: tests/paths.local.env, overridden by the environment.
See tests/paths.example.env for the names. Not part of assay."""
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.dirname(_HERE)
ROOT = os.path.dirname(TESTS)
ASSAY = os.environ.get("ASSAY_EXE", os.path.join(ROOT, "assay.exe")).replace("\\", "/")


def _load():
    vals = {}
    f = os.path.join(TESTS, "paths.local.env")
    if os.path.exists(f):
        for line in open(f, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                vals[k.strip()] = v.strip()
    for k in list(vals) + [k for k in os.environ if k.startswith("ASSAY_")]:
        if k in os.environ:
            vals[k] = os.environ[k]
    return vals


_VALS = _load()


def path(name):
    """The value of ASSAY_<name>; exits with a clear message when it is not set."""
    key = "ASSAY_" + name
    if key not in _VALS or _VALS[key].startswith("/path/to/"):
        raise SystemExit("set %s in tests/paths.local.env or in the environment (see tests/paths.example.env)" % key)
    return _VALS[key]
