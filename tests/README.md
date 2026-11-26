# tests/

Nothing here is needed to build or to run assay. `assay --selftest` is the tool's own test and needs no
file and no other program. These are the checks against the real model files of the machine assay was
built on, and the throwaway Python oracles that say where the selftest's expected values came from.

**Paths.** The scripts name no machine. They read the reference files' locations from
`tests/paths.local.env` (copy `tests/paths.example.env`; git ignores the copy), and environment
variables of the same names override it. `docs/devlog.md` and `docs/acceptance-2026-11-26.txt` write
those locations the same way: `$ASSAY_BASE_HF`, `$ASSAY_ADAPTER`, `$ASSAY_SHIPPED`, `$ASSAY_STOCK`,
`$ASSAY_SWEEP`, `$ASSAY_MODELS_DIR`.

| file | what it does |
|---|---|
| `acceptance.sh` | Every acceptance command on the real files, each with its output and exit code: the nine census results, `gate`, `diff` and the name comparison, the three-GGUF census, tensor counts, the whole-file hash, the selftest. `bash tests/acceptance.sh` (Git Bash; about three minutes). |
| `oracle/compare_cases.py` | Runs `assay census --json` on the eight reference cases and compares every matrix's c with the reference's `case_N.json` (`$ASSAY_SWEEP/oracle`). |
| `oracle/dequant_digests.py` | Decodes 2,048 pseudo-random blocks per storage type with gguf-py and with llama.cpp's compiled `dequantize_row_*`, and prints the digests that `selftest.cpp` carries. |
| `oracle/real_tensors.py` | Whole tensors of real files: `assay info --tensor` against both reference decoders, bit for bit. |
| `mcp_requests.jsonl`, `mcp_check.py` | Feeds the MCP server through a real pipe and checks each answer. |
| `fuzz_headers.py` | Damages small valid files a few hundred ways and requires an answer or a clean error every time. |

The Python scripts are oracles, not parts of the tool: Python 3 with numpy, and gguf-py imported from
the llama.cpp b9627 source tree. Run them with `python -B` so that Python writes no cache files into
that tree.
