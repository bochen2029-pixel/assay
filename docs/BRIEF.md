# assay: build brief (v0.1)

**For:** the agent building this tool. **From:** the session that designed it (2026-11-26).
**The owner's standing rules for tools are in section 6. Read them before writing code.**

## 1. What assay is

A single C++ executable that answers one question about a model file: **what is it actually made
of?** Is this file the base model plus this adapter? Which tensors differ from another file, and by
how much? Did a merge finish?

Why it exists: on 2026-11-26 another session found, by hand-written Python, that the owner's shipped
model `$ASSAY_SHIPPED` holds the fine-tune's update on only 51 of the 128
matrices the adapter trained. The merge had crashed partway in August and nothing checked the
weights afterwards. Its write-up and scripts are your reference and your oracle; read them first:

- `$ASSAY_SWEEP/FINDING_partial_merge.md` (the finding and its three kinds of evidence)
- `$ASSAY_SWEEP/check_merge_scale.py`, `merge_census.py`, `merge_by_shard.py`,
  `verify_gguf.py`, `merge_census.json` (the method, the tensor-name mapping, the file paths, the
  expected numbers)
- `$ASSAY_SWEEP/README.md` and `merged/README.md` (the complete merged file)

Treat the study's folders, the model folders and every model file as **read-only**.

## 2. Verbs

Every verb takes `--json` and prints one JSON object; without it, short plain text.

| verb | does |
|---|---|
| `assay info FILE` | format (safetensors or GGUF), every tensor's name, shape and storage type, metadata keys, total size; `--hash` adds the file's sha256 |
| `assay diff A B` | tensor by tensor: byte-identical, same shape with different bytes, shape differs, missing on one side; totals |
| `assay census --base BASE --adapter ADAPTER --merged MERGED` | for every matrix the adapter trained: the least-squares scale `c` at which the adapter's update `B·A` sits inside `MERGED − BASE`; classes `merged` (c equals the trained scale `alpha / r` within tolerance), `absent` (c near 0), `other`; totals by matrix kind |
| `assay gate ...` (census arguments) `--require N` | exit code 0 only if exactly N matrices are `merged` and none is `other`; for use at the end of a merge script |
| `assay --selftest`, `assay --about`, `assay --mcp` | the family's standard surfaces (section 6) |

Details that matter:

- **Formats.** safetensors (8-byte header length, JSON header, raw tensors; f32, f16, bf16) and GGUF
  (metadata key-values, tensor infos, aligned data). Memory-map the files; they are 6 to 20 GB.
- **Quantised tensors.** The GGUF files here are `Q5_K_M`: mostly `Q5_K` and `Q6_K` blocks of 256
  values, plus `F32`. Implement dequantisation for the types present in the two GGUF files of
  section 4 (and `Q8_0`, `Q4_K`, `F16` if cheap). The reference implementation is in llama.cpp's
  quantisation source on this machine (find it with a file search for `ggml-quants.c`);
  it is MIT-licensed, so port carefully and credit it in the README.
- **The scale.** For a matrix, `c = <D, BA> / <BA, BA>` with `D = merged − base`, taken over a sample
  of rows (default 256 rows, `--rows all` for everything). Quantisation noise is nearly orthogonal to
  `BA`, so `c` comes out at the merge scale or at zero. Read `alpha` and `r` from
  `adapter_config.json`. Tensor names differ between the three files (Hugging Face names, PEFT
  adapter keys, GGUF names); the mapping for this architecture is in the reference scripts. Print a
  clear error for any adapter matrix you cannot map, never skip one silently.
- Every result carries a receipt: the sha256 of each input file's header region and of the result.

## 3. What "done" means

`assay` is correct when it reproduces the reference results on the real files, in under two minutes
for the census:

1. Shipped file: `census` reports **51 merged at c between 1.99 and 2.00, 77 absent, 0 other**, with
   the split by kind in the finding's table (down 19, gate 16, up 16, attention 0 of 32).
2. Complete file `$ASSAY_SWEEP/merged/Qwen3.5-9B-emit-v11-complete128-Q5_K_M.gguf`:
   **128 of 128 merged**.
3. `gate --require 128` exits 0 on the complete file and non-zero on the shipped file.
4. `diff` of the shipped and the complete file: 442 tensors on each side, **365 byte-identical and
   77 different**, and the 77 are exactly the matrices the census calls absent in the shipped file.
5. A stock base-model GGUF as `--merged` (the finding names one): 0 merged, 128 absent.

## 4. Acceptance tests (I will rerun all of them)

1. `build.bat` produces `assay.exe` with no warnings at `/W4`.
2. `assay --selftest` passes with no model files present: it writes tiny synthetic safetensors and
   GGUF files to a temporary folder and checks the parsers, each dequantiser against values computed
   independently, the scale estimate on a planted merge at a known scale, and `gate`'s exit codes.
3. The five results of section 3, with the commands and their output in `docs/devlog.md`.
4. `assay info` on each of the files used lists the same tensor count the reference scripts report.
5. No file outside `C:/assay` is created or changed (temporary files go under `C:/assay/tmp`).

## 5. Not in v0.1 (list them in the README as planned)

Writing or merging model files; SVD, rank truncation, sham and complement adapters (the reference
scripts `make_truncated.py` and friends do these in Python today); other architectures' name maps.

## 6. The owner's rules for tools (not optional)

- **C++20 only**, MSVC 2022, one self-contained `assay.exe`, operating-system APIs only, no
  third-party libraries, static CRT. Mirror vramtop (`build.bat`, file layout, code conventions)
  and take the standard surfaces from there and from abacus: `--json`, `--selftest`,
  `--about` (a short card), `--mcp` (a stdio MCP server exposing info, diff, census and gate).
- The repository is `C:/assay`: `README.md` written as the contract (what every verb promises),
  `LICENSE` (MIT, same holder line as vramtop's `LICENSE`), `.gitignore`, `build.bat`,
  `docs/devlog.md` written as the work happens. Local git, commits at each working milestone, tag
  `v0.1.0` when the acceptance tests pass. Push nothing.
- Headless command line only. Work autonomously: decide, note the reason in the devlog, continue.

## 7. Machine rules (they bite)

- Windows 11. Two shells: Git Bash and PowerShell 7. **Write every path with forward slashes** in
  shell commands (`C:/assay/build.bat`); Git Bash eats backslashes.
- **Heredocs are blocked by a hook.** Never put file content in a shell command. Create files with
  the Write tool and change them with the Edit tool. Read nopdocs' `PROMPT.md` once.
- Write only inside `C:/assay`. No downloads, no network, **no GPU**. Other sessions are using this
  machine: keep to at most 8 threads, and do not start anything that runs for more than a few minutes
  without need.
- End commit messages with: `Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>`
- Python 3.13 with numpy is installed and you may use it **only** as a throwaway oracle while testing
  (the reference scripts are Python). Nothing in the tool may depend on it.

## 7a. Addendum, 2026-11-26, from the session that wrote the reference scripts (this overrides the text above where they differ)

Read `$ASSAY_SWEEP/oracle/README.md` (with `cases.txt` and `case_N.json` beside it, made
by `../census_oracle.py`). It gives eight census cases to match and nine traps.

- **Tolerance.** "c between 1.99 and 2.00" in section 3 was a rounding. On the 256-row sample the 51
  merged matrices run from 1.985 to 2.003, and with a quantised base from 1.976 to 2.023. Use a
  tolerance of 0.03 around the adapter's own scale. The largest absent value anywhere is 0.026.
- **Judge c against the adapter's own `alpha / r`, never a constant.** One oracle case is a rank-4
  cut (alpha 4, r 4): the same 51 matrices are merged at c near 1.0.
- **`gate` defaults to "all of the adapter's matrices are merged".** `--require N` is an option.
- **A census must work from three GGUF files:** accept a GGUF as the base, and accept run-time GGUF
  adapters (`$ASSAY_SWEEP/gguf/*.gguf`: they use GGUF tensor names and carry
  `adapter.lora.alpha`, so no name mapping is needed).
- **`diff` needs a class "type differs"** apart from "different bytes" (a stock file against either
  v11 file: 427 against 442 tensors, and 87 shared tensors differ in quantisation type).
- Guard a zero denominator when `B` is zero on the sampled rows.
- Test every dequantiser on **whole blocks** against the reference: a census forgives a decoder that
  is wrong in its low bits, and `diff` and any later use do not.
- The eight cases, as (merged / absent): shipped file with the trained adapter and the full-precision
  base 51 / 77; the same with the stock GGUF as base 51 / 77; complete file 128 / 0; shipped file
  against the rank-4 cut 51 merged at c near 1.0; against the sham adapter 0 / 128; against the
  51-matrix adapter 51 of 51; against the 77-matrix adapter 0 of 77; the stock GGUF as the merged
  file 0 / 128.

## 8. What to hand back

A short report: what was built; the output of each acceptance test; anything you changed from this
brief and why; what you would do next. State plainly anything that does not work or that you could
not check.
