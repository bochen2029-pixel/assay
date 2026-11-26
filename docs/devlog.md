# assay devlog

Written as the work happens. Newest entries at the bottom. Times are local, 2026-11-26.

## 1. Reading (before any code)

Read, in this order: `docs/BRIEF.md`; `$ASSAY_SWEEP/FINDING_partial_merge.md`;
`check_merge_scale.py`, `merge_census.py`, `merge_by_shard.py`, `verify_gguf.py`, `merge_census.json`,
`compare_gguf.py`, `merge_complete.py`, `build_complete.sh`; both READMEs; vramtop (build.bat, LICENSE,
README, `vramtop.cpp`, `app_util.h`, the rc and manifest); abacus (README, CONVENTIONS,
`contracts/envelope.md`, the MCP server in `core/src/server.cpp`); nopdocs' `PROMPT.md`; llama.cpp b9627
in its source tree (`ggml/src/ggml-quants.c`, `ggml-common.h`, `ggml.c` type table,
`gguf-py/gguf/quants.py`, `gguf_reader.py`, `constants.py`, `tensor_mapping.py`).

While the first code was being written the brief gained section 7a (an addendum from the session that
wrote the reference scripts) and `$ASSAY_SWEEP/oracle/` (eight census cases, nine traps).
Read both, and `census_oracle.py`. Everything below takes the addendum into account.

Facts about the files, from a throwaway Python survey (`tmp/oracle/survey.py`, gguf-py as the reader):

| file | tensors | storage types |
|---|---|---|
| shipped `$ASSAY_SHIPPED` | 442 | Q5_K 223, F32 184, Q6_K 35 |
| complete `.../merged/Qwen3.5-9B-emit-v11-complete128-Q5_K_M.gguf` | 442 | Q5_K 223, F32 184, Q6_K 35 |
| stock `$ASSAY_STOCK` | 427 | F32 177, Q5_K 132, Q6_K 70, Q8_0 48 |
| adapter `$ASSAY_ADAPTER/adapter_model.safetensors` | 256 (128 pairs) | F32 |
| base `$ASSAY_BASE_HF` (in WSL), 4 shards | 775 | BF16 727, F32 48 |

So the decoders that the acceptance tests need are Q5_K, Q6_K, Q8_0 (the stock file has it), F32 and BF16.

The base model lives inside WSL (`$ASSAY_BASE_HF`). From Windows it is
`$ASSAY_BASE_HF`. There is no copy on a Windows drive (searched
with Everything). A test showed Windows can memory-map a file on that share (about 150 MiB/s cold).

## 2. Decisions

Each is a place where the brief left a choice, or where I departed from it. Reasons included.

1. **File layout: flat, like GPUz.** `assay.cpp` (command line, help, `--about`), `verbs.cpp` (envelope,
   receipt, `info`, `diff`), `census.cpp` (`census`, `gate`), `model.cpp` (safetensors and GGUF readers),
   `dequant.cpp` (decoders), `os.cpp` (the only file that includes `windows.h`), `mcp.cpp`,
   `selftest.cpp`, `util.h`. Objects go to `tmp/obj` so the folder stays clean; `assay.exe` lands beside
   `build.bat`.
2. **`/WX` on top of `/W4`.** The acceptance test is "no warnings at /W4"; making warnings errors keeps it
   true without anyone having to read the build output.
3. **SHA-256 comes from Windows CNG (`bcrypt.dll`).** It is an operating-system API, so it is inside the
   rule, and it uses the CPU's SHA instructions: hashing a 6.6 GB file takes seconds.
4. **Exit codes: 0 ok, 1 "no", 2 error, 3 selftest failed.** GPUz uses 1 for bad arguments. A gate needs 1
   to mean exactly "the check ran and said no", so bad arguments are 2 here, as in abacus (0 ok, 1
   refuted, 2 error). `diff` follows the same rule: 0 only when every tensor is byte-identical.
5. **Shapes are printed outermost dimension first** (rows, columns), the safetensors order. GGUF stores the
   reverse; the reader turns it round once, so a matrix has one shape whichever file it is in.
6. **Row sample = the reference's sample:** the first and the last 128 rows of each matrix (default
   `--rows 256`). The same rows mean the same numbers, so every matrix's c can be compared with the
   reference to many digits, which is a much harder test than "51 of 128".
7. **Tolerance is on c / scale, default 0.03** (addendum: 0.03 around the adapter's own scale, and judge
   `c / (alpha / r)`, never a constant). I apply the 0.03 to the ratio c / (alpha / r), not to c. Reason:
   with the same weight change written as scale 2 or as scale 1 (the reference's own cut-down adapters),
   the error of c scales with the scale, so only the ratio has one meaning for every adapter. At scale
   2.0 this makes the windows 1.94 to 2.06 and -0.06 to +0.06; `--tol 0.015` gives exactly 1.97 to 2.03.
   The eight oracle cases come out the same either way (worst observed: 0.024 from the scale, 0.026 from
   zero, at scale 2.0).
8. **A sample that decides nothing is replaced by all rows.** Addendum trap 8 asks for a guard when B is
   zero on the sampled rows. I made it one rule: if the adapter's update is zero on the sample, or the
   standard error of c is larger than the tolerance, the matrix is measured again on every row and that
   measurement is the one reported (`rows` in its record says so). A matrix whose update is zero on every
   row has no c; it is classed `other` with the reason, because "merged" cannot be shown for it.
9. **The standard error of c is reported.** se = sqrt(|D - c BA|^2 / (n - 1)) / |BA|: what c would scatter
   by if what is left after removing c * BA were independent noise. It is a lower bound (quantisation
   also shrinks weights slightly, which moves c by about 0.01 at scale 2), but it tells "cannot tell"
   apart from "wrong scale" in an `other` line.
10. **Never skip:** every tensor in the adapter file must be half of a LoRA pair, every pair must be found
    in the base and in the merged file with the right shape and a decodable type. Otherwise the census
    stops with exit 2 and lists every problem. DoRA, `fan_in_fan_out` and `alpha_pattern` are refused
    with a sentence each; rsLoRA is handled (alpha / sqrt(r)).
11. **Names.** A weight is looked up by its exact name first, then by its other spellings: the seven kinds
    of the reference scripts (`mlp.down_proj` -> `ffn_down`, ...) with the prefixes
    `model.language_model.layers.N.` (verified on the real files) and `model.layers.N.` (the plain
    llama-style naming in llama.cpp's `tensor_mapping.py`; not verified on a real file here). The map
    works in both directions, so a GGUF adapter can be used with a safetensors base.
12. **Receipts.** `result_sha256` is the SHA-256 of the bytes of the `result` value as printed; the id is
    `assay1:` plus 12 hex digits of a hash over the tool version, the verb, each input's header hash and
    the result hash. Paths and timings are outside the hashes. The header region is everything before
    the tensor data (safetensors: 8 + N bytes; GGUF: up to the aligned start of the data); JSON side
    files are hashed whole.
13. **`diff` gives the size of a difference** (`rel` = |A - B| / |A|, and the largest |a - b|) for tensors
    that differ, because the brief's first section asks "by how much". `--bytes` turns it off.
14. **`--names CLASS`** on `diff`, `census` and `gate` prints only the tensor names of one class, one per
    line. It exists so that "the 77 different tensors are exactly the 77 absent matrices" can be checked
    with two commands and a sort, without Python.
15. **`info --tensor NAME`** prints one tensor's fingerprint: sha256 of its stored bytes and of its values
    as float32. It is how the decoders are checked on whole real tensors against the reference
    implementation (addendum trap 9), and it answers "are these two tensors the same weights".
16. **Output is ASCII.** PowerShell decodes a native program's output with the console code page, and a
    middle dot becomes two wrong characters in someone's log. Nothing here needs more than ASCII.
17. **Decoders beyond the brief's list:** Q2_K, Q3_K, Q4_0, Q4_1, Q5_0, Q5_1 as well as Q4_K, Q5_K, Q6_K,
    Q8_0, F16, BF16, F32. Each is about fifteen lines and each has an independent implementation
    (gguf-py) to be tested against on whole blocks. IQ*, TQ*, MXFP4, NVFP4, Q1_0, Q8_1, Q8_K and F64 are
    listed by `info` and compared by `diff` as bytes; asking for their values is an error, not a guess.

## 3. First build, first numbers

`build.bat` -> `assay.exe`, no warnings (`/W4 /WX`).

First census on the shipped file, 2.8 s wall, 8 threads:

```
$ assay census --base $ASSAY_BASE_HF --adapter $ASSAY_ADAPTER --merged $ASSAY_SHIPPED
128 matrices; scale as trained: 2 (alpha 64 / r 32); tolerance 0.03 on c / scale; rows 256 (first 128, last 128) of each matrix
kind                 n  merged  absent  other     c min  c median    c max
mlp.down_proj       32      19      13      0    -0.007    +1.993   +2.002
mlp.gate_proj       32      16      16      0    -0.006    +0.999   +2.003
mlp.up_proj         32      16      16      0    -0.006    +1.001   +2.000
self_attn.k_proj     8       0       8      0    -0.011    -0.006   -0.001
self_attn.o_proj     8       0       8      0    -0.008    +0.007   +0.014
self_attn.q_proj     8       0       8      0    -0.016    -0.002   +0.004
self_attn.v_proj     8       0       8      0    -0.007    -0.001   +0.004
total              128      51      77      0
c of the merged: 1.985 to 2.003;  c of the absent: -0.016 to +0.014
```

Then all eight oracle cases, each compared matrix by matrix with the reference's `case_N.json` by a
throwaway script (`tmp/oracle/compare_cases.py`; it runs `assay census ... --json` and reads both):

```
case 1: MATCH  assay 51/77/0  reference 51/77/0  scale 2 vs 2.0  matrices 128 vs 128  max |c - c_ref| 4.00e-14  (2.2 s)
case 2: MATCH  assay 51/77/0  reference 51/77/0  scale 2 vs 2.0  matrices 128 vs 128  max |c - c_ref| 4.97e-14  (2.0 s)
case 3: MATCH  assay 128/0/0  reference 128/0/0  scale 2 vs 2.0  matrices 128 vs 128  max |c - c_ref| 6.11e-14  (2.2 s)
case 4: MATCH  assay 51/77/0  reference 51/77/0  scale 1 vs 1.0  matrices 128 vs 128  max |c - c_ref| 3.31e-14  (1.5 s)
case 5: MATCH  assay 0/128/0  reference 0/128/0  scale 1 vs 1.0  matrices 128 vs 128  max |c - c_ref| 1.24e-16  (1.5 s)
case 6: MATCH  assay 51/0/0  reference 51/0/0  scale 2 vs 2.0  matrices 51 vs 51  max |c - c_ref| 4.00e-14  (1.6 s)
case 7: MATCH  assay 0/77/0  reference 0/77/0  scale 2 vs 2.0  matrices 77 vs 77  max |c - c_ref| 2.95e-16  (1.4 s)
case 8: MATCH  assay 0/128/0  reference 0/128/0  scale 2 vs 2.0  matrices 128 vs 128  max |c - c_ref| 3.02e-16  (3.2 s)
ALL EIGHT MATCH
```

Every one of the 895 matrix measurements agrees with the reference to 13 digits or better. The reference
sums in numpy's order and assay in its own, which is the whole difference.
