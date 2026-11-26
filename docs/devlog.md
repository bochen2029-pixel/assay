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

Facts about the files, from a throwaway Python survey (gguf-py as the reader; not kept, `assay info`
reports the same counts now):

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
throwaway script (now `tests/oracle/compare_cases.py`; it runs `assay census ... --json` and reads both):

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

Every one of the 896 matrix measurements agrees with the reference to 13 digits or better. The reference
sums in numpy's order and assay in its own, which is the whole difference.

Committed as the first milestone (`a081d48`).

## 4. The decoders, on whole blocks, against two references

Addendum trap 9: a census forgives a decoder that is wrong in its low bits, so the decoders must be
checked on whole blocks against the reference, not through the census.

Two independent implementations of the same formats are on this machine: gguf-py's numpy decoder
(`gguf-py/gguf/quants.py`, b9627) and the compiled C reference itself (`$ASSAY_GGML_BASE_DLL`
from the b9627 Windows release exports `dequantize_row_*`; loaded read-only through ctypes, CPU only).

`tests/oracle/dequant_digests.py` makes 2,048 pseudo-random blocks per storage type (splitmix64 with a
fixed seed; the half-precision scale fields get bit 14 cleared so every scale is finite), decodes them
with both references and prints the SHA-256 of the float32 values:

```
$ python -B tests/oracle/dequant_digests.py
    { DType::Q4_0,  2048, "449571345250d766...", ... },  // the compiled C reference gives the same bits
    { DType::Q4_1,  2048, "75ffc7e07927faf6...", ... },  // the compiled C reference gives the same bits
    { DType::Q5_0,  2048, "89409d6d61e7b015...", ... },  // the compiled C reference gives the same bits
    { DType::Q5_1,  2048, "1197910c1c8f90a3...", ... },  // the compiled C reference gives the same bits
    { DType::Q8_0,  2048, "6482e9264e889547...", ... },  // the compiled C reference gives the same bits
    { DType::Q2_K,  2048, "3c063cf5f0f330f9...", ... },  // the compiled C reference gives the same bits
    { DType::Q3_K,  2048, "59e6b21d34274342...", ... },  // the compiled C reference gives the same bits
    { DType::Q4_K,  2048, "bf4860f8b54055e1...", ... },  // the compiled C reference gives the same bits
    { DType::Q5_K,  2048, "13dd6e896590e8e4...", ... },  // the compiled C reference gives the same bits
    { DType::Q6_K,  2048, "42ef5bfde4e08ac2...", ... },  // the compiled C reference gives the same bits
    f16 (all 63490 patterns that are not NaN): "680bbc22915f61aa..."
    bf16 (all 65536 patterns): "9207d7eb28680a09..."
    f16: the compiled C reference gives the same bits
    bf16: the compiled C reference gives the same bits
// the two references agree bit for bit on every block type
```

(Digests shortened here; the full ones are in `selftest.cpp`.) The two references agree with each other
on every type, so there is one right answer per block. The selftest generates the same blocks in C++,
decodes them with assay's decoders and compares digests: all ten block types and both 16-bit float types
are bit-identical. A further check flips one bit in one of the 2,048 Q5_K blocks and requires the digest
to change, so the check is known to be able to fail.

Then whole real tensors. `assay info FILE --tensor NAME` prints the SHA-256 of a tensor's values as
float32; `tests/oracle/real_tensors.py` computes the same hash with gguf-py and with the C reference:

```
$ python -B tests/oracle/real_tensors.py
Qwen3.5-9B-emit-v11-Q5_K_M.gguf: 442 tensors; checking 9
   output_norm.weight                           F32           4096 values  assay == gguf-py
   blk.0.attn_gate.weight                       Q5_K      16777216 values  assay == gguf-py  C reference same
   blk.11.attn_k.weight                         Q5_K       4194304 values  assay == gguf-py  C reference same
   blk.0.attn_qkv.weight                        Q6_K      33554432 values  assay == gguf-py  C reference same
   blk.9.ffn_down.weight                        Q6_K      50331648 values  assay == gguf-py  C reference same
   ...
Qwen3.5-9B-Q5_K_M.gguf: 427 tensors; checking 12
   blk.0.ssm_alpha.weight                       Q8_0        131072 values  assay == gguf-py  C reference same
   blk.21.ffn_down.weight                       Q6_K      50331648 values  assay == gguf-py  C reference same
   ...
Qwen3-1.7B-STOCK-Q4_K_M.gguf: 311 tensors; checking 6
   blk.13.ffn_gate.weight                       Q4_K      12582912 values  assay == gguf-py  C reference same
   ...
qwen3-embedding-0.6b-q8_0.gguf: 310 tensors; checking 4
all-MiniLM-L6-v2-ggml-model-f16.gguf: 101 tensors; checking 4
   token_embd.weight                            F16       11720448 values  assay == gguf-py
mmproj-Qwen3.5-9B-BF16.gguf: 334 tensors; checking 4
   v.blk.20.ffn_down.weight                     BF16       4958208 values  assay == gguf-py
45 tensors checked, 0 mismatches
```

Verified on real files: F32, F16, BF16, Q4_K, Q5_K, Q6_K, Q8_0. On synthetic blocks only: Q2_K, Q3_K,
Q4_0, Q4_1, Q5_0, Q5_1 (no file of those types is on this machine).

What makes bit-identity possible: the decoders do every product and sum as its own float32 operation
(`#pragma fp_contract(off)`, the default x64 instruction set), which is what numpy does and what this
build of the C reference does.

## 5. The selftest

`assay --selftest` (112 checks, about half a second) writes its files to `tmp/selftest-<pid>` next to
the exe and removes them. What it covers, and where the expected values come from:

- SHA-256 against the FIPS examples; the JSON reader and writer; all 65,536 half-precision patterns
  against plain arithmetic, and the half and bfloat16 digests of section 4.
- Every decoder against the reference digests (section 4), and against this file's own encoders for Q8_0,
  Q4_K, Q5_K, Q6_K, F16 and BF16 (written from the format description; the round trip must stay within the
  quantisation step).
- The safetensors and GGUF readers: shapes, types, offsets, metadata of every GGUF value type, a custom
  alignment, a header whose order is not the file order, a row that starts inside a quantisation block;
  and fifteen ways of being broken (truncated, a length field larger than the file, a wrong size, an
  unknown type id, duplicate names, GGUF version 1, an impossible tensor count...), each refused.
- `info` and `diff` on those files, including the receipt rule and the six diff classes.
- The census on a planted model of 11 matrices (two shards and an index as the base, a PEFT adapter with
  alpha 8 and r 4, GGUF merged files): an exact merge (every c within 6e-9 of 2), the same merge through
  Q4_K, Q5_K, Q6_K, Q8_0 and F16, a merge that stopped early (7 merged, 4 absent, and exactly the right
  4), one matrix at half scale (`other`), the same update written as a scale-1 adapter (merged at c near
  1), three GGUF files with a run-time adapter, a merged checkpoint in safetensors, the `model.layers.N.`
  spelling, B zero on the sampled rows (falls back to all rows), B zero everywhere (`other`), an adapter
  matrix that is not in the base, a stray tensor in the adapter, a wrong shape (each exit 2, each named),
  and one thread against eight (the same receipt).
- `gate`'s exit codes through `assay.exe` run as a child process: 0, 1 and 2, `--require`, `--json`,
  `--names`; and `diff`'s 0 and 1.
- The MCP handler: both protocol styles, the four tools, a real tool call, errors.

## 6. Four things that were wrong on the way

1. **A selftest line printed numbers from the previous check.** The message was built from a variable that
   the condition in the same call filled in; C++ does not say which argument is evaluated first. The check
   itself was right, its text was not ("c 2.0000 to 2.0000" for a quantised merge looked too good, which
   is how it was noticed). The values are now computed before the call.
2. **The MCP tool list was not one line.** The list is a readable raw string in the source and its line
   breaks went out on the wire, where one line is one message. The in-process test parsed it happily. It
   showed only when the real server was fed through a pipe (`tests/mcp_check.py`). Fixed, and the
   selftest now requires every answer to be a single line.
3. **`--rows all` held 13.8 GB.** Pages read through a mapping stay in the working set until the system
   takes them back, and on a machine shared with other sessions that pushes their memory out. `MapFile`
   now lets go of a range once it has been read (`VirtualUnlock` on pages that were never locked removes
   them from the working set; they stay in the file cache while memory is free). Measured: the same
   census, 645 MB peak without it, 143 MB with it, no difference in time; `--rows all` 448 MB instead of
   13.8 GB; `diff` of two 6.6 GB files about 320 MB. The peak is printed with every timing line.
4. **The inner loop was scalar and cache-hostile.** `--rows all` took 131 s and about 700 CPU-seconds on
   local files. A micro-benchmark and the compiler's listing showed that MSVC had left
   `acc[j] += b * a[j]` scalar, and that each row walked the whole of A (megabytes) through the shared
   cache. The measurement now works in tiles of 32 rows by 256 columns that fit the cache together with
   their strip of A, with the two inner loops written in SSE2 (the x64 baseline: the same IEEE operations
   as the scalar loop, so the same bits everywhere). `--rows all`: 131 s -> 35 s on the same busy machine.
   The eight cases still match the reference, now to 3.5e-15.

The machine was at about 90% CPU load from other sessions for most of this work, so all timings here are
pessimistic.

## 7. Damaged files

`tests/fuzz_headers.py` takes the small files the selftest writes, damages them (truncation at a random
length, flipped header bytes, huge length fields, runs of zeros) and runs `info`, `diff` and `gate` on
each:

```
$ python -B tests/fuzz_headers.py 600
600 damaged files, exit codes seen: {0: 272, 1: 159, 2: 971}
FUZZ: no crash, no hang, every answer is JSON
```

## 8. The acceptance runs (final build)

Everything in this section is cut by a script from `docs/acceptance-2026-11-26.txt`, the unedited output of
`bash tests/acceptance.sh` on the final build, so that no number here was typed by hand. Each
command is shown as it was run; `[exit N, T s]` is the process exit code and wall time. The machine was
busy with other sessions throughout (about 90% CPU load).

### The five results of the brief's section 3

```
=== section 3, result 1 (oracle case 1): the shipped file, the trained adapter, the full-precision base

$ assay census --base $ASSAY_BASE_HF --adapter $ASSAY_ADAPTER --merged $ASSAY_SHIPPED
base     $ASSAY_BASE_HF  (safetensors)
adapter  $ASSAY_ADAPTER  (PEFT safetensors)
merged   $ASSAY_SHIPPED  (GGUF)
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
receipt assay1:7846e622a286
  base     b9a4eb7e269fed6f83f046413693444f83581583ef7d10fcdd2123174295340b  $ASSAY_BASE_HF/model.safetensors-00001-of-00004.safetensors
  base     0c4acd8c22127b804e5d7d6bc2bdac6405cc8401815ac2fee378be101690c3be  $ASSAY_BASE_HF/model.safetensors-00002-of-00004.safetensors
  base     8a5f2d0c798f70b8dcad8ddfc99ace2d00f70069a6453e99fb4e1323818bc381  $ASSAY_BASE_HF/model.safetensors-00003-of-00004.safetensors
  base     cabedc57e4d0e1027b3f4aa1179ff069e07ff9aa639131f917047100959fdaed  $ASSAY_BASE_HF/model.safetensors-00004-of-00004.safetensors
  base     26d3539b516be613f39563617cb9d33b3f83d401298125be392c80cefb8f7fe5  $ASSAY_BASE_HF/model.safetensors.index.json
  adapter  3e6a9a7ab841375ca86da39e8114d7f14568240146e3b5ad30a7d87fbeb7951c  $ASSAY_ADAPTER/adapter_model.safetensors
  config   b1d5709a37a8194b4f3e541433611f516fa1efbb97eb0fd62c33db17e144889d  $ASSAY_ADAPTER/adapter_config.json
  merged   36511b8a4c21fd554dd49b5c102b6bbe9b1f8c578a4fbc19390525c822fe3b07  $ASSAY_SHIPPED
  result   853389d2a6e00b8926a571e77e04ce5efd487284c0290457cb7c6f54351dd9c3
128 matrices in 5.7 s on 8 threads, peak memory 138.5 MB
[exit 0, 6.3 s]

=== section 3, result 2: the complete file, the trained adapter, the full-precision base

$ assay census --base $ASSAY_BASE_HF --adapter $ASSAY_ADAPTER --merged $ASSAY_SWEEP/merged/Qwen3.5-9B-emit-v11-complete128-Q5_K_M.gguf
base     $ASSAY_BASE_HF  (safetensors)
adapter  $ASSAY_ADAPTER  (PEFT safetensors)
merged   $ASSAY_SWEEP/merged/Qwen3.5-9B-emit-v11-complete128-Q5_K_M.gguf  (GGUF)
128 matrices; scale as trained: 2 (alpha 64 / r 32); tolerance 0.03 on c / scale; rows 256 (first 128, last 128) of each matrix
kind                 n  merged  absent  other     c min  c median    c max
mlp.down_proj       32      32       0      0    +1.985    +1.998   +2.005
mlp.gate_proj       32      32       0      0    +1.990    +1.998   +2.010
mlp.up_proj         32      32       0      0    +1.987    +1.997   +2.002
self_attn.k_proj     8       8       0      0    +1.987    +1.998   +2.002
self_attn.o_proj     8       8       0      0    +1.990    +2.002   +2.016
self_attn.q_proj     8       8       0      0    +1.988    +1.995   +2.002
self_attn.v_proj     8       8       0      0    +1.993    +1.997   +2.000
total              128     128       0      0
c of the merged: 1.985 to 2.016;  c of the absent: none
receipt assay1:e684d205583b
  base     b9a4eb7e269fed6f83f046413693444f83581583ef7d10fcdd2123174295340b  $ASSAY_BASE_HF/model.safetensors-00001-of-00004.safetensors
  base     0c4acd8c22127b804e5d7d6bc2bdac6405cc8401815ac2fee378be101690c3be  $ASSAY_BASE_HF/model.safetensors-00002-of-00004.safetensors
  base     8a5f2d0c798f70b8dcad8ddfc99ace2d00f70069a6453e99fb4e1323818bc381  $ASSAY_BASE_HF/model.safetensors-00003-of-00004.safetensors
  base     cabedc57e4d0e1027b3f4aa1179ff069e07ff9aa639131f917047100959fdaed  $ASSAY_BASE_HF/model.safetensors-00004-of-00004.safetensors
  base     26d3539b516be613f39563617cb9d33b3f83d401298125be392c80cefb8f7fe5  $ASSAY_BASE_HF/model.safetensors.index.json
  adapter  3e6a9a7ab841375ca86da39e8114d7f14568240146e3b5ad30a7d87fbeb7951c  $ASSAY_ADAPTER/adapter_model.safetensors
  config   b1d5709a37a8194b4f3e541433611f516fa1efbb97eb0fd62c33db17e144889d  $ASSAY_ADAPTER/adapter_config.json
  merged   40f9bcf0759dcd8176f7f1bea7efc4e4be10ffdc63ee317fa4733d93781cf52c  $ASSAY_SWEEP/merged/Qwen3.5-9B-emit-v11-complete128-Q5_K_M.gguf
  result   cd6565b33ac1f0e0e37574a6393b1a56619e0a53bee905fe2a1ad9a606f1e300
128 matrices in 4.4 s on 8 threads, peak memory 147.1 MB
[exit 0, 4.8 s]

=== section 3, result 3: gate

$ assay gate --base $ASSAY_BASE_HF --adapter $ASSAY_ADAPTER --merged $ASSAY_SWEEP/merged/Qwen3.5-9B-emit-v11-complete128-Q5_K_M.gguf --require 128   (last 2 lines)
128 matrices in 4.5 s on 8 threads, peak memory 147.4 MB
GATE PASS: 128 of 128 matrices merged at the adapter's scale, none other (required: 128)
[exit 0, 5.1 s]

$ assay gate --base $ASSAY_BASE_HF --adapter $ASSAY_ADAPTER --merged $ASSAY_SHIPPED --require 128   (last 2 lines)
128 matrices in 4.3 s on 8 threads, peak memory 143.5 MB
GATE FAIL: 51 merged, 77 absent, 0 other, of 128 matrices (required: 128 merged, 0 other)
[exit 1, 4.8 s]

$ assay gate --base $ASSAY_BASE_HF --adapter $ASSAY_ADAPTER --merged $ASSAY_SWEEP/merged/Qwen3.5-9B-emit-v11-complete128-Q5_K_M.gguf   (last 2 lines)
128 matrices in 4.5 s on 8 threads, peak memory 149.1 MB
GATE PASS: 128 of 128 matrices merged at the adapter's scale, none other (required: 128)
[exit 0, 5.0 s]

$ assay gate --base $ASSAY_BASE_HF --adapter $ASSAY_ADAPTER --merged $ASSAY_SHIPPED   (last 2 lines)
128 matrices in 4.9 s on 8 threads, peak memory 146.7 MB
GATE FAIL: 51 merged, 77 absent, 0 other, of 128 matrices (required: 128 merged, 0 other)
[exit 1, 5.4 s]

$ assay gate --base $ASSAY_BASE_HF --adapter $ASSAY_SWEEP/adapters/as_shipped_51_r32 --merged $ASSAY_SHIPPED   (last 2 lines)
51 matrices in 2.5 s on 8 threads, peak memory 86.8 MB
GATE PASS: 51 of 51 matrices merged at the adapter's scale, none other (required: 51)
[exit 0, 2.9 s]

=== section 3, result 4: diff of the shipped and the complete file

$ assay diff $ASSAY_SHIPPED $ASSAY_SWEEP/merged/Qwen3.5-9B-emit-v11-complete128-Q5_K_M.gguf   (last 8 lines)
  blk.31.ffn_gate.weight     Q5_K  [12288, 4096]  rel 0.06532    max 0.1694
  blk.31.ffn_up.weight       Q5_K  [12288, 4096]  rel 0.05294    max 0.1212
receipt assay1:f60592361048
  a        36511b8a4c21fd554dd49b5c102b6bbe9b1f8c578a4fbc19390525c822fe3b07  $ASSAY_SHIPPED
  b        40f9bcf0759dcd8176f7f1bea7efc4e4be10ffdc63ee317fa4733d93781cf52c  $ASSAY_SWEEP/merged/Qwen3.5-9B-emit-v11-complete128-Q5_K_M.gguf
  result   7b9e0d945847843868c4d5c2190178c756d3fdf93054d0a11b46c39b74035d3c
442 tensors compared in 9.6 s on 8 threads, peak memory 369.9 MB
DIFFERENT: not every tensor is byte-identical
[exit 1, 10.1 s]
A  $ASSAY_SHIPPED  (GGUF, 442 tensors)
B  $ASSAY_SWEEP/merged/Qwen3.5-9B-emit-v11-complete128-Q5_K_M.gguf  (GGUF, 442 tensors)
in both 442: 365 byte-identical, 77 different bytes, 0 type differs, 0 shape differs; only in A 0; only in B 0
$ assay diff SHIPPED COMPLETE --names different | sort > diff_different.txt        (77 names)
$ assay census ... --merged SHIPPED --names absent | sort > census_absent.txt      (77 names)
cmp: the two lists are identical

=== section 3, result 5 (oracle case 8): the stock base-model GGUF as --merged

$ assay census --base $ASSAY_BASE_HF --adapter $ASSAY_ADAPTER --merged $ASSAY_STOCK
base     $ASSAY_BASE_HF  (safetensors)
adapter  $ASSAY_ADAPTER  (PEFT safetensors)
merged   $ASSAY_STOCK  (GGUF)
128 matrices; scale as trained: 2 (alpha 64 / r 32); tolerance 0.03 on c / scale; rows 256 (first 128, last 128) of each matrix
kind                 n  merged  absent  other     c min  c median    c max
mlp.down_proj       32       0      32      0    -0.006    +0.001   +0.004
mlp.gate_proj       32       0      32      0    -0.009    -0.000   +0.005
mlp.up_proj         32       0      32      0    -0.009    +0.001   +0.011
self_attn.k_proj     8       0       8      0    -0.009    -0.002   +0.011
self_attn.o_proj     8       0       8      0    -0.014    +0.006   +0.026
self_attn.q_proj     8       0       8      0    -0.013    -0.003   +0.007
self_attn.v_proj     8       0       8      0    -0.012    -0.001   +0.004
total              128       0     128      0
c of the merged: none;  c of the absent: -0.014 to +0.026
receipt assay1:c071d0efa862
  base     b9a4eb7e269fed6f83f046413693444f83581583ef7d10fcdd2123174295340b  $ASSAY_BASE_HF/model.safetensors-00001-of-00004.safetensors
  base     0c4acd8c22127b804e5d7d6bc2bdac6405cc8401815ac2fee378be101690c3be  $ASSAY_BASE_HF/model.safetensors-00002-of-00004.safetensors
  base     8a5f2d0c798f70b8dcad8ddfc99ace2d00f70069a6453e99fb4e1323818bc381  $ASSAY_BASE_HF/model.safetensors-00003-of-00004.safetensors
  base     cabedc57e4d0e1027b3f4aa1179ff069e07ff9aa639131f917047100959fdaed  $ASSAY_BASE_HF/model.safetensors-00004-of-00004.safetensors
  base     26d3539b516be613f39563617cb9d33b3f83d401298125be392c80cefb8f7fe5  $ASSAY_BASE_HF/model.safetensors.index.json
  adapter  3e6a9a7ab841375ca86da39e8114d7f14568240146e3b5ad30a7d87fbeb7951c  $ASSAY_ADAPTER/adapter_model.safetensors
  config   b1d5709a37a8194b4f3e541433611f516fa1efbb97eb0fd62c33db17e144889d  $ASSAY_ADAPTER/adapter_config.json
  merged   b42e9b51fc9b364308305a50e60752973ab30f4021aedabfba78ab1e9b9d083b  $ASSAY_STOCK
  result   144fa5e74edd0fccb61c29de64d257cf975b42425a701a6813c14aff6ba392cd
128 matrices in 4.7 s on 8 threads, peak memory 143.0 MB
[exit 0, 5.1 s]
```

### Oracle cases 2 to 7 (case 1 and case 8 are results 1 and 5 above)

```
=== oracle cases 2 to 7
--- case 2: shipped, trained adapter, the stock GGUF as base

$ assay census --base $ASSAY_STOCK --adapter $ASSAY_ADAPTER --merged $ASSAY_SHIPPED
base     $ASSAY_STOCK  (GGUF, dequantised)
adapter  $ASSAY_ADAPTER  (PEFT safetensors)
merged   $ASSAY_SHIPPED  (GGUF)
128 matrices; scale as trained: 2 (alpha 64 / r 32); tolerance 0.03 on c / scale; rows 256 (first 128, last 128) of each matrix
kind                 n  merged  absent  other     c min  c median    c max
mlp.down_proj       32      19      13      0    -0.004    +1.991   +2.003
mlp.gate_proj       32      16      16      0    -0.006    +0.998   +2.008
mlp.up_proj         32      16      16      0    -0.011    +0.998   +2.005
self_attn.k_proj     8       0       8      0    -0.018    -0.007   +0.005
self_attn.o_proj     8       0       8      0    -0.012    -0.001   +0.019
self_attn.q_proj     8       0       8      0    -0.006    -0.002   +0.010
self_attn.v_proj     8       0       8      0    -0.006    +0.001   +0.008
total              128      51      77      0
c of the merged: 1.983 to 2.008;  c of the absent: -0.018 to +0.019
receipt assay1:42580b5b3ff8
  base     b42e9b51fc9b364308305a50e60752973ab30f4021aedabfba78ab1e9b9d083b  $ASSAY_STOCK
  adapter  3e6a9a7ab841375ca86da39e8114d7f14568240146e3b5ad30a7d87fbeb7951c  $ASSAY_ADAPTER/adapter_model.safetensors
  config   b1d5709a37a8194b4f3e541433611f516fa1efbb97eb0fd62c33db17e144889d  $ASSAY_ADAPTER/adapter_config.json
  merged   36511b8a4c21fd554dd49b5c102b6bbe9b1f8c578a4fbc19390525c822fe3b07  $ASSAY_SHIPPED
  result   fbc91ea0aeac68f25fb49046661b84b3e39c07d848bfb25a8698ed153e7d390b
128 matrices in 1.3 s on 8 threads, peak memory 151.0 MB
[exit 0, 1.7 s]
--- case 3: complete, trained adapter, the stock GGUF as base

$ assay census --base $ASSAY_STOCK --adapter $ASSAY_ADAPTER --merged $ASSAY_SWEEP/merged/Qwen3.5-9B-emit-v11-complete128-Q5_K_M.gguf
base     $ASSAY_STOCK  (GGUF, dequantised)
adapter  $ASSAY_ADAPTER  (PEFT safetensors)
merged   $ASSAY_SWEEP/merged/Qwen3.5-9B-emit-v11-complete128-Q5_K_M.gguf  (GGUF)
128 matrices; scale as trained: 2 (alpha 64 / r 32); tolerance 0.03 on c / scale; rows 256 (first 128, last 128) of each matrix
kind                 n  merged  absent  other     c min  c median    c max
mlp.down_proj       32      32       0      0    +1.983    +1.997   +2.006
mlp.gate_proj       32      32       0      0    +1.989    +1.998   +2.012
mlp.up_proj         32      32       0      0    +1.987    +1.995   +2.006
self_attn.k_proj     8       8       0      0    +1.976    +2.000   +2.011
self_attn.o_proj     8       8       0      0    +1.987    +1.993   +2.023
self_attn.q_proj     8       8       0      0    +1.988    +1.999   +2.009
self_attn.v_proj     8       8       0      0    +1.994    +1.998   +2.007
total              128     128       0      0
c of the merged: 1.976 to 2.023;  c of the absent: none
receipt assay1:d2d0bc3002d5
  base     b42e9b51fc9b364308305a50e60752973ab30f4021aedabfba78ab1e9b9d083b  $ASSAY_STOCK
  adapter  3e6a9a7ab841375ca86da39e8114d7f14568240146e3b5ad30a7d87fbeb7951c  $ASSAY_ADAPTER/adapter_model.safetensors
  config   b1d5709a37a8194b4f3e541433611f516fa1efbb97eb0fd62c33db17e144889d  $ASSAY_ADAPTER/adapter_config.json
  merged   40f9bcf0759dcd8176f7f1bea7efc4e4be10ffdc63ee317fa4733d93781cf52c  $ASSAY_SWEEP/merged/Qwen3.5-9B-emit-v11-complete128-Q5_K_M.gguf
  result   7852892b93a9472f4cfedf096dee94dedb881380884b14b6d558464458b95a55
128 matrices in 2.3 s on 8 threads, peak memory 152.5 MB
[exit 0, 3.4 s]
--- case 4: shipped against the rank-4 cut (alpha 4, r 4: scale 1)

$ assay census --base $ASSAY_BASE_HF --adapter $ASSAY_SWEEP/adapters/svd_r4 --merged $ASSAY_SHIPPED
base     $ASSAY_BASE_HF  (safetensors)
adapter  $ASSAY_SWEEP/adapters/svd_r4  (PEFT safetensors)
merged   $ASSAY_SHIPPED  (GGUF)
128 matrices; scale as trained: 1 (alpha 4 / r 4); tolerance 0.03 on c / scale; rows 256 (first 128, last 128) of each matrix
kind                 n  merged  absent  other     c min  c median    c max
mlp.down_proj       32      19      13      0    -0.004    +0.996   +1.003
mlp.gate_proj       32      16      16      0    -0.003    +0.497   +1.003
mlp.up_proj         32      16      16      0    -0.004    +0.498   +1.001
self_attn.k_proj     8       0       8      0    -0.009    -0.002   -0.000
self_attn.o_proj     8       0       8      0    -0.007    +0.003   +0.009
self_attn.q_proj     8       0       8      0    -0.008    -0.001   +0.003
self_attn.v_proj     8       0       8      0    -0.003    -0.000   +0.001
total              128      51      77      0
c of the merged: 0.990 to 1.003;  c of the absent: -0.009 to +0.009
receipt assay1:89d08c580956
  base     b9a4eb7e269fed6f83f046413693444f83581583ef7d10fcdd2123174295340b  $ASSAY_BASE_HF/model.safetensors-00001-of-00004.safetensors
  base     0c4acd8c22127b804e5d7d6bc2bdac6405cc8401815ac2fee378be101690c3be  $ASSAY_BASE_HF/model.safetensors-00002-of-00004.safetensors
  base     8a5f2d0c798f70b8dcad8ddfc99ace2d00f70069a6453e99fb4e1323818bc381  $ASSAY_BASE_HF/model.safetensors-00003-of-00004.safetensors
  base     cabedc57e4d0e1027b3f4aa1179ff069e07ff9aa639131f917047100959fdaed  $ASSAY_BASE_HF/model.safetensors-00004-of-00004.safetensors
  base     26d3539b516be613f39563617cb9d33b3f83d401298125be392c80cefb8f7fe5  $ASSAY_BASE_HF/model.safetensors.index.json
  adapter  8564450be1721a9c0b1790c603de41f0bcb9f4d0e719a6b865cd0f2b25fe9328  $ASSAY_SWEEP/adapters/svd_r4/adapter_model.safetensors
  config   5a63fe47b9077f4c5059a3f163574957e0162d6461d21b0a697cc7ed2139e0df  $ASSAY_SWEEP/adapters/svd_r4/adapter_config.json
  merged   36511b8a4c21fd554dd49b5c102b6bbe9b1f8c578a4fbc19390525c822fe3b07  $ASSAY_SHIPPED
  result   377a80182ece021fa2c2f1749863bfbcf2582e6906d9c6c5c4b2ed7df5995f3e
128 matrices in 10.0 s on 8 threads, peak memory 44.9 MB
[exit 0, 11.1 s]
--- case 5: shipped against the sham adapter

$ assay census --base $ASSAY_BASE_HF --adapter $ASSAY_SWEEP/adapters/sham_r4 --merged $ASSAY_SHIPPED
base     $ASSAY_BASE_HF  (safetensors)
adapter  $ASSAY_SWEEP/adapters/sham_r4  (PEFT safetensors)
merged   $ASSAY_SHIPPED  (GGUF)
128 matrices; scale as trained: 1 (alpha 4 / r 4); tolerance 0.03 on c / scale; rows 256 (first 128, last 128) of each matrix
kind                 n  merged  absent  other     c min  c median    c max
mlp.down_proj       32       0      32      0    -0.003    +0.000   +0.003
mlp.gate_proj       32       0      32      0    -0.007    -0.000   +0.003
mlp.up_proj         32       0      32      0    -0.009    -0.000   +0.004
self_attn.k_proj     8       0       8      0    -0.003    -0.000   +0.002
self_attn.o_proj     8       0       8      0    -0.005    +0.002   +0.006
self_attn.q_proj     8       0       8      0    -0.005    -0.001   +0.001
self_attn.v_proj     8       0       8      0    -0.005    +0.000   +0.005
total              128       0     128      0
c of the merged: none;  c of the absent: -0.009 to +0.006
receipt assay1:e1349624de9a
  base     b9a4eb7e269fed6f83f046413693444f83581583ef7d10fcdd2123174295340b  $ASSAY_BASE_HF/model.safetensors-00001-of-00004.safetensors
  base     0c4acd8c22127b804e5d7d6bc2bdac6405cc8401815ac2fee378be101690c3be  $ASSAY_BASE_HF/model.safetensors-00002-of-00004.safetensors
  base     8a5f2d0c798f70b8dcad8ddfc99ace2d00f70069a6453e99fb4e1323818bc381  $ASSAY_BASE_HF/model.safetensors-00003-of-00004.safetensors
  base     cabedc57e4d0e1027b3f4aa1179ff069e07ff9aa639131f917047100959fdaed  $ASSAY_BASE_HF/model.safetensors-00004-of-00004.safetensors
  base     26d3539b516be613f39563617cb9d33b3f83d401298125be392c80cefb8f7fe5  $ASSAY_BASE_HF/model.safetensors.index.json
  adapter  8564450be1721a9c0b1790c603de41f0bcb9f4d0e719a6b865cd0f2b25fe9328  $ASSAY_SWEEP/adapters/sham_r4/adapter_model.safetensors
  config   5a63fe47b9077f4c5059a3f163574957e0162d6461d21b0a697cc7ed2139e0df  $ASSAY_SWEEP/adapters/sham_r4/adapter_config.json
  merged   36511b8a4c21fd554dd49b5c102b6bbe9b1f8c578a4fbc19390525c822fe3b07  $ASSAY_SHIPPED
  result   61408d222530b188c297a5fa4498bc37afab0d2830c5a56fb7cda1bb0545a6cb
128 matrices in 4.7 s on 8 threads, peak memory 46.5 MB
[exit 0, 5.3 s]
--- case 6: shipped against the 51-matrix adapter

$ assay census --base $ASSAY_BASE_HF --adapter $ASSAY_SWEEP/adapters/as_shipped_51_r32 --merged $ASSAY_SHIPPED
base     $ASSAY_BASE_HF  (safetensors)
adapter  $ASSAY_SWEEP/adapters/as_shipped_51_r32  (PEFT safetensors)
merged   $ASSAY_SHIPPED  (GGUF)
51 matrices; scale as trained: 2 (alpha 64 / r 32); tolerance 0.03 on c / scale; rows 256 (first 128, last 128) of each matrix
kind              n  merged  absent  other     c min  c median    c max
mlp.down_proj    19      19       0      0    +1.985    +1.998   +2.002
mlp.gate_proj    16      16       0      0    +1.990    +1.998   +2.003
mlp.up_proj      16      16       0      0    +1.987    +1.997   +2.000
total            51      51       0      0
c of the merged: 1.985 to 2.003;  c of the absent: none
receipt assay1:2b5b6bbcf834
  base     b9a4eb7e269fed6f83f046413693444f83581583ef7d10fcdd2123174295340b  $ASSAY_BASE_HF/model.safetensors-00001-of-00004.safetensors
  base     0c4acd8c22127b804e5d7d6bc2bdac6405cc8401815ac2fee378be101690c3be  $ASSAY_BASE_HF/model.safetensors-00002-of-00004.safetensors
  base     8a5f2d0c798f70b8dcad8ddfc99ace2d00f70069a6453e99fb4e1323818bc381  $ASSAY_BASE_HF/model.safetensors-00003-of-00004.safetensors
  base     cabedc57e4d0e1027b3f4aa1179ff069e07ff9aa639131f917047100959fdaed  $ASSAY_BASE_HF/model.safetensors-00004-of-00004.safetensors
  base     26d3539b516be613f39563617cb9d33b3f83d401298125be392c80cefb8f7fe5  $ASSAY_BASE_HF/model.safetensors.index.json
  adapter  0ebb69804c73660c3400cce98baac86f4385bba25e1965efd40549825b4025eb  $ASSAY_SWEEP/adapters/as_shipped_51_r32/adapter_model.safetensors
  config   b1d5709a37a8194b4f3e541433611f516fa1efbb97eb0fd62c33db17e144889d  $ASSAY_SWEEP/adapters/as_shipped_51_r32/adapter_config.json
  merged   36511b8a4c21fd554dd49b5c102b6bbe9b1f8c578a4fbc19390525c822fe3b07  $ASSAY_SHIPPED
  result   28e122fcf52ef1a61a7a31f19cf0197168bff6b08ef1618351ae42a22df9a60e
51 matrices in 2.5 s on 8 threads, peak memory 90.1 MB
[exit 0, 2.8 s]
--- case 7: shipped against the 77-matrix adapter

$ assay census --base $ASSAY_BASE_HF --adapter $ASSAY_SWEEP/adapters/missing_77_r32 --merged $ASSAY_SHIPPED
base     $ASSAY_BASE_HF  (safetensors)
adapter  $ASSAY_SWEEP/adapters/missing_77_r32  (PEFT safetensors)
merged   $ASSAY_SHIPPED  (GGUF)
77 matrices; scale as trained: 2 (alpha 64 / r 32); tolerance 0.03 on c / scale; rows 256 (first 128, last 128) of each matrix
kind                 n  merged  absent  other     c min  c median    c max
mlp.down_proj       13       0      13      0    -0.007    -0.002   +0.003
mlp.gate_proj       16       0      16      0    -0.006    -0.000   +0.008
mlp.up_proj         16       0      16      0    -0.006    +0.001   +0.014
self_attn.k_proj     8       0       8      0    -0.011    -0.006   -0.001
self_attn.o_proj     8       0       8      0    -0.008    +0.007   +0.014
self_attn.q_proj     8       0       8      0    -0.016    -0.002   +0.004
self_attn.v_proj     8       0       8      0    -0.007    -0.001   +0.004
total               77       0      77      0
c of the merged: none;  c of the absent: -0.016 to +0.014
receipt assay1:4cdee0421418
  base     b9a4eb7e269fed6f83f046413693444f83581583ef7d10fcdd2123174295340b  $ASSAY_BASE_HF/model.safetensors-00001-of-00004.safetensors
  base     0c4acd8c22127b804e5d7d6bc2bdac6405cc8401815ac2fee378be101690c3be  $ASSAY_BASE_HF/model.safetensors-00002-of-00004.safetensors
  base     8a5f2d0c798f70b8dcad8ddfc99ace2d00f70069a6453e99fb4e1323818bc381  $ASSAY_BASE_HF/model.safetensors-00003-of-00004.safetensors
  base     cabedc57e4d0e1027b3f4aa1179ff069e07ff9aa639131f917047100959fdaed  $ASSAY_BASE_HF/model.safetensors-00004-of-00004.safetensors
  base     26d3539b516be613f39563617cb9d33b3f83d401298125be392c80cefb8f7fe5  $ASSAY_BASE_HF/model.safetensors.index.json
  adapter  7c7e15eed9a422a334d0d5f764f55fa023852c55215a1c40e9316d9efbf409d6  $ASSAY_SWEEP/adapters/missing_77_r32/adapter_model.safetensors
  config   b1d5709a37a8194b4f3e541433611f516fa1efbb97eb0fd62c33db17e144889d  $ASSAY_SWEEP/adapters/missing_77_r32/adapter_config.json
  merged   36511b8a4c21fd554dd49b5c102b6bbe9b1f8c578a4fbc19390525c822fe3b07  $ASSAY_SHIPPED
  result   7e9eda87d192de0d3495ed3dda94f731918f53d83f725644e26c58b7ee37e141
77 matrices in 2.5 s on 8 threads, peak memory 87.7 MB
[exit 0, 3.0 s]
```

### Three GGUF files, the stock-against-shipped diff, tensor counts, every row, the file hash, the selftest

```
=== three GGUF files, no name mapping (stock GGUF base, run-time GGUF adapter, merged GGUF)

$ assay census --base $ASSAY_STOCK --adapter $ASSAY_SWEEP/gguf/full_r32.gguf --merged $ASSAY_SHIPPED
base     $ASSAY_STOCK  (GGUF, dequantised)
adapter  $ASSAY_SWEEP/gguf/full_r32.gguf  (GGUF run-time adapter)
merged   $ASSAY_SHIPPED  (GGUF)
128 matrices; scale as trained: 2 (alpha 64 / r 32); tolerance 0.03 on c / scale; rows 256 (first 128, last 128) of each matrix
kind            n  merged  absent  other     c min  c median    c max
ffn_down       32      19      13      0    -0.004    +1.991   +2.003
ffn_gate       32      16      16      0    -0.006    +0.998   +2.008
ffn_up         32      16      16      0    -0.011    +0.998   +2.005
attn_k          8       0       8      0    -0.018    -0.007   +0.005
attn_output     8       0       8      0    -0.012    -0.001   +0.019
attn_q          8       0       8      0    -0.006    -0.002   +0.010
attn_v          8       0       8      0    -0.006    +0.001   +0.008
total         128      51      77      0
c of the merged: 1.983 to 2.008;  c of the absent: -0.018 to +0.019
receipt assay1:1675512f6483
  base     b42e9b51fc9b364308305a50e60752973ab30f4021aedabfba78ab1e9b9d083b  $ASSAY_STOCK
  adapter  96c909bb4e186bfa21757bec39376fcaa88a2460b916e715b452b07df54475e5  $ASSAY_SWEEP/gguf/full_r32.gguf
  merged   36511b8a4c21fd554dd49b5c102b6bbe9b1f8c578a4fbc19390525c822fe3b07  $ASSAY_SHIPPED
  result   2e0f4cf1403d716b4f9c7f6cf9a7722663e17bc3a6f4639af38097977e2ccf8b
128 matrices in 1.6 s on 8 threads, peak memory 150.8 MB
[exit 0, 2.0 s]

$ assay census --base $ASSAY_STOCK --adapter $ASSAY_SWEEP/gguf/svd_r4.gguf --merged $ASSAY_SHIPPED   (last 12 lines)
attn_k          8       0       8      0    -0.011    -0.001   +0.003
attn_output     8       0       8      0    -0.006    -0.002   +0.008
attn_q          8       0       8      0    -0.003    -0.000   +0.005
attn_v          8       0       8      0    -0.003    -0.000   +0.003
total         128      51      77      0
c of the merged: 0.989 to 1.006;  c of the absent: -0.011 to +0.008
receipt assay1:954420a4c952
  base     b42e9b51fc9b364308305a50e60752973ab30f4021aedabfba78ab1e9b9d083b  $ASSAY_STOCK
  adapter  8dc16536244ed4f051bd0b08699067689027aedf75de3801898c7bf182d66d3a  $ASSAY_SWEEP/gguf/svd_r4.gguf
  merged   36511b8a4c21fd554dd49b5c102b6bbe9b1f8c578a4fbc19390525c822fe3b07  $ASSAY_SHIPPED
  result   cfd76673d8812c68631980644fc2951ab3b0125da4cc40a57074511c98fc5fc2
128 matrices in 0.6 s on 8 threads, peak memory 57.9 MB
[exit 0, 0.9 s]

$ assay gate --base $ASSAY_STOCK --adapter $ASSAY_SWEEP/gguf/as_shipped_51_r32.gguf --merged $ASSAY_SHIPPED   (last 2 lines)
51 matrices in 0.9 s on 8 threads, peak memory 96.1 MB
GATE PASS: 51 of 51 matrices merged at the adapter's scale, none other (required: 51)
[exit 0, 1.2 s]

$ assay gate --base $ASSAY_STOCK --adapter $ASSAY_SWEEP/gguf/full_r32.gguf --merged $ASSAY_SWEEP/merged/Qwen3.5-9B-emit-v11-complete128-Q5_K_M.gguf   (last 2 lines)
128 matrices in 1.5 s on 8 threads, peak memory 150.3 MB
GATE PASS: 128 of 128 matrices merged at the adapter's scale, none other (required: 128)
[exit 0, 2.0 s]

=== diff of the stock file and the shipped file (addendum: 427 against 442 tensors, 87 type differs)

$ assay diff $ASSAY_STOCK $ASSAY_SHIPPED --bytes   (last 6 lines)
receipt assay1:dffe0135a662
  a        b42e9b51fc9b364308305a50e60752973ab30f4021aedabfba78ab1e9b9d083b  $ASSAY_STOCK
  b        36511b8a4c21fd554dd49b5c102b6bbe9b1f8c578a4fbc19390525c822fe3b07  $ASSAY_SHIPPED
  result   dfb781bb4274e143a65e508ebb3d4c41734071188cff41c1efb57357de99aaf0
442 tensors compared in 3.8 s on 8 threads, peak memory 150.8 MB
DIFFERENT: not every tensor is byte-identical
[exit 1, 4.2 s]
A  $ASSAY_STOCK  (GGUF, 427 tensors)
B  $ASSAY_SHIPPED  (GGUF, 442 tensors)
in both 427: 161 byte-identical, 179 different bytes, 87 type differs, 0 shape differs; only in A 0; only in B 15

=== acceptance test 4: info lists the tensor counts the reference scripts report
$ assay info $ASSAY_SHIPPED --summary | grep ^tensors
tensors   442, 6,631,575,552 bytes of tensor data: Q5_K 223, F32 184, Q6_K 35
$ assay info $ASSAY_SWEEP/merged/Qwen3.5-9B-emit-v11-complete128-Q5_K_M.gguf --summary | grep ^tensors
tensors   442, 6,631,575,552 bytes of tensor data: Q5_K 223, F32 184, Q6_K 35
$ assay info $ASSAY_STOCK --summary | grep ^tensors
tensors   427, 6,566,873,088 bytes of tensor data: F32 177, Q5_K 132, Q6_K 70, Q8_0 48
$ assay info $ASSAY_ADAPTER --summary | grep ^tensors
tensors   256, 232,783,872 bytes of tensor data: F32 256
$ assay info $ASSAY_BASE_HF --summary | grep ^tensors
tensors   775, 19,306,216,416 bytes of tensor data: BF16 727, F32 48
$ assay info $ASSAY_SWEEP/gguf/full_r32.gguf --summary | grep ^tensors
tensors   256, 232,783,872 bytes of tensor data: F32 256

=== every row instead of a sample (shipped file, three local GGUF files)

$ assay census --base $ASSAY_STOCK --adapter $ASSAY_SWEEP/gguf/full_r32.gguf --merged $ASSAY_SHIPPED --rows all   (last 14 lines)
ffn_gate       32      16      16      0    -0.001    +0.999   +2.000
ffn_up         32      16      16      0    -0.002    +0.999   +1.999
attn_k          8       0       8      0    -0.004    -0.001   +0.004
attn_output     8       0       8      0    -0.002    -0.000   +0.002
attn_q          8       0       8      0    -0.001    +0.000   +0.002
attn_v          8       0       8      0    -0.006    -0.001   +0.004
total         128      51      77      0
c of the merged: 1.987 to 2.000;  c of the absent: -0.006 to +0.004
receipt assay1:a419429f78e3
  base     b42e9b51fc9b364308305a50e60752973ab30f4021aedabfba78ab1e9b9d083b  $ASSAY_STOCK
  adapter  96c909bb4e186bfa21757bec39376fcaa88a2460b916e715b452b07df54475e5  $ASSAY_SWEEP/gguf/full_r32.gguf
  merged   36511b8a4c21fd554dd49b5c102b6bbe9b1f8c578a4fbc19390525c822fe3b07  $ASSAY_SHIPPED
  result   5e817709e5af1d2a067afe0174f02ef40829457f4362f1b237d9acf1bd146db9
128 matrices in 36.0 s on 8 threads, peak memory 300.2 MB
[exit 0, 36.5 s]

=== the whole-file hash of the shipped file (the finding gives a30fe570...0d43)
sha256    a30fe570989f43ac641e75d93ffa259cc87b38383e6b8a79d105323d7b770d43
read in 39.1 s on 1 thread, peak memory 69.1 MB

=== selftest
SELFTEST: ALL PASS (112 checks, 2.1 s)
```

After that run, on the same build:

```
$ python -B tests/oracle/compare_cases.py
case 1: MATCH  assay 51/77/0  reference 51/77/0  scale 2 vs 2.0  matrices 128 vs 128  max |c - c_ref| 3.55e-15  (6.1 s)
case 2: MATCH  assay 51/77/0  reference 51/77/0  scale 2 vs 2.0  matrices 128 vs 128  max |c - c_ref| 3.11e-15  (1.7 s)
case 3: MATCH  assay 128/0/0  reference 128/0/0  scale 2 vs 2.0  matrices 128 vs 128  max |c - c_ref| 3.11e-15  (1.7 s)
case 4: MATCH  assay 51/77/0  reference 51/77/0  scale 1 vs 1.0  matrices 128 vs 128  max |c - c_ref| 1.44e-15  (5.2 s)
case 5: MATCH  assay 0/128/0  reference 0/128/0  scale 1 vs 1.0  matrices 128 vs 128  max |c - c_ref| 2.26e-17  (5.0 s)
case 6: MATCH  assay 51/0/0  reference 51/0/0  scale 2 vs 2.0  matrices 51 vs 51  max |c - c_ref| 3.55e-15  (2.6 s)
case 7: MATCH  assay 0/77/0  reference 0/77/0  scale 2 vs 2.0  matrices 77 vs 77  max |c - c_ref| 4.60e-17  (2.8 s)
case 8: MATCH  assay 0/128/0  reference 0/128/0  scale 2 vs 2.0  matrices 128 vs 128  max |c - c_ref| 4.16e-17  (4.7 s)
ALL EIGHT MATCH
$ python -B tests/oracle/real_tensors.py      (last line)
45 tensors checked, 0 mismatches
$ python -B tests/mcp_check.py                (last line)
MCP CHECK: ok
```

`dumpbin /dependents assay.exe` lists `bcrypt.dll` and `KERNEL32.dll` and nothing else. The exe is
846,848 bytes.

Nothing outside `C:/assay` was written: Python was always run with `-B` (no `__pycache__` appeared in the
llama.cpp tree), `git status` in the study's repository is clean, and the model folders' timestamps are unchanged.

## 9. Decisions made after the first milestone

18. **The MCP tools leave the long lists out unless asked** (`tensors`, `identical`, `records`). A census
    with 128 records is about 40 KB of JSON; an agent wants the totals and the names of what is missing.
    The receipt always covers exactly the `result` that was returned.
19. **A pair whose update is zero everywhere is `other`.** It cannot be shown to be merged, so the gate
    fails loudly instead of passing something it could not measure. Noted in the README's limits.
20. **Tensors that are no LoRA factor at all are counted in full and named up to ten.** Pointing
    `--adapter` at a model file would otherwise print 775 lines. Matrices that cannot be mapped are always
    all named.
21. **SSE2 by hand in two loops** (`axpy`, `add_tile` in `census.cpp`). SSE2 is part of every x64
    processor, the operations are the same IEEE multiply and add as the plain loop, and a plain loop is
    kept beside them, so this is still portable C++ with the same results. No AVX: it would need run-time
    dispatch for a mode (`--rows all`) that already takes half a minute.
22. **The Python oracles are kept in `tests/`**, clearly marked as not part of the tool. They are the
    provenance of the digests in the selftest and the way to rerun the comparison with the reference.
23. **`tests/acceptance.sh` reads every row from local GGUF files, not from the WSL share.** The one run
    with the full-precision base in WSL and every row took 178 s (with the old kernel), nearly all of it
    reading 10 GB over the share. Not worth repeating on a shared machine.

## 10. Where this differs from the brief, what is not verified, what next

Differences from the brief (each also in the README):

- **Tolerance 0.03 is on c / scale** (decision 7), not on c. At scale 2 the window is twice as wide in c
  as a literal reading of the addendum (1.94 to 2.06 instead of 1.97 to 2.03). `--tol 0.015` gives the
  literal window at scale 2. The eight cases come out the same either way.
- **Exit code 2 for bad arguments** (decision 4), so that 1 means only "the check said no".
- **`/WX`**, objects in `tmp/obj`, and more decoders than asked for (decisions 1, 2, 17).
- **Additions:** `--names`, `info --tensor`, `info --summary`, `diff --bytes`, `--list`, `--scale`,
  `--threads`, the standard error, the fall-back to all rows, the numeric distance in `diff`, peak memory
  in every timing line.

Not verified:

- The `model.layers.N.` spelling of checkpoint names on a real model (synthetic files only).
- Q2_K, Q3_K, Q4_0, Q4_1, Q5_0, Q5_1 on a real file (2,048 synthetic blocks each, against both references).
- The MCP server with a real MCP client. It was driven through a pipe with both protocol styles
  (`tests/mcp_check.py`), modelled on abacus's server; registering it in Claude Code would change the
  owner's configuration, so that is left to the owner.
- `peek env` reading the `--about` card (peek's registry lives outside this folder).
- Speed on a quiet machine. Every timing here was taken at about 90% CPU load from other sessions.

Next, in the order I would do it:

1. Put `assay gate` at the end of the merge scripts (`build_complete.sh` and the Unsloth merge), on the
   merged checkpoint before conversion and on the GGUF after quantisation. That is the point of the tool
   and it needs the owner's repositories.
2. The read-only spectrum verb the addendum asks for (singular values, effective rank, share of the update
   by depth and kind). It needs a tested small SVD.
3. `diff` of metadata, and split GGUF files as one model.
4. Name maps for other architectures, or a `--map` file, with a real model of each to test on.
5. An AVX2 path for `--rows all`, and a spread row sample as an alternative to the two ends.

## Verified by the commissioning session, 2026-11-26 09:30

The builder was stopped by a usage limit while closing this devlog; its work was complete. The session
that wrote the brief then reran everything itself, on the same machine:

- `build.bat`: `OK: assay.exe` (the build uses `/WX`, so it has no warnings).
- `assay --selftest`: `SELFTEST: ALL PASS (112 checks, 0.5 s)`.
- `bash tests/acceptance.sh` (output kept in `tmp/out/acceptance_verify.txt`, not in git):
  - shipped v11 file: census `128  51  77  0`; `gate --require 128` exits 1 (`GATE FAIL: 51 merged,
    77 absent, 0 other`).
  - complete file: census `128  128  0  0`; `gate` exits 0 (`GATE PASS: 128 of 128`).
  - stock GGUF as the merged file: `128  0  128  0`.
  - `diff` shipped against complete: `in both 442: 365 byte-identical, 77 different bytes, 0 type
    differs`; the 77 names equal the census's 77 absent names (`cmp`: identical).
  - `diff` stock against shipped: `in both 427: 161 byte-identical, 179 different bytes, 87 type
    differs; only in B 15`.
  - the addendum's eight cases, including a GGUF base, run-time GGUF adapters, the rank-4 cut (51
    merged), the sham (0 of 128), the 51-matrix adapter (51 of 51, gate passes) and the 77-matrix
    adapter (0 of 77): all as the reference.
  - every census and gate took 0.3 to 2.8 seconds on the 256-row sample; `--rows all` about 9 seconds.

All acceptance tests in sections 3, 4 and 7a of the brief pass. Tagged `v0.1.0`.

## Independent check by the author of the reference scripts, 2026-11-26

The session that found the partial merge ran its own oracle against v0.1.0 and found no defect. Its
record: `$ASSAY_SWEEP/oracle/README.md`, section "assay 0.1.0 checked against this
oracle"; script and output in `oracle/assay_check/`.

- The eight oracle cases: all 1,024 matrix records get the same class from both tools, and c agrees
  to 3.6e-15 at worst.
- Eight further cases outside the acceptance set: the shipped file judged at the wrong scale (4 and 1)
  and with `use_rslora` (51 other, 77 absent, gate exit 1); the adapter with its top direction removed
  (51 merged at c 0.990 to 1.004); a partial adapter of 86 matrices on the complete file (86 of 86);
  1 thread against 8 (same result hash); `--rows all` against the sample (same classes); gate exit
  codes 0, 1 and 2; a model file given as the adapter (exit 2, with the reason).

