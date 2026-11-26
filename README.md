# assay - what a model file is actually made of

One self-contained C++20 executable for Windows. It lists and compares the tensors of safetensors
and GGUF model files, and for a base model, an adapter and a merged file it measures, matrix by
matrix, whether the adapter's update is really inside the merged file and at what scale.

**Why it exists.** A fine-tuned model shipped for three months with only 51 of its adapter's 128
trained matrices merged: the merge had crashed partway and nothing looked at the weights
afterwards. A hand-written Python census found it. assay is that check as one fast command with a
pass or fail exit code, so a merge script can refuse to ship a partial merge.

```
assay gate --base BASE --adapter ADAPTER --merged MERGED      exit 0 only if the whole adapter is merged
```

Single exe, about 0.8 MB, importing only `KERNEL32.dll` and `bcrypt.dll`. C++20 only,
operating-system APIs only (file mapping, CNG for SHA-256), no third-party libraries, static
runtime. It only reads: no verb writes or changes a model file.

## Use

```
assay info FILE                                        what is in this file
assay info FILE --summary                              the same without the list of tensors
assay info FILE --hash                                 add the sha256 of the whole file
assay info FILE --tensor NAME                          one tensor's fingerprint (bytes and values)
assay diff A B                                         tensor by tensor, with totals
assay census --base B --adapter A --merged M           where is the adapter's update, and at what scale
assay gate   --base B --adapter A --merged M           the census as pass or fail (exit code)
assay gate   ... --require N                           pass only if exactly N matrices are merged
assay --selftest                                       checks on synthetic files; needs no model
assay --about                                          a short card about the tool, as JSON
assay --mcp                                            MCP server on stdin/stdout
assay --help | --version
```

Every verb takes `--json` and then prints one JSON object on one line. Without it the output is
short plain ASCII text. Paths may use either slash.

What a path may be:

| argument | accepted |
|---|---|
| `FILE`, `A`, `B`, `--merged` | a `.safetensors` file, a `.gguf` file, or a folder holding a safetensors model: `model.safetensors.index.json` with its shards, `model.safetensors`, or any `*.safetensors` |
| `--base` | the same. A GGUF base works as well as a full-precision one: it is dequantised |
| `--adapter` | a PEFT adapter (its folder, or `adapter_model.safetensors` with `adapter_config.json` beside it), or a GGUF run-time adapter (tensors `NAME.lora_a` / `NAME.lora_b`, scale in `adapter.lora.alpha`) |

So a census can run from a Hugging Face folder, a PEFT folder and a GGUF, or from three GGUF files.

## What each verb promises

### info

Prints the format (safetensors or GGUF, with the GGUF version and alignment), the file size and the
size of the header, the number of tensors and their total bytes, the storage types with counts,
every metadata key with its type and value, and every tensor's name, shape, storage type and size
in bytes, in file order.

- Only headers are read, so it takes well under a second on a 20 GB model. `--hash` reads every
  byte.
- For a folder of shards it lists each file and says which file a tensor is in.
- Shapes are printed outermost dimension first (rows, columns): the safetensors order. GGUF stores
  dimensions the other way round; assay turns them round once, so a matrix has one shape whichever
  file it is in.
- Metadata arrays are counted, not dumped; arrays of up to 16 numbers are shown. Strings longer
  than 512 bytes are cut and their full length given.
- `--tensor NAME` replaces the list by one tensor's fingerprint: the sha256 of its stored bytes,
  and, when the type can be decoded, the sha256 of its values as little-endian float32 in storage
  order, with count, minimum, maximum, mean and L2 norm. Two files hold bit for bit the same values
  for a tensor exactly when these value hashes agree, whatever their storage types.
- A file that is truncated, or whose header disagrees with its size, is an error (exit 2), never a
  partial listing.

### diff

Compares two models by tensor name. Every tensor falls in exactly one class:

| class | meaning |
|---|---|
| `identical` | same shape, same storage type, same bytes |
| `different` | same shape, same storage type, different bytes |
| `type` | same shape, another storage type (the bytes cannot be compared) |
| `shape` | the shapes differ |
| `only_a`, `only_b` | the name exists in one file only |

- Totals for every class are printed, then every tensor that is not `identical`, by class.
- For `different` and `type` tensors it also says **by how much**: `rel` = |A - B| / |A| over all
  values (Frobenius norms) and `max` = the largest |a - b|, when both storage types can be decoded.
  `--bytes` skips this and compares bytes only.
- `--names CLASS` prints only the tensor names of that class, one per line.
- Exit code 0 only when every tensor is `identical`; 1 otherwise.
- Names are compared as written. A checkpoint against a GGUF has no names in common; the census is
  the verb that maps names.

### census

For every matrix the adapter trained, it finds that matrix in the base and in the merged file and
computes the least-squares scale `c` at which the adapter's update `B A` sits inside
`merged - base` (the numbers are explained below). Each matrix gets one class:

| class | meaning |
|---|---|
| `merged` | `c / scale` is within the tolerance of 1: the update is there at the scale the adapter was trained at |
| `absent` | `c / scale` is within the tolerance of 0: the update is not there |
| `other` | anything else, with the reason: a wrong scale, an update that is zero, values that are not finite, or a measurement too noisy to decide |

`scale` is the adapter's own: `lora_alpha / r` from `adapter_config.json` (`alpha / sqrt(r)` with
rsLoRA), or `adapter.lora.alpha / rank` for a GGUF adapter (1 when that alpha is 0, as llama.cpp
applies such a file). It is never a constant: the same
merged file reads c = 2.0 against an adapter with alpha 64 and r 32, and c = 1.0 against the same
update stored with alpha = r.

It prints totals, totals by matrix kind with the smallest, median and largest c, the range of c
over the merged and over the absent matrices, and every `other` matrix with its reason. `--list`
adds one line per matrix; `--names merged|absent|other` prints only the merged file's tensor names
in one class. `--json` carries one record per matrix.

**Nothing is skipped silently.** Every tensor in the adapter file must be half of a LoRA pair,
every pair must be found in the base and in the merged file, with the shape the adapter implies and
a storage type assay can decode. If any of that fails the census measures nothing, names every
matrix it could not measure and exits 2. (Tensors that are no LoRA factor at all, as when a model
file is given as the adapter, are counted in full and named up to ten.) DoRA, `fan_in_fan_out` and
`alpha_pattern` adapters are refused with a sentence saying why.

The census itself exits 0 whatever it finds. It measures; `gate` judges.

Options: `--rows N|all` (rows read from each matrix, default 256), `--tol T` (default 0.03),
`--scale S` (judge against S instead of the adapter's own scale), `--threads N`.

### gate

The census, plus a verdict as the last line of the output and as the exit code:

- **exit 0** only if every matrix of the adapter is `merged` and none is `other`;
- with `--require N`: only if exactly N matrices are `merged` and none is `other`;
- **exit 1** if the check ran and the answer is no;
- **exit 2** if it could not run (a missing file, a matrix that cannot be mapped, bad arguments).

Any non-zero exit should stop a build. A shipped file that holds 51 of 128 matrices fails the gate
against the trained adapter and passes it against an adapter made of exactly those 51: both
answers are right, and they are the point of the tool.

```
assay gate --base hf_folder --adapter adapter_folder --merged merged-Q5_K_M.gguf || exit 1
```

### --selftest, --about, --mcp

- `assay --selftest` needs no model file. It writes small synthetic safetensors and GGUF files to
  `tmp/selftest-<pid>` next to `assay.exe` (or under `--tmp DIR`), checks the readers (including
  truncated and corrupt files), every decoder on whole blocks against reference digests, the scale
  estimate on merges planted at a known scale, `gate`'s exit codes through a real child process and
  the MCP handler, then deletes the folder (`--keep` leaves it). Exit 0, or 3 on any failure.
- `assay --about` prints one JSON object: name, version, path, purpose, verbs, the MCP
  registration line and a health check, in the shape the family's other tools give to `peek env`.
- `assay --mcp` is an MCP server (newline-delimited JSON-RPC on stdin/stdout) with the tools
  `info`, `diff`, `census` and `gate`. Each returns the same JSON object as the command line's
  `--json`, as text and as `structuredContent`. To keep answers small the tools leave out the
  per-tensor and per-matrix lists unless asked (`tensors`, `identical`, `records`). Register it with
  `claude mcp add assay -- C:/assay/assay.exe --mcp`. It speaks the 2026-07-28 protocol revision
  and the older `initialize` handshake.

## The numbers

For a matrix W, the adapter holds B (out x r) and A (r x in), and its update is `B A`.

```
D = W(merged) - W(base)                 what the merged file adds to the base, in float64
c = <D, B A> / <B A, B A>               the scale of B A that explains D best (least squares)
```

If the merge happened as trained, `D = scale * B A + noise` and c comes out at `scale`. If it did
not happen, `D` is noise alone and c comes out at 0. The noise is quantisation, which is almost
unrelated to `B A`, so it nearly drops out of the ratio. A Q5_K_M file gives c within about 1% of
the scale for a merged matrix and within about 1% of zero for an absent one.

- **Tolerance.** The default 0.03 is applied to `c / scale`: merged when it is within 0.03 of 1,
  absent when it is within 0.03 of 0. It is a ratio because the error of c grows with the scale: the
  same weights written as a scale-1 or a scale-2 adapter must get the same answer. At scale 2.0 the
  windows are therefore 1.94 to 2.06 and -0.06 to +0.06. `--tol 0.015` gives 1.97 to 2.03 there.
  On the reference files the largest distance seen is 0.013 in `c / scale` (0.026 in c at scale 2).
- **Standard error.** Each matrix also carries `se`: how far c would scatter if what is left of D
  after removing `c * B A` were independent noise. It is a lower bound, because quantisation also
  shrinks weights slightly, which moves c by about half a percent of the scale. Its use is to tell
  "cannot tell" from "wrong scale" when a matrix is `other`.
- **The row sample.** By default 256 rows of each matrix are read: the first 128 and the last 128
  (`--rows N` takes half of N from each end, `--rows all` reads every row). A row is a fixed output
  index, `in` consecutive values. On the reference files (128 matrices, a GGUF base, scale 2) the
  sample and all rows put every matrix in the same class; c differs by 0.004 for the median matrix
  and by 0.02 at most.
- **When the sample decides nothing** - the adapter's update is zero on the sampled rows, or the
  standard error is larger than the tolerance - that matrix is measured again on all of its rows
  and that measurement is reported (its record says how many rows were used). If the update is zero
  on every row, there is no c: the matrix is `other`, because "merged" cannot be shown for it.
- **What a sample cannot see.** A matrix whose update is present on the sampled rows and missing
  elsewhere reads as merged. A merge writes whole tensors, so this is not how merges fail, but
  `--rows all` exists for a gate that must not assume it.
- **Determinism.** The sums are taken in double precision in an order fixed by the matrix shape
  alone. The same files give the same result bytes, and the same receipt, at any thread count.

## Names: how a matrix is found

An adapter names the weights it updates in its own way, and the three kinds of file disagree:

| where | name of the same weight |
|---|---|
| PEFT adapter | `base_model.model.model.language_model.layers.12.mlp.gate_proj.lora_A.weight` (and `lora_B`) |
| checkpoint (safetensors) | `model.language_model.layers.12.mlp.gate_proj.weight` |
| GGUF model | `blk.12.ffn_gate.weight` |
| GGUF adapter | `blk.12.ffn_gate.weight.lora_a` (and `.lora_b`) |

assay looks for the exact name first (a PEFT key loses `base_model.model.` and gains `.weight`).
If that is not there it tries the other spellings of the same weight, from this table:

| checkpoint | GGUF |
|---|---|
| `mlp.down_proj` | `ffn_down` |
| `mlp.gate_proj` | `ffn_gate` |
| `mlp.up_proj` | `ffn_up` |
| `self_attn.q_proj` | `attn_q` |
| `self_attn.k_proj` | `attn_k` |
| `self_attn.v_proj` | `attn_v` |
| `self_attn.o_proj` | `attn_output` |

with the layer prefix `model.language_model.layers.N.` (Qwen3.5; checked on the real files) or
`model.layers.N.` (the plain llama-style spelling, from llama.cpp's own table; checked on synthetic
files only) on the checkpoint side and `blk.N.` on the GGUF side. The map works in both directions.
A found tensor must also have the shape the adapter implies. A matrix that cannot be found is an
error that names it and the spellings tried. Other architectures' names are not in v0.1.

## Storage types

| | types |
|---|---|
| decoded to numbers | F32, F16, BF16; GGUF Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K |
| listed and compared as bytes only | F64 and the integer types; GGUF Q8_1, Q8_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, TQ1_0, TQ2_0, MXFP4, NVFP4, Q1_0 |

Asking for the values of a type in the second row (a census on such a matrix, the distance in
`diff`) is an error that names the type. It is never a guess.

How the decoders were checked (details in `docs/devlog.md`):

- every decoded type, on 2,048 pseudo-random whole blocks, against two independent
  implementations: gguf-py's numpy decoder and the compiled C `dequantize_row_*` of llama.cpp
  b9627. All values bit-identical; the selftest repeats this against the recorded digests;
- F32, F16, BF16, Q4_K, Q5_K, Q6_K and Q8_0 also on 45 whole tensors of real model files (up to 50
  million values each), bit-identical to both references;
- Q2_K, Q3_K, Q4_0, Q4_1, Q5_0 and Q5_1 on the synthetic blocks only: no file of those types was at
  hand.

The decoders use plain float32 multiplies and adds, each rounded on its own, and never a fused
multiply-add, so the values are the same on every machine.

## JSON

Every verb with `--json` prints one object:

```
{"tool":"assay","version":"0.1.0","verb":"census","ok":true,
 "result":{...},
 "receipt":{"id":"assay1:<12 hex>","result_sha256":"<64 hex>",
            "inputs":[{"role","path","kind","bytes","header_bytes","header_sha256"}, ...]},
 "meta":{"ms","threads","peak_memory_bytes"}}
```

A failure prints `{"tool","version","verb","ok":false,"error":{"code","message","details":[...]}}`
on stdout with exit 2 (as text: the message on stderr). Error codes: `E_USAGE`, `E_OPEN`,
`E_FORMAT`, `E_NAME`, `E_ADAPTER`, `E_MAP`, `E_TYPE`, `E_IO`, `E_MEMORY`, `E_INTERNAL`.

`result` by verb (field names are stable):

- **info**: `format`, `files[] {kind, bytes, header_bytes, gguf_version?, alignment?, sha256?}`,
  `total_bytes`, `tensor_count`, `tensor_bytes`, `types[] {type, tensors, bytes}`,
  `metadata[] {key, type, value | of + count, truncated?, bytes?}`, `tensors_listed`
  (`all`, `none` or `one`), `tensors[] {name, shape, type, bytes, offset, file}`; with `--tensor`
  the one entry adds `bytes_sha256` and `values {count, nonfinite, min, max, mean, l2, f32_sha256}`
  (or `values: null`).
- **diff**: `a` and `b` `{format, tensors, tensor_bytes}`, `same`, `values_compared`, `totals
  {in_both, identical, different, type, shape, only_a, only_b}`, `identical_listed`, `tensors[]
  {name, class, type, shape, bytes}`, or `type_a, shape_a, bytes_a, type_b, shape_b, bytes_b` when
  the two sides differ in type or shape, plus `rel` and `max_abs` when values were compared.
- **census**, **gate**: `matrices`, `adapter {style, scale_source, alpha, r, rslora?, scale}`,
  `tolerance`, `rows {requested, measured_on_all_rows_after_a_miss}`, `totals {merged, absent,
  other}`, `c_merged [min, max]`, `c_absent [min, max]` (null when the class is empty), `by_kind[]
  {kind, n, merged, absent, other, c_min, c_median, c_max}`, `absent[]` (the merged file's tensor
  names), `other[] {name, why, c, ratio, se}`, `gate {require, merged, other, pass}` (gate only),
  `records_listed`, `records[] {layer, kind, class, c, ratio, se, cos, why?, scale, r, rows, shape,
  ba_rel, diff_rel, adapter, base, base_type, merged, merged_type}`. `ratio` is c / scale; `cos` is
  the cosine between D and B A; `ba_rel` and `diff_rel` are |B A| / |W_base| and |D| / |W_base| on
  the rows read.

## Receipts

Every answer carries a receipt, as the last lines of the text and as `receipt` in the JSON:

- one line per input file: the SHA-256 of its **header region**, which is everything before the
  tensor data (safetensors: the 8 length bytes and the JSON header; GGUF: up to the aligned start
  of the data). Small JSON side files (`adapter_config.json`, the shard index) are hashed whole;
- `result_sha256`: the SHA-256 of the bytes of the `result` value exactly as `--json` prints it;
- `id`: `assay1:` and the first 12 hex digits of the SHA-256 of this text:
  `assay <version>\n<verb>\n`, then one line `<role> <header_sha256>\n` per input in the order
  listed, then `result <result_sha256>\n`.

Paths and timings are outside all three hashes: the same files under other names, on another
machine, give the same receipt. To check one, run the command again and compare ids, or hash the
`result` value of the JSON yourself. A header hash says which file was read (its names, shapes,
types and offsets); it does not cover the weights. `info --hash` is the hash of a whole file.

## Exit codes

| code | meaning |
|---|---|
| 0 | done; `gate`: pass; `diff`: every tensor byte-identical |
| 1 | the check ran and the answer is no: `gate` failed, `diff` found a difference |
| 2 | error: a file that cannot be read or is malformed, a matrix that cannot be mapped, bad arguments |
| 3 | `--selftest` failed |

## Results on the real files

Measured 2026-11-26 with this build; commands and full output are in `docs/devlog.md`, and
`tests/acceptance.sh` repeats them. "Reference" is the Python census of the study that found the
partial merge (not published; `tests/paths.example.env` says where the scripts expect its files).

| merged file | adapter (scale) | base | merged / absent / other | c of the merged | c of the absent |
|---|---|---|---|---|---|
| shipped v11 | trained, 128 matrices (2.0) | full precision | 51 / 77 / 0 | 1.985 to 2.003 | -0.016 to +0.014 |
| shipped v11 | trained (2.0) | stock GGUF | 51 / 77 / 0 | 1.983 to 2.008 | -0.018 to +0.019 |
| complete v11 | trained (2.0) | stock GGUF | 128 / 0 / 0 | 1.976 to 2.023 | |
| shipped v11 | `svd_r4` (1.0) | full precision | 51 / 77 / 0 | 0.990 to 1.003 | -0.009 to +0.009 |
| shipped v11 | `sham_r4` (1.0) | full precision | 0 / 128 / 0 | | -0.009 to +0.006 |
| shipped v11 | `as_shipped_51_r32` (2.0) | full precision | 51 / 0 / 0 | 1.985 to 2.003 | |
| shipped v11 | `missing_77_r32` (2.0) | full precision | 0 / 77 / 0 | | -0.016 to +0.014 |
| stock base GGUF | trained (2.0) | full precision | 0 / 128 / 0 | | -0.014 to +0.026 |
| complete v11 | trained (2.0) | full precision | 128 / 0 / 0 | 1.985 to 2.016 | |

- All eight reference cases match, and every one of their 896 matrix measurements agrees with the
  reference's c to 14 digits.
- `gate` passes on the complete file and fails on the shipped file (exit 0 and 1).
- `diff` of the shipped and the complete file: 442 tensors on each side, 365 byte-identical, 77
  different, and those 77 names are exactly the 77 the census calls absent in the shipped file.
- The same census from three GGUF files (stock base, run-time adapter, merged file) gives the same
  51 / 77.
- Time for a census of 128 matrices, on a machine busy with other work: 0.5 to 1.6 s from three
  GGUF files on local disks, 2 to 7 s with the full-precision base read from the WSL share. Every
  row instead of a sample: about 35 s from local files. `diff` of two 6.6 GB files: about 10 s, 4 s
  with `--bytes`. Peak memory: about 150 MB for a census, 300 to 400 MB for every row or a `diff`.
  The files are memory-mapped, never loaded.

## Build

```
build.bat      VS2022: cl /std:c++20 /O2 /W4 /WX /permissive- /utf-8 /MT -> assay.exe
```

Warnings are errors. The only import beyond the C++ runtime is `bcrypt` (Windows CNG).

Files: `assay.cpp` (command line, help, `--about`) · `verbs.cpp` (the answer envelope and receipt,
`info`, `diff`) · `census.cpp` (`census`, `gate`, the name table) · `model.cpp` (the safetensors and
GGUF readers) · `dequant.cpp` (storage types and decoders) · `os.cpp` (the only file that includes
`windows.h`: mapping, SHA-256, child processes) · `mcp.cpp` · `selftest.cpp` · `util.h` (JSON,
formatting) · `tests/` (the acceptance script and the throwaway Python oracles; nothing in the tool
depends on them) · `docs/devlog.md` (decisions and measurements as they were made).

## Not in v0.1 (planned)

- Writing or merging model files. assay inspects; a tool that inspects should not be able to change
  what it inspects.
- The spectrum of an adapter (singular values, effective rank, where the update sits by depth and
  by kind), rank truncation, sham and complement adapters. The reference scripts
  (`make_truncated.py` and friends) do these in Python today.
- Name maps for other architectures, and adapters that are not plain LoRA (DoRA, per-module alpha,
  trained embeddings or `modules_to_save`).
- Decoders for the IQ and ternary GGUF types.
- Comparing metadata in `diff`; split GGUF files (`-00001-of-0000N.gguf`) as one model.

## Limits worth knowing

- Windows only (the OS layer is one file, `os.cpp`).
- A census needs the base. It cannot tell from a merged file alone what was merged into it.
- Reading the base from the WSL share (`//wsl.localhost/...`) works but is slow: about 100 MB/s.
- `--hash` on a multi-gigabyte file takes as long as hashing it takes (this machine has no SHA
  instructions: about 40 s for 6.6 GB while other work is running).
- An adapter pair whose update is exactly zero cannot be shown to be merged and fails the gate.

## Credits and licence

MIT, see `LICENSE`. The GGUF block layouts and the decoding arithmetic in `dequant.cpp` are ported
from llama.cpp's ggml (`ggml/src/ggml-quants.c` and `ggml-common.h`, build b9627), MIT License,
Copyright (c) 2023-2026 The ggml authors; the notice is reproduced in that file. The census method
and the tensor-name table come from the Python reference scripts of the study that found the partial
merge.
