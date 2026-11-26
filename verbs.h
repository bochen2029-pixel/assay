// assay · verbs.h - the four verbs as plain functions: arguments in, one Outcome out. The command line,
// the MCP server and the selftest all call these; none of them prints.
#pragma once
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "model.h"
#include "util.h"

namespace assay {

struct Outcome {
    int exit_code = kExitOk;
    std::string json;  // the whole answer as one JSON object (what --json prints)
    std::string text;  // the same answer as short plain text
    std::vector<std::pair<std::string, std::string>> names;  // (class, tensor name), for --names
    std::string receipt_id;
};

struct InfoArgs {
    std::string path;
    bool hash = false;         // add the sha256 of each whole file
    bool list_tensors = true;  // false: summary only (--summary)
    std::string tensor;        // one tensor's fingerprint instead of the list (--tensor NAME)
};

struct DiffArgs {
    std::string a, b;
    bool values = true;          // false: compare bytes only (--bytes)
    bool list_identical = true;  // JSON: also list the byte-identical tensors (the MCP tool leaves them out unless asked)
    int threads = 0;             // 0: the default
};

struct CensusArgs {
    std::string base, adapter, merged;
    uint64_t rows = 256;     // rows sampled from each matrix, half from each end
    bool all_rows = false;   // --rows all
    double tol = 0.03;       // on c / scale
    bool has_scale = false;  // --scale S replaces alpha / r
    double scale = 0;
    int threads = 0;
    bool gate = false;         // the gate verb: a verdict and its exit code
    bool has_require = false;  // --require N; without it the gate wants every matrix of the adapter merged
    uint64_t require = 0;
    bool list = false;     // text: one line per matrix (--list)
    bool records = true;   // JSON: the per-matrix records (the MCP tools leave them out unless asked)
};

Outcome run_info(const InfoArgs& a);
Outcome run_diff(const DiffArgs& a);
Outcome run_census(const CensusArgs& a);

// The answer for a failure: exit code 2, {"ok":false,"error":{...}} and "assay: ..." text.
Outcome error_outcome(const char* verb, const Fail& f);

int default_threads();  // min(8, hardware threads)
int clamp_threads(int requested);
std::string cost_text(double ms, int threads);  // "2.9 s on 8 threads, peak memory 310.0 MB"

// ---- shared by the verbs (verbs.cpp) ----
struct ReceiptInput {
    std::string role, path, kind;
    uint64_t bytes = 0, header_bytes = 0;
    std::string header_sha256;
};
void add_inputs(std::vector<ReceiptInput>& v, const char* role, const Model& m);
// Wraps a finished result (a JSON value as text) into the envelope, computes the receipt, and appends the
// receipt lines to o.text.
void seal(Outcome& o, const char* verb, const std::string& result_json, const std::vector<ReceiptInput>& inputs, double ms, int threads);

}  // namespace assay
