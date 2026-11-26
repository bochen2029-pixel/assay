// assay - what a model file is actually made of.
// Lists and compares the tensors of safetensors and GGUF files, and for a base model, an adapter and a
// merged file measures, matrix by matrix, whether the adapter's update is inside the merged file and at
// what scale. C++20, operating-system APIs only, one exe.
//
// Build: build.bat (MSVC, /std:c++20 /W4 /WX /permissive- /utf-8 /MT) -> assay.exe
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>

#include "os.h"
#include "util.h"
#include "verbs.h"

namespace assay {

int run_mcp();                                               // mcp.cpp
int run_selftest(const std::string& tmp_root, bool keep);    // selftest.cpp
bool quick_health(std::string& detail);                      // selftest.cpp

static const char* kHelp =
    "assay %s - what a model file is actually made of (safetensors and GGUF)\n"
    "\n"
    "USAGE\n"
    "  assay info FILE                 format, every tensor (name, shape, storage type), metadata keys, sizes\n"
    "  assay diff A B                  tensor by tensor: byte-identical, different bytes, type differs,\n"
    "                                  shape differs, only in one file; totals\n"
    "  assay census --base B --adapter A --merged M\n"
    "                                  for every matrix the adapter trained: the scale c at which its update\n"
    "                                  sits inside M - B; classes merged, absent, other; totals by matrix kind\n"
    "  assay gate --base B --adapter A --merged M [--require N]\n"
    "                                  the census as a pass or fail, for the end of a merge script: exit 0 only\n"
    "                                  if every matrix of the adapter (or exactly N) is merged and none is other\n"
    "  assay --selftest                checks on small synthetic files; needs no model file\n"
    "  assay --about                   a short card about this tool, as JSON\n"
    "  assay --mcp                     MCP server on stdin/stdout; tools: info, diff, census, gate\n"
    "  assay --help | --version\n"
    "\n"
    "FILES\n"
    "  FILE, A, B   a .safetensors file, a .gguf file, or a folder that holds a safetensors model\n"
    "               (model.safetensors.index.json with its shards, model.safetensors, or *.safetensors)\n"
    "  --base B     the model before the merge: a folder or file as above. A GGUF works too (dequantised).\n"
    "  --adapter A  a PEFT adapter (its folder, or adapter_model.safetensors with adapter_config.json beside\n"
    "               it), or a GGUF run-time adapter (tensors NAME.lora_a / NAME.lora_b, adapter.lora.alpha)\n"
    "  --merged M   the model file to audit\n"
    "\n"
    "OPTIONS\n"
    "  --json             one JSON object instead of text (every verb)\n"
    "  --threads N        worker threads (default: 8, or the number of cores if that is smaller)\n"
    "  info    --hash           add the sha256 of each whole file\n"
    "          --summary        leave out the list of tensors\n"
    "          --tensor NAME    one tensor's fingerprint: sha256 of its stored bytes and of its values as float32\n"
    "  diff    --bytes          compare bytes only: skip the numeric distance of tensors that differ\n"
    "          --names CLASS    print only the names in one class:\n"
    "                           identical different type shape only_a only_b\n"
    "  census, gate\n"
    "          --rows N|all     rows read from each matrix: half of N from each end (default 256), or all\n"
    "          --tol T          tolerance on c / scale (default 0.03): merged within T of 1, absent within T of 0\n"
    "          --scale S        judge against S instead of the adapter's own alpha / r\n"
    "          --list           one line per matrix\n"
    "          --names CLASS    print only the merged file's tensor names in one class: merged absent other\n"
    "          --require N      gate only: exactly N matrices must be merged (default: all of the adapter's)\n"
    "  --selftest --tmp DIR     where the selftest writes its files (default: tmp next to assay.exe); --keep\n"
    "\n"
    "NUMBERS\n"
    "  c        = <M - B, BA> / <BA, BA> over the rows read; BA is the adapter's update for that matrix.\n"
    "             A complete merge gives c = alpha / r, a matrix the merge never reached gives 0.\n"
    "             Noise unrelated to BA (quantisation) drops out of the ratio.\n"
    "  shapes     are printed outermost dimension first (rows, columns), as safetensors stores them.\n"
    "             GGUF stores the reverse.\n"
    "  receipt    every answer ends with one: the sha256 of each input's header region and of the result.\n"
    "\n"
    "EXIT CODES   0 ok (gate: pass; diff: nothing differs)   1 no (gate: fail; diff: something differs)\n"
    "             2 error (unreadable file, a matrix that cannot be mapped, bad arguments)   3 selftest failed\n";

static void put(FILE* f, const std::string& s) {
    fwrite(s.data(), 1, s.size(), f);
    fflush(f);
}

static int usage_error(const std::string& msg, bool json, const char* verb) {
    const Outcome o = error_outcome(verb, Fail("E_USAGE", msg + " (try assay --help)"));
    if (json) put(stdout, o.json + "\n");
    else put(stderr, o.text);
    return kExitError;
}

// --about: the tool describes itself as one JSON object (name, verbs, MCP line, health), the card that
// `peek env` reads from every tool of the family.
static int run_about() {
    const std::string exe = exe_path();
    std::string detail;
    const bool ok = quick_health(detail);
    JW j;
    j.begin_obj().ks("organ", "assay").ks("version", kVersion).ks("path", exe);
    j.kraw("family", "\"everything/facet \\u00b7 everywhere \\u00b7 everywhen \\u00b7 vramtop \\u00b7 everywho \\u00b7 assay\"");
    j.ks("purpose", "what a model file is actually made of: lists and compares the tensors of safetensors and GGUF files, and measures "
                    "matrix by matrix whether an adapter's update is inside a merged file and at what scale (the check a merge script "
                    "runs before it ships)");
    j.key("verbs").begin_arr();
    const auto verb = [&](const char* v, const char* what, const char* example) {
        j.begin_obj().ks("verb", v).ks("what", what).ks("example", example).end_obj();
    };
    verb("assay info FILE", "format, every tensor's name, shape and storage type, metadata keys, sizes; --hash adds sha256", "assay info model.gguf --summary");
    verb("assay diff A B", "tensor by tensor: identical, different bytes, type differs, shape differs, only in one file", "assay diff shipped.gguf rebuilt.gguf");
    verb("assay census --base B --adapter A --merged M", "per trained matrix: the scale c of the adapter's update inside M - B; merged, absent, other",
         "assay census --base hf_dir --adapter adapter_dir --merged merged.gguf");
    verb("assay gate --base B --adapter A --merged M", "the census as exit code: 0 only if every matrix is merged and none is other (--require N)",
         "assay gate --base hf_dir --adapter adapter_dir --merged merged.gguf");
    verb("assay --selftest", "parsers, dequantisers, the scale estimate and gate's exit codes on synthetic files", "assay --selftest");
    j.end_arr();
    j.key("mcp").begin_obj().ks("command", exe);
    j.key("args").begin_arr().str("--mcp").end_arr();
    j.key("tools").begin_arr().str("info").str("diff").str("census").str("gate").end_arr();
    j.ks("register", "claude mcp add assay -- " + path_slashes(exe) + " --mcp").end_obj();
    j.key("health").begin_obj().kb("ok", ok).ks("detail", detail).end_obj();
    j.ks("docs", path_join(exe_dir(), "README.md")).knull("tape").end_obj();
    put(stdout, j.text() + "\n");
    return ok ? kExitOk : kExitError;
}

static bool parse_u64(const std::string& s, uint64_t& out) {
    if (s.empty()) return false;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), out);
    return r.ec == std::errc{} && r.ptr == s.data() + s.size();
}
static bool parse_double(const std::string& s, double& out) {
    if (s.empty()) return false;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), out);
    return r.ec == std::errc{} && r.ptr == s.data() + s.size() && std::isfinite(out);
}

int app_main(const std::vector<std::string>& args) {
    enum class Mode { None, Info, Diff, Census, Gate, Selftest, About, Mcp, Help, Version } mode = Mode::None;
    bool json = false, keep = false;
    std::vector<std::string> pos;
    std::string names_class, tmp_root;
    InfoArgs ia;
    DiffArgs da;
    CensusArgs ca;
    int threads = 0;
    const char* verb = "assay";

    for (size_t i = 1; i < args.size(); ++i) {
        std::string a = args[i], inline_value;
        bool has_inline = false;
        if (starts_with(a, "--")) {
            const size_t eq = a.find('=');
            if (eq != std::string::npos) {
                inline_value = a.substr(eq + 1);
                a = a.substr(0, eq);
                has_inline = true;
            }
        }
        // value(): the option's argument, from "--opt=value" or the next word
        std::optional<std::string> missing;
        const auto value = [&]() -> std::string {
            if (has_inline) return inline_value;
            if (i + 1 < args.size()) return args[++i];
            missing = a;
            return {};
        };
        if (a == "--json" || a == "-j") json = true;
        else if (a == "--selftest") mode = Mode::Selftest;
        else if (a == "--about") mode = Mode::About;
        else if (a == "--mcp") mode = Mode::Mcp;
        else if (a == "-h" || a == "--help" || a == "/?") mode = Mode::Help;
        else if (a == "-v" || a == "--version") mode = Mode::Version;
        else if (a == "--hash") ia.hash = true;
        else if (a == "--summary") ia.list_tensors = false;
        else if (a == "--tensor") ia.tensor = value();
        else if (a == "--bytes") da.values = false;
        else if (a == "--names") names_class = value();
        else if (a == "--base") ca.base = value();
        else if (a == "--adapter") ca.adapter = value();
        else if (a == "--merged") ca.merged = value();
        else if (a == "--list") ca.list = true;
        else if (a == "--keep") keep = true;
        else if (a == "--tmp") tmp_root = value();
        else if (a == "--rows") {
            const std::string v = value();
            if (v == "all") ca.all_rows = true;
            else if (!missing && (!parse_u64(v, ca.rows) || ca.rows == 0)) return usage_error("--rows takes a count of at least 1, or 'all'", json, verb);
        } else if (a == "--tol") {
            if (const std::string v = value(); !missing && !parse_double(v, ca.tol)) return usage_error("--tol takes a number", json, verb);
        } else if (a == "--scale") {
            if (const std::string v = value(); !missing && !parse_double(v, ca.scale)) return usage_error("--scale takes a number", json, verb);
            ca.has_scale = true;
        } else if (a == "--require") {
            const std::string v = value();
            if (v == "all") ca.has_require = false;
            else if (!missing && !parse_u64(v, ca.require)) return usage_error("--require takes a count, or 'all'", json, verb);
            else ca.has_require = true;
        } else if (a == "--threads") {
            uint64_t n = 0;
            if (const std::string v = value(); !missing && (!parse_u64(v, n) || n == 0 || n > 64)) return usage_error("--threads takes 1 to 64", json, verb);
            threads = (int)n;
        } else if (starts_with(a, "-") && a.size() > 1) {
            return usage_error("unknown option '" + a + "'", json, verb);
        } else if (mode == Mode::None) {
            if (a == "info") { mode = Mode::Info; verb = "info"; }
            else if (a == "diff") { mode = Mode::Diff; verb = "diff"; }
            else if (a == "census") { mode = Mode::Census; verb = "census"; }
            else if (a == "gate") { mode = Mode::Gate; verb = "gate"; }
            else return usage_error("unknown verb '" + a + "': the verbs are info, diff, census and gate", json, verb);
        } else {
            pos.push_back(a);
        }
        if (missing) return usage_error(*missing + " needs a value", json, verb);
    }

    switch (mode) {
        case Mode::None:
        case Mode::Help: printf(kHelp, kVersion); return mode == Mode::Help || args.size() <= 1 ? kExitOk : kExitError;
        case Mode::Version: printf("assay %s\n", kVersion); return kExitOk;
        case Mode::About: return run_about();
        case Mode::Mcp: return run_mcp();
        case Mode::Selftest: return run_selftest(tmp_root, keep);
        default: break;
    }

    Outcome o;
    try {
        if (mode == Mode::Info) {
            if (pos.size() != 1) return usage_error("info takes one file or folder", json, verb);
            ia.path = pos[0];
            o = run_info(ia);
        } else if (mode == Mode::Diff) {
            if (pos.size() != 2) return usage_error("diff takes two files or folders", json, verb);
            if (!names_class.empty()) {
                static const char* ok[] = { "identical", "different", "type", "shape", "only_a", "only_b" };
                if (std::none_of(std::begin(ok), std::end(ok), [&](const char* c) { return names_class == c; }))
                    return usage_error("diff --names takes one of: identical different type shape only_a only_b", json, verb);
            }
            da.a = pos[0];
            da.b = pos[1];
            da.threads = threads;
            if (!names_class.empty() && names_class != "different" && names_class != "type") da.values = false;  // names only: no distances needed
            o = run_diff(da);
        } else {
            if (!pos.empty()) return usage_error(std::string(verb) + " takes --base, --adapter and --merged; unexpected '" + pos[0] + "'", json, verb);
            if (!names_class.empty() && names_class != "merged" && names_class != "absent" && names_class != "other")
                return usage_error(std::string(verb) + " --names takes one of: merged absent other", json, verb);
            if (ca.has_require && mode != Mode::Gate) return usage_error("--require belongs to the gate verb", json, verb);
            ca.gate = mode == Mode::Gate;
            ca.threads = threads;
            o = run_census(ca);
        }
    } catch (const Fail& f) {
        o = error_outcome(verb, f);
    } catch (const std::bad_alloc&) {
        o = error_outcome(verb, Fail("E_MEMORY", "out of memory"));
    } catch (const std::exception& e) {
        o = error_outcome(verb, Fail("E_INTERNAL", std::string("internal error: ") + e.what()));
    }

    if (o.exit_code == kExitError) {
        if (json) put(stdout, o.json + "\n");
        else put(stderr, o.text);
        return o.exit_code;
    }
    if (!names_class.empty()) {
        std::string out;
        for (const auto& [cls, name] : o.names)
            if (cls == names_class) out += name + "\n";
        put(stdout, out);
    } else if (json) {
        put(stdout, o.json + "\n");
    } else {
        put(stdout, o.text);
    }
    return o.exit_code;
}

}  // namespace assay

int wmain(int argc, wchar_t** argv) {
    assay::install_crash_handlers();
    assay::binary_stdio();
    return assay::app_main(assay::utf8_args(argc, argv));
}
