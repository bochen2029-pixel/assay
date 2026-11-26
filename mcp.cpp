// assay · mcp.cpp - the MCP server: newline-delimited JSON-RPC 2.0 on stdin and stdout.
// Tools: info, diff, census, gate. Each returns the same JSON object the command line prints with --json,
// as text and as structuredContent. The server keeps no state between calls and writes no file.
//
// Protocol: the 2026-07-28 revision (a request carries its protocol version in params._meta; server/discover)
// and the older handshake (initialize first), the way the family's other servers speak both.
#include <io.h>

#include <cerrno>
#include <cstdio>

#include "os.h"
#include "util.h"
#include "verbs.h"

namespace assay {

namespace {

constexpr const char* kModern = "2026-07-28";
const char* const kLegacy[] = { "2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05" };
constexpr const char* kInstructions =
    "assay says what a model file is made of. info lists a safetensors or GGUF file; diff compares two tensor by tensor; "
    "census measures, for a base model, an adapter and a merged file, whether each matrix the adapter trained is inside the "
    "merged file and at what scale (merged, absent, other); gate is the census as pass or fail. All tools only read. "
    "Paths are local files or folders. Every answer carries a receipt id to cite.";

const char* kTools = R"j([
{"name":"info","title":"What is in a model file",
 "description":"Reads the header of a safetensors or GGUF model file, or of a folder holding a safetensors model: format, sizes, tensor count, storage types, metadata keys. tensors:true adds every tensor's name, shape and storage type (large for a whole model). tensor:NAME gives one tensor's fingerprint instead: sha256 of its stored bytes and of its values as float32. Reads only.",
 "inputSchema":{"type":"object","additionalProperties":false,"required":["path"],"properties":{
  "path":{"type":"string","description":"a .safetensors file, a .gguf file, or a model folder"},
  "tensors":{"type":"boolean","default":false,"description":"list every tensor"},
  "tensor":{"type":"string","description":"fingerprint this one tensor"},
  "hash":{"type":"boolean","default":false,"description":"add the sha256 of each whole file (reads all of it)"}}},
 "annotations":{"readOnlyHint":true,"destructiveHint":false,"idempotentHint":true,"openWorldHint":false}},
{"name":"diff","title":"Compare two model files tensor by tensor",
 "description":"Compares two model files (safetensors or GGUF) by tensor name: byte-identical, different bytes (same shape and storage type), type differs (same shape, another storage type), shape differs, only in one file; with totals, and for tensors that differ the numeric distance |A - B| / |A|. result.same is true only when every tensor is byte-identical. Reads only; reads both files whole.",
 "inputSchema":{"type":"object","additionalProperties":false,"required":["a","b"],"properties":{
  "a":{"type":"string","description":"first file or folder"},
  "b":{"type":"string","description":"second file or folder"},
  "bytes_only":{"type":"boolean","default":false,"description":"skip the numeric distance"},
  "identical":{"type":"boolean","default":false,"description":"also list the byte-identical tensors"}}},
 "annotations":{"readOnlyHint":true,"destructiveHint":false,"idempotentHint":true,"openWorldHint":false}},
{"name":"census","title":"Is the adapter inside the merged file",
 "description":"For every matrix a LoRA adapter trained: the least-squares scale c at which the adapter's update B*A sits inside (merged - base). c equal to the adapter's own alpha / r means merged, c near 0 means absent, anything else is other. Returns totals, totals by matrix kind, and the names of the absent and other matrices. base: a safetensors folder or file, or a GGUF. adapter: a PEFT folder (adapter_model.safetensors + adapter_config.json) or a GGUF run-time adapter. merged: the file to audit. Reads only.",
 "inputSchema":{"type":"object","additionalProperties":false,"required":["base","adapter","merged"],"properties":{
  "base":{"type":"string"},"adapter":{"type":"string"},"merged":{"type":"string"},
  "rows":{"description":"rows read from each matrix, half from each end (default 256), or \"all\"","anyOf":[{"type":"integer","minimum":1},{"type":"string","enum":["all"]}]},
  "tol":{"type":"number","default":0.03,"description":"tolerance on c / scale"},
  "scale":{"type":"number","description":"judge against this scale instead of the adapter's own alpha / r"},
  "records":{"type":"boolean","default":false,"description":"add one record per matrix (c, standard error, names, types)"}}},
 "annotations":{"readOnlyHint":true,"destructiveHint":false,"idempotentHint":true,"openWorldHint":false}},
{"name":"gate","title":"Pass or fail: is the whole adapter merged",
 "description":"The census as a verdict, for the end of a merge script: result.gate.pass is true only if every matrix of the adapter (or exactly `require` of them) is merged at the adapter's scale and none is other. Same arguments as census. Reads only.",
 "inputSchema":{"type":"object","additionalProperties":false,"required":["base","adapter","merged"],"properties":{
  "base":{"type":"string"},"adapter":{"type":"string"},"merged":{"type":"string"},
  "require":{"type":"integer","minimum":0,"description":"exactly this many matrices must be merged (default: all of the adapter's)"},
  "rows":{"description":"rows read from each matrix, half from each end (default 256), or \"all\"","anyOf":[{"type":"integer","minimum":1},{"type":"string","enum":["all"]}]},
  "tol":{"type":"number","default":0.03,"description":"tolerance on c / scale"},
  "scale":{"type":"number","description":"judge against this scale instead of the adapter's own alpha / r"},
  "records":{"type":"boolean","default":false,"description":"add one record per matrix"}}},
 "annotations":{"readOnlyHint":true,"destructiveHint":false,"idempotentHint":true,"openWorldHint":false}}
])j";

// The tool list on one line: a message on this transport is one line, so the line breaks that make the
// text above readable must not reach the wire. (No string in it contains a line break.)
std::string tools_json() {
    std::string s;
    for (const char* p = kTools; *p; ++p)
        if (*p != '\n' && *p != '\r') s += *p;
    return s;
}

std::string server_info() { return std::string("{\"name\":\"assay\",\"version\":\"") + kVersion + "\"}"; }

std::string id_json(const JV* id) {
    if (id && id->t == JV::Str) return jstr(id->s);
    if (id && id->t == JV::Num) return id->s;
    return "null";
}
std::string rpc_result(const JV* id, const std::string& result) { return "{\"jsonrpc\":\"2.0\",\"id\":" + id_json(id) + ",\"result\":" + result + "}"; }
std::string rpc_error(const JV* id, int code, const std::string& message, const std::string& data = "") {
    return "{\"jsonrpc\":\"2.0\",\"id\":" + id_json(id) + ssprintf(",\"error\":{\"code\":%d,\"message\":", code) + jstr(message) +
           (data.empty() ? "" : ",\"data\":" + data) + "}}";
}

std::string versions_json() {
    std::string s = std::string("[\"") + kModern + "\"";
    for (const char* l : kLegacy) s += std::string(",\"") + l + "\"";
    return s + "]";
}

// Reads a tool's arguments; an argument the tool does not have is an error, never ignored.
struct ArgReader {
    const JV* args;
    std::vector<std::string> known;
    std::string err;

    const JV* get(const char* k) {
        known.emplace_back(k);
        return args ? args->get(k) : nullptr;
    }
    std::string str(const char* k, bool required) {
        const JV* v = get(k);
        if (!v) {
            if (required && err.empty()) err = std::string("missing argument '") + k + "'";
            return {};
        }
        if (!v->is_str()) {
            if (err.empty()) err = std::string("argument '") + k + "' must be a string";
            return {};
        }
        return v->s;
    }
    bool boolean(const char* k, bool def) {
        const JV* v = get(k);
        if (!v) return def;
        if (v->t != JV::Bool && err.empty()) err = std::string("argument '") + k + "' must be true or false";
        return v->as_bool(def);
    }
    bool number(const char* k, double& out) {
        const JV* v = get(k);
        if (!v) return false;
        if (!v->is_num() || !std::isfinite(v->num)) {
            if (err.empty()) err = std::string("argument '") + k + "' must be a number";
            return false;
        }
        out = v->num;
        return true;
    }
    bool count(const char* k, uint64_t& out) {
        const JV* v = get(k);
        if (!v) return false;
        if (!v->as_u64(out)) {
            if (err.empty()) err = std::string("argument '") + k + "' must be a whole number, 0 or more";
            return false;
        }
        return true;
    }
    void finish() {
        if (!args || !err.empty()) return;
        for (const auto& kv : args->obj)
            if (std::find(known.begin(), known.end(), kv.first) == known.end()) {
                err = "unknown argument '" + kv.first + "'";
                return;
            }
    }
};

void census_args(ArgReader& r, CensusArgs& c, bool gate) {
    c.base = r.str("base", true);
    c.adapter = r.str("adapter", true);
    c.merged = r.str("merged", true);
    c.gate = gate;
    c.records = r.boolean("records", false);
    r.number("tol", c.tol);
    if (r.number("scale", c.scale)) c.has_scale = true;
    if (gate && r.count("require", c.require)) c.has_require = true;
    if (const JV* rows = r.get("rows")) {
        if (rows->is_str() && rows->s == "all") c.all_rows = true;
        else if (!rows->as_u64(c.rows) || c.rows == 0) {
            if (r.err.empty()) r.err = "argument 'rows' must be a whole number of at least 1, or \"all\"";
        }
    }
}

Outcome call_tool(const std::string& tool, const JV* args, bool& known_tool) {
    known_tool = true;
    ArgReader r{ args, {}, {} };
    try {
        if (tool == "info") {
            InfoArgs a;
            a.path = r.str("path", true);
            a.list_tensors = r.boolean("tensors", false);
            a.tensor = r.str("tensor", false);
            a.hash = r.boolean("hash", false);
            r.finish();
            if (!r.err.empty()) throw Fail("E_USAGE", r.err);
            return run_info(a);
        }
        if (tool == "diff") {
            DiffArgs a;
            a.a = r.str("a", true);
            a.b = r.str("b", true);
            a.values = !r.boolean("bytes_only", false);
            a.list_identical = r.boolean("identical", false);
            r.finish();
            if (!r.err.empty()) throw Fail("E_USAGE", r.err);
            return run_diff(a);
        }
        if (tool == "census" || tool == "gate") {
            CensusArgs a;
            census_args(r, a, tool == "gate");
            r.finish();
            if (!r.err.empty()) throw Fail("E_USAGE", r.err);
            return run_census(a);
        }
    } catch (const Fail& f) {
        return error_outcome(tool.c_str(), f);
    } catch (const std::bad_alloc&) {
        return error_outcome(tool.c_str(), Fail("E_MEMORY", "out of memory"));
    } catch (const std::exception& e) {
        return error_outcome(tool.c_str(), Fail("E_INTERNAL", std::string("internal error: ") + e.what()));
    }
    known_tool = false;
    return {};
}

}  // namespace

// One request line in, one response line out ("" for a notification).
std::string mcp_handle(const std::string& line) {
    JV msg;
    std::string err;
    if (!jparse(line, msg, err) || !msg.is_obj()) return rpc_error(nullptr, -32700, "parse error");
    const JV* id = msg.get("id");
    const JV* method = msg.get("method");
    if (!method || !method->is_str()) return id ? rpc_error(id, -32600, "invalid request") : std::string();
    if (!id || id->t == JV::Null) return {};  // a notification (initialized, cancelled, ...): calls are sequential
    const std::string& m = method->s;
    const JV* params = msg.get("params");
    if (params && !params->is_obj()) params = nullptr;
    const JV* meta = params ? params->get("_meta") : nullptr;
    const JV* pv = meta && meta->is_obj() ? meta->get("io.modelcontextprotocol/protocolVersion") : nullptr;

    if (m == "initialize") {
        std::string want = kLegacy[0];
        if (const JV* v = params ? params->get("protocolVersion") : nullptr; v && v->is_str())
            for (const char* l : kLegacy)
                if (v->s == l) want = l;
        return rpc_result(id, "{\"protocolVersion\":" + jstr(want) + ",\"capabilities\":{\"tools\":{\"listChanged\":false}},\"serverInfo\":" + server_info() +
                                  ",\"instructions\":" + jstr(kInstructions) + "}");
    }
    if (m == "ping") return rpc_result(id, "{}");

    bool modern = false;
    if (pv) {
        if (!pv->is_str() || pv->s != kModern)
            return rpc_error(id, -32022, "Unsupported protocol version",
                             "{\"supported\":" + versions_json() + ",\"requested\":" + jstr(pv->is_str() ? pv->s : std::string()) + "}");
        modern = true;
    }
    const std::string modern_meta = ",\"_meta\":{\"io.modelcontextprotocol/serverInfo\":" + server_info() + "}";

    if (m == "server/discover")
        return rpc_result(id, "{\"resultType\":\"complete\",\"supportedVersions\":" + versions_json() + ",\"capabilities\":{\"tools\":{}}" + modern_meta +
                                  ",\"instructions\":" + jstr(kInstructions) + ",\"ttlMs\":86400000,\"cacheScope\":\"public\"}");
    if (m == "tools/list") {
        std::string r = "{\"tools\":" + tools_json();
        if (modern) r += ",\"resultType\":\"complete\",\"ttlMs\":86400000,\"cacheScope\":\"public\"" + modern_meta;
        return rpc_result(id, r + "}");
    }
    if (m == "tools/call") {
        const JV* name = params ? params->get("name") : nullptr;
        if (!name || !name->is_str()) return rpc_error(id, -32602, "tools/call needs name");
        const JV* args = params->get("arguments");
        if (args && !args->is_obj()) return rpc_error(id, -32602, "arguments must be an object");
        bool known = false;
        const Outcome o = call_tool(name->s, args, known);
        if (!known) return rpc_error(id, -32602, "Unknown tool: " + name->s);
        std::string r = "{";
        if (modern) r += "\"resultType\":\"complete\",";
        r += "\"content\":[{\"type\":\"text\",\"text\":" + jstr(o.json) + "}],\"structuredContent\":" + o.json +
             ",\"isError\":" + (o.exit_code == kExitError ? "true" : "false");
        if (modern) r += modern_meta;
        return rpc_result(id, r + "}");
    }
    return rpc_error(id, -32601, "Method not found: " + m);
}

namespace {
// Lines from stdin with the low-level read: whatever has arrived, split at '\n'. It never waits for a
// buffer to fill, so a request-reply exchange cannot stall on it.
class LineReader {
public:
    bool next(std::string& line) {
        line.clear();
        for (;;) {
            if (pos_ < len_) {
                const char* start = buf_.data() + pos_;
                const char* nl = (const char*)memchr(start, '\n', len_ - pos_);
                if (nl) {
                    line.append(start, (size_t)(nl - start));
                    pos_ += (size_t)(nl - start) + 1;
                    return true;
                }
                line.append(start, len_ - pos_);
                pos_ = len_;
            }
            int got;
            do {
                got = _read(0, buf_.data(), (unsigned)buf_.size());
            } while (got < 0 && errno == EINTR);
            if (got <= 0) return !line.empty();
            pos_ = 0;
            len_ = (size_t)got;
        }
    }

private:
    std::vector<char> buf_ = std::vector<char>(1u << 16);
    size_t pos_ = 0, len_ = 0;
};
}  // namespace

int run_mcp() {
    LineReader in;
    for (std::string line; in.next(line);) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        std::string out;
        try {
            out = mcp_handle(line);
        } catch (const std::exception& e) {
            out = rpc_error(nullptr, -32603, std::string("internal error: ") + e.what());
        }
        if (out.empty()) continue;
        out += '\n';
        fwrite(out.data(), 1, out.size(), stdout);
        fflush(stdout);
    }
    return kExitOk;
}

}  // namespace assay
