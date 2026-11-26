// assay · verbs.cpp - the envelope and receipt every answer carries, and the verbs info and diff.
#include "verbs.h"

#include <algorithm>
#include <cmath>
#include <map>

namespace assay {

int default_threads() { return std::max(1, std::min(8, hardware_threads())); }
int clamp_threads(int requested) { return requested <= 0 ? default_threads() : std::min(requested, 64); }

std::string cost_text(double ms, int threads) {
    return ssprintf("%.1f s on %d thread%s, peak memory %s", ms / 1000.0, threads, threads == 1 ? "" : "s", human_bytes(peak_memory_bytes()).c_str());
}

// ======================================================================
// envelope and receipt
// ======================================================================
void add_inputs(std::vector<ReceiptInput>& v, const char* role, const Model& m) {
    for (const SourceFile& f : m.files) {
        ReceiptInput in;
        in.role = role;
        in.path = path_slashes(f.path);
        in.kind = f.kind;
        in.bytes = f.bytes;
        in.header_bytes = f.header_bytes;
        in.header_sha256 = f.header_sha256;
        v.push_back(std::move(in));
    }
}

// The receipt rule (README, "Receipts"):
//   result_sha256 = SHA-256 of the bytes of the "result" value exactly as printed;
//   id            = "assay1:" + the first 12 hex digits of SHA-256 of the text
//                   "assay <version>\n<verb>\n" + one line "<role> <header_sha256>\n" per input + "result <result_sha256>\n".
// Paths and timings are outside both hashes: the same files under other names give the same receipt.
void seal(Outcome& o, const char* verb, const std::string& result_json, const std::vector<ReceiptInput>& inputs, double ms, int threads) {
    const std::string rsha = sha256_hex(result_json);
    std::string canon = std::string("assay ") + kVersion + "\n" + verb + "\n";
    for (const auto& in : inputs) canon += in.role + " " + in.header_sha256 + "\n";
    canon += "result " + rsha + "\n";
    const std::string id = "assay1:" + sha256_hex(canon).substr(0, 12);

    JW j;
    j.begin_obj().ks("tool", "assay").ks("version", kVersion).ks("verb", verb).kb("ok", true);
    j.kraw("result", result_json);
    j.key("receipt").begin_obj().ks("id", id).ks("result_sha256", rsha);
    j.key("inputs").begin_arr();
    for (const auto& in : inputs)
        j.begin_obj().ks("role", in.role).ks("path", in.path).ks("kind", in.kind).ku("bytes", in.bytes).ku("header_bytes", in.header_bytes)
            .ks("header_sha256", in.header_sha256).end_obj();
    j.end_arr().end_obj();
    j.key("meta").begin_obj().kn("ms", std::round(ms)).ki("threads", threads).ku("peak_memory_bytes", peak_memory_bytes()).end_obj();
    j.end_obj();
    o.json = j.take();
    o.receipt_id = id;

    o.text += "receipt " + id + "\n";
    for (const auto& in : inputs) o.text += ssprintf("  %-8s %s  %s\n", in.role.c_str(), in.header_sha256.c_str(), in.path.c_str());
    o.text += "  result   " + rsha + "\n";
}

Outcome error_outcome(const char* verb, const Fail& f) {
    Outcome o;
    o.exit_code = kExitError;
    JW j;
    j.begin_obj().ks("tool", "assay").ks("version", kVersion).ks("verb", verb).kb("ok", false);
    j.key("error").begin_obj().ks("code", f.code).ks("message", f.what());
    if (!f.details.empty()) {
        j.key("details").begin_arr();
        for (const auto& d : f.details) j.str(d);
        j.end_arr();
    }
    j.end_obj().end_obj();
    o.json = j.take();
    o.text = std::string("assay: ") + f.what() + "\n";
    for (const auto& d : f.details) o.text += "  " + d + "\n";
    return o;
}

// ======================================================================
// info
// ======================================================================
static std::string hash_range(const MapFile& f, uint64_t off, uint64_t len) {
    Sha256 h;
    const uint64_t step = 64ull << 20;
    for (uint64_t done = 0; done < len; done += step) {
        const uint64_t take = std::min(step, len - done);
        f.prefetch(off + done, take);
        h.update(f.data() + off + done, (size_t)take);
        f.release(off + done, take);
    }
    return h.hex();
}

namespace {
struct Fingerprint {
    std::string bytes_sha256;
    bool has_values = false;
    uint64_t count = 0, nonfinite = 0;
    double min = 0, max = 0, mean = 0, l2 = 0;
    std::string f32_sha256;
};
}  // namespace

// One tensor, read whole: the hash of its stored bytes, and of its values as float32 (little-endian, storage
// order) when the type can be decoded. Two files hold the same weights exactly when the value hashes agree.
static Fingerprint fingerprint(const Model& m, const Tensor& t) {
    Fingerprint fp;
    fp.bytes_sha256 = hash_range(*m.files[(size_t)t.file].map, t.offset, t.nbytes);
    if (!dtype_info(t.dtype).decodable) return fp;
    fp.has_values = true;
    fp.count = t.elems;
    // Spans of about a million values are read ahead and let go; inside a span the work goes in steps small
    // enough to stay in the processor's cache. Both are whole numbers of blocks for every block type.
    const uint64_t span = 1ull << 20, step = 1ull << 14;
    std::vector<float> buf((size_t)step);
    Sha256 h;
    double sum = 0, sq = 0, lo = INFINITY, hi = -INFINITY;
    for (uint64_t s0 = 0; s0 < t.elems; s0 += span) {
        const uint64_t sn = std::min(span, t.elems - s0);
        m.prefetch(t, s0, sn);
        for (uint64_t e = s0; e < s0 + sn; e += step) {
            const uint64_t n = std::min(step, s0 + sn - e);
            m.read_f32(t, e, n, buf.data());
            h.update(buf.data(), (size_t)n * sizeof(float));
            for (uint64_t i = 0; i < n; ++i) {
                const double v = buf[(size_t)i];
                if (!std::isfinite(v)) { ++fp.nonfinite; continue; }
                sum += v;
                sq += v * v;
                lo = std::min(lo, v);
                hi = std::max(hi, v);
            }
        }
        m.release(t, s0, sn);
    }
    const uint64_t finite = t.elems - fp.nonfinite;
    fp.f32_sha256 = h.hex();
    fp.min = finite ? lo : 0;
    fp.max = finite ? hi : 0;
    fp.mean = finite ? sum / (double)finite : 0;
    fp.l2 = std::sqrt(sq);
    return fp;
}

static const char* format_label(const Model& m) { return m.format == "gguf" ? "GGUF" : "safetensors"; }

Outcome run_info(const InfoArgs& a) {
    const Stopwatch sw;
    Outcome o;
    const Model m = open_model(a.path);
    const Tensor* one = nullptr;
    if (!a.tensor.empty()) {
        one = m.find(a.tensor);
        if (!one) throw Fail("E_NAME", "no tensor named " + a.tensor + " in " + path_slashes(a.path));
    }

    std::vector<std::string> file_sha(m.files.size());
    if (a.hash)
        for (size_t i = 0; i < m.files.size(); ++i) {
            const SourceFile& f = m.files[i];
            file_sha[i] = f.map ? hash_range(*f.map, 0, f.bytes) : f.header_sha256;  // a JSON side file is hashed whole already
        }
    Fingerprint fp;
    if (one) fp = fingerprint(m, *one);

    // storage types, most tensors first
    struct TypeRow {
        std::string type;
        uint64_t tensors = 0, bytes = 0;
    };
    std::vector<TypeRow> types;
    for (const Tensor& t : m.tensors) {
        auto it = std::find_if(types.begin(), types.end(), [&](const TypeRow& r) { return r.type == t.type_name; });
        if (it == types.end()) { types.push_back({ t.type_name, 0, 0 }); it = types.end() - 1; }
        it->tensors++;
        it->bytes += t.nbytes;
    }
    std::stable_sort(types.begin(), types.end(), [](const TypeRow& x, const TypeRow& y) { return x.tensors != y.tensors ? x.tensors > y.tensors : x.type < y.type; });

    uint64_t total_bytes = 0;
    size_t tensor_files = 0;
    for (const SourceFile& f : m.files) {
        total_bytes += f.bytes;
        if (f.map) ++tensor_files;
    }

    auto tensor_json = [&](JW& j, const Tensor& t) {
        j.begin_obj().ks("name", t.name);
        j.key("shape").begin_arr();
        for (const uint64_t d : t.shape) j.u64(d);
        j.end_arr();
        j.ks("type", t.type_name).ku("bytes", t.nbytes).ku("offset", t.offset).ki("file", t.file);
        if (&t == one) {
            j.ks("bytes_sha256", fp.bytes_sha256);
            if (fp.has_values) {
                j.key("values").begin_obj().ku("count", fp.count).ku("nonfinite", fp.nonfinite).kn("min", fp.min).kn("max", fp.max).kn("mean", fp.mean)
                    .kn("l2", fp.l2).ks("f32_sha256", fp.f32_sha256).end_obj();
            } else {
                j.knull("values");
            }
        }
        j.end_obj();
    };

    JW j;
    j.begin_obj().ks("format", m.format);
    j.key("files").begin_arr();
    for (size_t i = 0; i < m.files.size(); ++i) {
        const SourceFile& f = m.files[i];
        j.begin_obj().ks("kind", f.kind).ku("bytes", f.bytes).ku("header_bytes", f.header_bytes);
        if (f.kind == "gguf") j.ku("gguf_version", f.gguf_version).ku("alignment", f.alignment);
        if (a.hash) j.ks("sha256", file_sha[i]);
        j.end_obj();
    }
    j.end_arr();
    j.ku("total_bytes", total_bytes).ku("tensor_count", m.tensors.size()).ku("tensor_bytes", m.tensor_bytes());
    j.key("types").begin_arr();
    for (const TypeRow& r : types) j.begin_obj().ks("type", r.type).ku("tensors", r.tensors).ku("bytes", r.bytes).end_obj();
    j.end_arr();
    j.key("metadata").begin_arr();
    for (const MetaItem& it : m.meta) {
        j.begin_obj().ks("key", it.key).ks("type", it.type);
        if (it.type == "array") {
            j.ks("of", it.elem_type).ku("count", it.count);
            if (!it.value.empty()) j.ks("value", it.value);
        } else if (it.type == "string") {
            j.ks("value", it.value);
            if (it.truncated) j.kb("truncated", true).ku("bytes", it.count);
        } else {
            j.kraw("value", it.value);  // a number or true/false, already JSON
        }
        j.end_obj();
    }
    j.end_arr();
    const bool listed = a.list_tensors && !one;
    j.ks("tensors_listed", one ? "one" : (listed ? "all" : "none"));
    j.key("tensors").begin_arr();
    if (one) tensor_json(j, *one);
    else if (listed)
        for (const Tensor& t : m.tensors) tensor_json(j, t);
    j.end_arr().end_obj();

    // ---- text ----
    std::string& x = o.text;
    x += path_slashes(a.path) + "\n";
    if (m.files.size() == 1) {
        const SourceFile& f = m.files[0];
        x += ssprintf("format    %s", format_label(m));
        if (f.kind == "gguf") x += ssprintf(" v%u", f.gguf_version);
        x += ssprintf(", %s bytes (%s), header %s bytes", with_commas(f.bytes).c_str(), human_bytes(f.bytes).c_str(), with_commas(f.header_bytes).c_str());
        if (f.kind == "gguf") x += ssprintf(", alignment %u", f.alignment);
        x += "\n";
        if (a.hash) x += "sha256    " + file_sha[0] + "\n";
    } else {
        x += ssprintf("format    %s, %zu tensor file%s", format_label(m), tensor_files, tensor_files == 1 ? "" : "s");
        if (m.files.size() > tensor_files) x += " and the shard index";
        x += ssprintf(", %s bytes (%s)\n", with_commas(total_bytes).c_str(), human_bytes(total_bytes).c_str());
        for (size_t i = 0; i < m.files.size(); ++i) {
            const SourceFile& f = m.files[i];
            x += ssprintf("  [%zu] %s  %s bytes", i, path_base(f.path).c_str(), with_commas(f.bytes).c_str());
            if (f.map) x += ssprintf(", header %s", with_commas(f.header_bytes).c_str());
            if (a.hash) x += "  sha256 " + file_sha[i];
            x += "\n";
        }
    }
    x += ssprintf("tensors   %s, %s bytes of tensor data:", with_commas(m.tensors.size()).c_str(), with_commas(m.tensor_bytes()).c_str());
    for (size_t i = 0; i < types.size(); ++i) x += ssprintf("%s %s %s", i ? "," : "", types[i].type.c_str(), with_commas(types[i].tensors).c_str());
    x += "\n";
    x += ssprintf("metadata  %zu key%s\n", m.meta.size(), m.meta.size() == 1 ? "" : "s");
    size_t kw = 0;
    for (const MetaItem& it : m.meta) kw = std::max(kw, std::min<size_t>(it.key.size(), 44));
    for (const MetaItem& it : m.meta) {
        std::string v;
        if (it.type == "array") {
            v = ssprintf("%s x %s", with_commas(it.count).c_str(), it.elem_type.c_str());
            if (!it.value.empty()) v += "  " + it.value;
        } else {
            v = it.value;
            for (auto& ch : v)
                if (ch == '\n' || ch == '\r' || ch == '\t') ch = ' ';
            if (v.size() > 72) {
                size_t cut = 72;
                while (cut > 0 && ((unsigned char)v[cut] & 0xC0) == 0x80) --cut;
                v = v.substr(0, cut) + "...";
            } else if (it.truncated) {
                v += "...";
            }
            if (it.type == "string" && (it.truncated || it.count > 72)) v += ssprintf("  (%s bytes)", with_commas(it.count).c_str());
        }
        x += ssprintf("  %-*s  %-6s  %s\n", (int)kw, it.key.c_str(), it.type.c_str(), v.c_str());
    }
    if (one) {
        x += ssprintf("tensor    %s\n", one->name.c_str());
        x += ssprintf("  shape %s, stored as %s, %s bytes at offset %s", shape_text(one->shape).c_str(), one->type_name.c_str(), with_commas(one->nbytes).c_str(),
                      with_commas(one->offset).c_str());
        if (m.files.size() > 1) x += ssprintf(" of file [%d]", one->file);
        x += "\n  stored bytes  sha256 " + fp.bytes_sha256 + "\n";
        if (fp.has_values) {
            x += "  float32 values sha256 " + fp.f32_sha256 + "\n";
            x += ssprintf("  %s values, min %.9g, max %.9g, mean %.9g, L2 norm %.9g, not finite %s\n", with_commas(fp.count).c_str(), fp.min, fp.max, fp.mean, fp.l2,
                          with_commas(fp.nonfinite).c_str());
        } else {
            x += "  values: this storage type cannot be turned into numbers by this version\n";
        }
    } else if (listed) {
        x += "tensors   name, shape (outermost dimension first), storage type, bytes" + std::string(tensor_files > 1 ? ", file" : "") + "\n";
        size_t nw = 0, sw2 = 0;
        for (const Tensor& t : m.tensors) {
            nw = std::max(nw, std::min<size_t>(t.name.size(), 72));
            sw2 = std::max(sw2, shape_text(t.shape).size());
        }
        for (const Tensor& t : m.tensors) {
            x += ssprintf("  %-*s  %-*s  %-7s  %15s", (int)nw, t.name.c_str(), (int)sw2, shape_text(t.shape).c_str(), t.type_name.c_str(), with_commas(t.nbytes).c_str());
            if (tensor_files > 1) x += ssprintf("  [%d]", t.file);
            x += "\n";
        }
    }
    std::vector<ReceiptInput> inputs;
    add_inputs(inputs, "file", m);
    seal(o, "info", j.text(), inputs, sw.ms(), 1);
    if (a.hash || one) x += "read in " + cost_text(sw.ms(), 1) + "\n";
    return o;
}

// ======================================================================
// diff
// ======================================================================
namespace {
struct DiffRow {
    std::string name;
    const Tensor* a = nullptr;
    const Tensor* b = nullptr;
    const char* cls = "";
    bool has_values = false, nonfinite = false;
    double rel = 0, max_abs = 0;
};
}  // namespace

static bool same_bytes(const Model& ma, const Tensor& a, const Model& mb, const Tensor& b) {
    if (a.nbytes != b.nbytes) return false;
    const MapFile& fa = *ma.files[(size_t)a.file].map;
    const MapFile& fb = *mb.files[(size_t)b.file].map;
    const uint64_t step = 32ull << 20;
    for (uint64_t done = 0; done < a.nbytes; done += step) {
        const uint64_t take = std::min(step, a.nbytes - done);
        fa.prefetch(a.offset + done, take);
        fb.prefetch(b.offset + done, take);
        const bool same = memcmp(fa.data() + a.offset + done, fb.data() + b.offset + done, (size_t)take) == 0;
        fa.release(a.offset + done, take);
        fb.release(b.offset + done, take);
        if (!same) return false;
    }
    return true;
}

// How far apart two tensors of the same shape are as numbers: |A - B| / |A| (Frobenius) and the largest |a - b|.
static void value_distance(const Model& ma, const Tensor& a, const Model& mb, const Tensor& b, DiffRow& row) {
    const uint64_t span = 1ull << 20, step = 1ull << 14;  // read ahead by the span, work in cache-sized steps
    std::vector<float> xa((size_t)step), xb((size_t)step);
    double dd = 0, aa = 0, mx = 0;
    for (uint64_t s0 = 0; s0 < a.elems; s0 += span) {
        const uint64_t sn = std::min(span, a.elems - s0);
        ma.prefetch(a, s0, sn);
        mb.prefetch(b, s0, sn);
        for (uint64_t e = s0; e < s0 + sn; e += step) {
            const uint64_t n = std::min(step, s0 + sn - e);
            ma.read_f32(a, e, n, xa.data());
            mb.read_f32(b, e, n, xb.data());
            for (uint64_t i = 0; i < n; ++i) {
                const double va = xa[(size_t)i], d = va - (double)xb[(size_t)i];
                dd += d * d;
                aa += va * va;
                const double ad = std::fabs(d);
                if (ad > mx) mx = ad;
            }
        }
        ma.release(a, s0, sn);
        mb.release(b, s0, sn);
    }
    row.has_values = true;
    row.nonfinite = !std::isfinite(dd) || !std::isfinite(aa);
    row.rel = aa > 0 ? std::sqrt(dd / aa) : (dd > 0 ? INFINITY : 0.0);
    row.max_abs = mx;
}

Outcome run_diff(const DiffArgs& a) {
    const Stopwatch sw;
    Outcome o;
    const int threads = clamp_threads(a.threads);
    const Model ma = open_model(a.a);
    const Model mb = open_model(a.b);

    std::vector<DiffRow> rows;
    rows.reserve(ma.tensors.size() + mb.tensors.size());
    for (const Tensor& t : ma.tensors) {
        DiffRow r;
        r.name = t.name;
        r.a = &t;
        r.b = mb.find(t.name);
        rows.push_back(std::move(r));
    }
    for (const Tensor& t : mb.tensors)
        if (!ma.find(t.name)) {
            DiffRow r;
            r.name = t.name;
            r.b = &t;
            rows.push_back(std::move(r));
        }

    parallel_for(rows.size(), threads, [&](size_t i) {
        DiffRow& r = rows[i];
        if (!r.a) { r.cls = "only_b"; return; }
        if (!r.b) { r.cls = "only_a"; return; }
        if (r.a->shape != r.b->shape) { r.cls = "shape"; return; }
        if (r.a->type_name != r.b->type_name) r.cls = "type";
        else r.cls = same_bytes(ma, *r.a, mb, *r.b) ? "identical" : "different";
        if (r.cls[0] != 'i' && a.values && dtype_info(r.a->dtype).decodable && dtype_info(r.b->dtype).decodable && r.a->elems == r.b->elems)
            value_distance(ma, *r.a, mb, *r.b, r);
    });

    static const char* kClasses[] = { "identical", "different", "type", "shape", "only_a", "only_b" };
    std::map<std::string, uint64_t> count;
    for (const char* c : kClasses) count[c] = 0;
    for (const DiffRow& r : rows) {
        count[r.cls]++;
        o.names.emplace_back(r.cls, r.name);
    }
    const uint64_t in_both = count["identical"] + count["different"] + count["type"] + count["shape"];
    const bool same = count["identical"] == rows.size();
    o.exit_code = same ? kExitOk : kExitNo;

    auto side_json = [](JW& j, const char* key, const Model& m) {
        j.key(key).begin_obj().ks("format", m.format).ku("tensors", m.tensors.size()).ku("tensor_bytes", m.tensor_bytes()).end_obj();
    };
    auto shape_json = [](JW& j, const char* key, const Tensor& t) {
        j.key(key).begin_arr();
        for (const uint64_t d : t.shape) j.u64(d);
        j.end_arr();
    };
    JW j;
    j.begin_obj();
    side_json(j, "a", ma);
    side_json(j, "b", mb);
    j.kb("same", same).kb("values_compared", a.values);
    j.key("totals").begin_obj().ku("in_both", in_both);
    for (const char* c : kClasses) j.ku(c, count[c]);
    j.end_obj();
    j.kb("identical_listed", a.list_identical);
    j.key("tensors").begin_arr();
    for (const DiffRow& r : rows) {
        if (!a.list_identical && r.cls[0] == 'i') continue;
        j.begin_obj().ks("name", r.name).ks("class", r.cls);
        if (r.a && r.b && r.a->shape == r.b->shape && r.a->type_name == r.b->type_name) {
            j.ks("type", r.a->type_name);
            shape_json(j, "shape", *r.a);
            j.ku("bytes", r.a->nbytes);
        } else {
            if (r.a) { j.ks("type_a", r.a->type_name); shape_json(j, "shape_a", *r.a); j.ku("bytes_a", r.a->nbytes); }
            if (r.b) { j.ks("type_b", r.b->type_name); shape_json(j, "shape_b", *r.b); j.ku("bytes_b", r.b->nbytes); }
        }
        if (r.has_values) j.kn("rel", r.rel).kn("max_abs", r.max_abs);
        j.end_obj();
    }
    j.end_arr().end_obj();

    // ---- text ----
    std::string& x = o.text;
    x += ssprintf("A  %s  (%s, %s tensors)\n", path_slashes(a.a).c_str(), format_label(ma), with_commas(ma.tensors.size()).c_str());
    x += ssprintf("B  %s  (%s, %s tensors)\n", path_slashes(a.b).c_str(), format_label(mb), with_commas(mb.tensors.size()).c_str());
    x += ssprintf("in both %s: %s byte-identical, %s different bytes, %s type differs, %s shape differs; only in A %s; only in B %s\n",
                  with_commas(in_both).c_str(), with_commas(count["identical"]).c_str(), with_commas(count["different"]).c_str(),
                  with_commas(count["type"]).c_str(), with_commas(count["shape"]).c_str(), with_commas(count["only_a"]).c_str(),
                  with_commas(count["only_b"]).c_str());
    const auto type_text = [](const DiffRow& r) {
        if (!r.a || !r.b) return (r.a ? r.a : r.b)->type_name;
        return r.a->type_name == r.b->type_name ? r.a->type_name : r.a->type_name + " -> " + r.b->type_name;
    };
    const auto shape_col = [](const DiffRow& r) {
        if (!r.a || !r.b) return shape_text((r.a ? r.a : r.b)->shape);
        return r.a->shape == r.b->shape ? shape_text(r.a->shape) : shape_text(r.a->shape) + " -> " + shape_text(r.b->shape);
    };
    size_t nw = 8, tw = 4, shw = 5;
    for (const DiffRow& r : rows)
        if (r.cls[0] != 'i') {
            nw = std::max(nw, std::min<size_t>(r.name.size(), 64));
            tw = std::max(tw, type_text(r).size());
            shw = std::max(shw, shape_col(r).size());
        }
    static const struct { const char* cls; const char* title; } kSections[] = {
        { "different", "different bytes (same shape and storage type)" },
        { "type", "type differs (same shape, another storage type)" },
        { "shape", "shape differs" },
        { "only_a", "only in A" },
        { "only_b", "only in B" },
    };
    for (const auto& sec : kSections) {
        if (!count[sec.cls]) continue;
        x += ssprintf("%s: %s", sec.title, with_commas(count[sec.cls]).c_str());
        const bool with_values = a.values && (sec.cls[0] == 'd' || sec.cls[0] == 't');
        if (with_values) x += "    rel = |A - B| / |A| over all values, max = largest |a - b|";
        x += "\n";
        for (const DiffRow& r : rows) {
            if (strcmp(r.cls, sec.cls) != 0) continue;
            std::string line = ssprintf("  %-*s  %-*s  %-*s", (int)nw, r.name.c_str(), (int)tw, type_text(r).c_str(), (int)shw, shape_col(r).c_str());
            if (r.has_values) line += r.nonfinite ? "  rel n/a (values not finite)" : ssprintf("  rel %-9.4g  max %.4g", r.rel, r.max_abs);
            while (!line.empty() && line.back() == ' ') line.pop_back();
            x += line + "\n";
        }
    }
    std::vector<ReceiptInput> inputs;
    add_inputs(inputs, "a", ma);
    add_inputs(inputs, "b", mb);
    seal(o, "diff", j.text(), inputs, sw.ms(), threads);
    x += ssprintf("%s tensors compared in ", with_commas(rows.size()).c_str()) + cost_text(sw.ms(), threads) + "\n";
    x += same ? "SAME: every tensor is byte-identical\n" : "DIFFERENT: not every tensor is byte-identical\n";
    return o;
}

}  // namespace assay
