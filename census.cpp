// assay · census.cpp - the verbs census and gate: is the adapter's update inside the merged file, matrix by
// matrix, and at what scale?
//
// For a matrix W with adapter factors B (d_out x r) and A (r x d_in):
//     D = W(merged) - W(base)          should be  c * (B A)  plus quantisation noise
//     c = <D, BA> / <BA, BA>           the least-squares scale; noise unrelated to BA drops out of it
// As trained, c equals the adapter's own scale s = alpha / r. A matrix is "merged" when c / s is within the
// tolerance of 1, "absent" when it is within the tolerance of 0, and "other" in every remaining case.
// c is taken over a sample of rows (the first and last halves of --rows), or over every row.
#include <algorithm>
#include <cmath>

#if defined(_M_X64) || defined(__x86_64__)
#include <emmintrin.h>
#endif

#include "verbs.h"

namespace assay {

namespace {

// ----------------------------------------------------------------------
// Tensor names. The same weight has a name in the Hugging Face checkpoint and another in a GGUF file.
// The seven kinds below are the ones the reference scripts map for this architecture (Qwen3.5), and the
// same pairs llama.cpp's converter uses (gguf-py/gguf/tensor_mapping.py). A name outside this table is
// matched exactly or not at all.
// ----------------------------------------------------------------------
struct KindMap {
    const char* hf;
    const char* gg;
};
const KindMap kKinds[] = {
    { "mlp.down_proj", "ffn_down" },   { "mlp.gate_proj", "ffn_gate" },   { "mlp.up_proj", "ffn_up" },        { "self_attn.q_proj", "attn_q" },
    { "self_attn.k_proj", "attn_k" }, { "self_attn.v_proj", "attn_v" }, { "self_attn.o_proj", "attn_output" },
};
const char* const kHfPrefixes[] = { "model.language_model.layers.", "model.layers." };

bool split_layer(std::string_view rest, std::string& layer, std::string_view& tail) {
    size_t i = 0;
    while (i < rest.size() && rest[i] >= '0' && rest[i] <= '9') ++i;
    if (i == 0 || i > 9 || i >= rest.size() || rest[i] != '.') return false;
    layer = std::string(rest.substr(0, i));
    tail = rest.substr(i + 1);
    return true;
}

// The other spellings of a weight's name: GGUF for a checkpoint name, checkpoint spellings for a GGUF name.
std::vector<std::string> other_names(const std::string& name) {
    std::vector<std::string> out;
    const std::string_view n = name;
    std::string layer;
    std::string_view tail;
    if (starts_with(n, "blk.") && split_layer(n.substr(4), layer, tail)) {
        for (const KindMap& k : kKinds)
            if (tail == std::string(k.gg) + ".weight")
                for (const char* p : kHfPrefixes) out.push_back(std::string(p) + layer + "." + k.hf + ".weight");
        return out;
    }
    for (const char* p : kHfPrefixes) {
        if (!starts_with(n, p) || !split_layer(n.substr(strlen(p)), layer, tail)) continue;
        for (const KindMap& k : kKinds) {
            if (tail != std::string(k.hf) + ".weight") continue;
            out.push_back("blk." + layer + "." + k.gg + ".weight");
            for (const char* q : kHfPrefixes)
                if (q != p) out.push_back(std::string(q) + layer + "." + k.hf + ".weight");
        }
        return out;
    }
    return out;
}

const Tensor* resolve(const Model& m, const std::string& target, std::string& tried) {
    if (const Tensor* t = m.find(target)) return t;
    tried = target;
    for (const std::string& alt : other_names(target)) {
        if (const Tensor* t = m.find(alt)) return t;
        tried += ", " + alt;
    }
    return nullptr;
}

// ----------------------------------------------------------------------
// the adapter
// ----------------------------------------------------------------------
struct Pair {
    std::string module;  // the adapter's own name for the pair, without the lora suffix
    std::string target;  // the weight it updates, in the adapter's naming
    const Tensor* A = nullptr;
    const Tensor* B = nullptr;
    const Tensor* base = nullptr;
    const Tensor* merged = nullptr;
    uint64_t r = 0, d_in = 0, d_out = 0;
    double scale = 0;
    long long layer = -1;
    std::string kind;
    // measurement
    uint64_t rows = 0;  // rows the reported numbers were taken over
    bool has_c = false;
    double c = 0, ratio = 0, se = 0, cos = 0, ba_rel = 0, diff_rel = 0;
    const char* cls = "other";
    const char* why = "";
};

struct AdapterInfo {
    const char* style = "peft";  // "peft" (safetensors + adapter_config.json) or "gguf" (a run-time adapter file)
    std::string scale_source;
    bool has_alpha = false, has_r = false, rslora = false, uniform_scale = true;
    double alpha = 0;
    uint64_t r = 0;
    bool has_config = false;
    ReceiptInput config;
};

// layer = the last all-digit component of the name; kind = what follows it.
void layer_and_kind(std::string name, long long& layer, std::string& kind) {
    if (ends_with(name, ".weight")) name.resize(name.size() - 7);
    layer = -1;
    kind = name;
    size_t start = 0, best_end = std::string::npos;
    while (start <= name.size()) {
        size_t dot = name.find('.', start);
        if (dot == std::string::npos) dot = name.size();
        const std::string_view comp(name.data() + start, dot - start);
        if (!comp.empty() && comp.size() <= 9 && std::all_of(comp.begin(), comp.end(), [](char ch) { return ch >= '0' && ch <= '9'; }) && dot < name.size()) {
            layer = atoll(std::string(comp).c_str());
            best_end = dot + 1;
        }
        start = dot + 1;
    }
    if (best_end != std::string::npos) kind = name.substr(best_end);
}

std::vector<Pair> load_pairs(const Model& ad, const CensusArgs& a, AdapterInfo& info) {
    const bool gguf = ad.format == "gguf";
    info.style = gguf ? "gguf" : "peft";
    const std::string sa = gguf ? ".lora_a" : ".lora_A.weight";
    const std::string sb = gguf ? ".lora_b" : ".lora_B.weight";
    const std::string where = path_slashes(ad.path);

    // ---- the scale as trained ----
    if (gguf) {
        const MetaItem* type = ad.meta_find("general.type");
        if (type && type->value != "adapter")
            throw Fail("E_ADAPTER", where + " is a GGUF model file (general.type = " + type->value + "), not an adapter");
        if (const MetaItem* al = ad.meta_find("adapter.lora.alpha"); al && al->is_num) {
            info.has_alpha = true;
            info.alpha = al->num;
        }
        info.scale_source = "adapter.lora.alpha";
    } else {
        const std::string dir = path_is_dir(a.adapter) ? a.adapter : path_dir(a.adapter);
        const std::string cfg_path = path_join(dir, "adapter_config.json");
        if (path_is_file(cfg_path)) {
            const std::string text = read_text_file(cfg_path, 16ull << 20);
            JV cfg;
            std::string err;
            if (!jparse(text, cfg, err) || !cfg.is_obj()) throw Fail("E_ADAPTER", path_slashes(cfg_path) + ": not a JSON object (" + err + ")");
            info.has_config = true;
            info.config.role = "config";
            info.config.path = path_slashes(cfg_path);
            info.config.kind = "json";
            info.config.bytes = info.config.header_bytes = text.size();
            info.config.header_sha256 = sha256_hex(text);
            if (const JV* v = cfg.get("peft_type"); v && v->is_str() && v->s != "LORA")
                throw Fail("E_ADAPTER", path_slashes(cfg_path) + ": peft_type is " + v->s + "; this version measures plain LoRA adapters only");
            if (const JV* v = cfg.get("use_dora"); v && v->as_bool(false))
                throw Fail("E_ADAPTER", path_slashes(cfg_path) + ": use_dora is true; a DoRA merge is not base + scale * B A, so c would mean nothing");
            if (const JV* v = cfg.get("fan_in_fan_out"); v && v->as_bool(false))
                throw Fail("E_ADAPTER", path_slashes(cfg_path) + ": fan_in_fan_out is true (weights stored transposed); not supported in this version");
            if (const JV* v = cfg.get("alpha_pattern"); v && v->is_obj() && !v->obj.empty() && !a.has_scale)
                throw Fail("E_ADAPTER", path_slashes(cfg_path) + ": alpha_pattern gives some modules their own alpha; not supported in this version");
            if (const JV* v = cfg.get("lora_alpha"); v && v->is_num()) {
                info.has_alpha = true;
                info.alpha = v->num;
            }
            uint64_t r = 0;
            if (const JV* v = cfg.get("r"); v && v->as_u64(r) && r > 0) {
                info.has_r = true;
                info.r = r;
            }
            if (const JV* v = cfg.get("rank_pattern"); v && v->is_obj() && !v->obj.empty()) info.has_r = false;  // ranks vary: trust each pair's shape
            if (const JV* v = cfg.get("use_rslora")) info.rslora = v->as_bool(false);
            info.scale_source = "adapter_config.json";
        }
    }
    if (a.has_scale) info.scale_source = "--scale";
    else if (!info.has_alpha)
        throw Fail("E_ADAPTER", gguf ? where + ": no adapter.lora.alpha in the file; give --scale S (the scale the adapter was trained at)"
                                     : "no adapter_config.json with lora_alpha beside " + where + "; give --scale S (the trained alpha / r)");

    // ---- the pairs; every tensor in the file must be one half of one ----
    std::vector<Pair> pairs;
    std::vector<std::string> bad;
    size_t strangers = 0;  // tensors that are no LoRA factor at all: counted in full, named up to ten (a model file has hundreds)
    for (const Tensor& t : ad.tensors) {
        if (ends_with(t.name, sa)) {
            Pair p;
            p.module = t.name.substr(0, t.name.size() - sa.size());
            p.A = &t;
            p.B = ad.find(p.module + sb);
            if (!p.B) { bad.push_back(t.name + ": its partner " + p.module + sb + " is not in the adapter"); continue; }
            if (p.A->shape.size() != 2 || p.B->shape.size() != 2 || p.A->shape[0] != p.B->shape[1] || p.A->shape[0] == 0) {
                bad.push_back(p.module + ": the factors are " + shape_text(p.A->shape) + " and " + shape_text(p.B->shape) + ", not [r, in] and [out, r]");
                continue;
            }
            if (!dtype_info(p.A->dtype).decodable || !dtype_info(p.B->dtype).decodable) {
                bad.push_back(p.module + ": factors stored as " + p.A->type_name + " and " + p.B->type_name + " cannot be read as numbers");
                continue;
            }
            p.r = p.A->shape[0];
            p.d_in = p.A->shape[1];
            p.d_out = p.B->shape[0];
            p.target = p.module;
            if (!gguf) {
                if (starts_with(p.target, "base_model.model.")) p.target = p.target.substr(17);
                p.target += ".weight";
            }
            layer_and_kind(p.target, p.layer, p.kind);
            if (a.has_scale) p.scale = a.scale;
            else if (gguf) p.scale = info.alpha != 0 ? info.alpha / (double)p.r : 1.0;  // as llama.cpp applies a run-time adapter
            else p.scale = info.rslora ? info.alpha / std::sqrt((double)p.r) : info.alpha / (double)p.r;
            if (!gguf && info.has_r && p.r != info.r && !a.has_scale) {
                bad.push_back(p.module + ": rank " + std::to_string(p.r) + " in the file, but adapter_config.json says r = " + std::to_string(info.r));
                continue;
            }
            pairs.push_back(std::move(p));
        } else if (ends_with(t.name, sb)) {
            if (!ad.find(t.name.substr(0, t.name.size() - sb.size()) + sa)) bad.push_back(t.name + ": its partner (" + sa + ") is not in the adapter");
        } else {
            if (++strangers <= 10) bad.push_back(t.name + ": not a LoRA factor (" + sa + " / " + sb + "); this version measures plain LoRA pairs only");
        }
    }
    if (strangers > 10) bad.push_back(ssprintf("... and %zu more tensors that are not LoRA factors (is this an adapter?)", strangers - 10));
    if (!bad.empty())
        throw Fail("E_ADAPTER",
                   ssprintf("%zu tensor(s) in the adapter %s cannot be measured; nothing was skipped, nothing was measured",
                            bad.size() + (strangers > 10 ? strangers - 11 : 0), where.c_str()),
                   bad);
    if (pairs.empty()) throw Fail("E_ADAPTER", where + ": no LoRA pairs in this file");
    for (const Pair& p : pairs) {
        if (p.scale == 0 || !std::isfinite(p.scale)) throw Fail("E_ADAPTER", "the adapter's scale is zero or not a number; nothing can be judged against it");
        if (p.scale != pairs[0].scale) info.uniform_scale = false;
    }
    if (!info.has_r) {  // ranks come from the shapes
        info.r = pairs[0].r;
        info.has_r = std::all_of(pairs.begin(), pairs.end(), [&](const Pair& p) { return p.r == info.r; });
    }
    return pairs;
}

// ----------------------------------------------------------------------
// the measurement
// ----------------------------------------------------------------------
struct Sums {
    double num = 0, den = 0, dd = 0, ww = 0;  // <D,BA>, <BA,BA>, <D,D>, <W_base,W_base>
    uint64_t n = 0, rows = 0;
};

// acc[j] += b * a[j], in double. Written with SSE2 (the x64 baseline) because the compiler leaves this loop
// scalar; every lane does the same IEEE multiply and add as the plain loop below, so the values are equal
// bit for bit on any machine.
inline void axpy(double* acc, const float* a, double b, size_t n) {
    size_t j = 0;
#if defined(_M_X64) || defined(__x86_64__)
    const __m128d vb = _mm_set1_pd(b);
    for (; j + 4 <= n; j += 4) {
        const __m128 af = _mm_loadu_ps(a + j);
        const __m128d lo = _mm_cvtps_pd(af), hi = _mm_cvtps_pd(_mm_movehl_ps(af, af));
        _mm_storeu_pd(acc + j, _mm_add_pd(_mm_loadu_pd(acc + j), _mm_mul_pd(vb, lo)));
        _mm_storeu_pd(acc + j + 2, _mm_add_pd(_mm_loadu_pd(acc + j + 2), _mm_mul_pd(vb, hi)));
    }
#endif
    for (; j < n; ++j) acc[j] += b * (double)a[j];
}

// Adds one tile to the four sums. Values at even and at odd positions are summed separately and the two
// halves added at the end: the same arithmetic with or without SSE2, in an order that never changes.
inline void add_tile(const float* wm, const float* wb, const double* ba, size_t n, double& num, double& den, double& dd, double& ww) {
    size_t j = 0;
    double t[4][2] = { { 0, 0 }, { 0, 0 }, { 0, 0 }, { 0, 0 } };
#if defined(_M_X64) || defined(__x86_64__)
    __m128d vnum = _mm_setzero_pd(), vden = vnum, vdd = vnum, vww = vnum;
    for (; j + 2 <= n; j += 2) {
        const __m128d m = _mm_cvtps_pd(_mm_castsi128_ps(_mm_loadl_epi64((const __m128i*)(wm + j))));
        const __m128d w = _mm_cvtps_pd(_mm_castsi128_ps(_mm_loadl_epi64((const __m128i*)(wb + j))));
        const __m128d u = _mm_loadu_pd(ba + j), d = _mm_sub_pd(m, w);
        vnum = _mm_add_pd(vnum, _mm_mul_pd(d, u));
        vden = _mm_add_pd(vden, _mm_mul_pd(u, u));
        vdd = _mm_add_pd(vdd, _mm_mul_pd(d, d));
        vww = _mm_add_pd(vww, _mm_mul_pd(w, w));
    }
    _mm_storeu_pd(t[0], vnum);
    _mm_storeu_pd(t[1], vden);
    _mm_storeu_pd(t[2], vdd);
    _mm_storeu_pd(t[3], vww);
#endif
    for (; j < n; ++j) {
        const double w = wb[j], d = (double)wm[j] - w, u = ba[j];
        t[0][j & 1] += d * u;
        t[1][j & 1] += u * u;
        t[2][j & 1] += d * d;
        t[3][j & 1] += w * w;
    }
    num += t[0][0] + t[0][1];
    den += t[1][0] + t[1][1];
    dd += t[2][0] + t[2][1];
    ww += t[3][0] + t[3][1];
}

// Rows [row0, row0 + count) for each range. The work is cut into tiles of 32 rows by 256 columns that fit
// the processor's cache together with their strip of A: decode both files' values, form B A, add to the
// sums. Everything is accumulated in double, in an order fixed by the shape alone, so the result does not
// depend on how many threads the census runs.
Sums measure(const Model& base, const Model& merged, const Model& ad, const Pair& p, const std::vector<std::pair<uint64_t, uint64_t>>& ranges) {
    constexpr size_t kBand = 256, kTileRows = 32, kTileCols = 256;
    const size_t r = (size_t)p.r, din = (size_t)p.d_in;
    std::vector<float> A(r * din);
    ad.read_f32(*p.A, 0, (uint64_t)r * din, A.data());
    std::vector<float> bf(kBand * r), wm(kTileRows * kTileCols), wb(kTileRows * kTileCols);
    std::vector<double> ba(kTileRows * kTileCols);
    Sums s;
    for (const auto& [row0, count] : ranges) {
        for (uint64_t done = 0; done < count; done += kBand) {  // a band of rows: read ahead, work, let go
            const size_t band = (size_t)std::min<uint64_t>(kBand, count - done);
            const uint64_t top = row0 + done;
            base.prefetch(*p.base, top * din, (uint64_t)band * din);
            merged.prefetch(*p.merged, top * din, (uint64_t)band * din);
            ad.read_f32(*p.B, top * r, (uint64_t)band * r, bf.data());
            for (size_t j0 = 0; j0 < din; j0 += kTileCols) {
                const size_t cols = std::min(kTileCols, din - j0);
                for (size_t i0 = 0; i0 < band; i0 += kTileRows) {
                    const size_t rows = std::min(kTileRows, band - i0);
                    for (size_t i = 0; i < rows; ++i) {
                        const uint64_t at = (top + i0 + i) * din + j0;
                        merged.read_f32(*p.merged, at, cols, wm.data() + i * cols);
                        base.read_f32(*p.base, at, cols, wb.data() + i * cols);
                        double* acc = ba.data() + i * cols;
                        std::fill(acc, acc + cols, 0.0);
                        const float* brow = bf.data() + (i0 + i) * r;
                        for (size_t k = 0; k < r; ++k) axpy(acc, A.data() + k * din + j0, (double)brow[k], cols);
                    }
                    add_tile(wm.data(), wb.data(), ba.data(), rows * cols, s.num, s.den, s.dd, s.ww);
                }
            }
            merged.release(*p.merged, top * din, (uint64_t)band * din);
            base.release(*p.base, top * din, (uint64_t)band * din);
            s.n += (uint64_t)band * din;
            s.rows += band;
        }
    }
    return s;
}

void judge(Pair& p, const Sums& s, double tol) {
    p.rows = s.rows;
    p.cls = "other";
    p.why = "";
    p.has_c = false;
    p.c = p.ratio = p.se = p.cos = p.ba_rel = p.diff_rel = 0;
    if (!std::isfinite(s.num) || !std::isfinite(s.den) || !std::isfinite(s.dd) || !std::isfinite(s.ww)) { p.why = "values not finite"; return; }
    p.ba_rel = s.ww > 0 ? std::sqrt(s.den / s.ww) : 0;
    p.diff_rel = s.ww > 0 ? std::sqrt(s.dd / s.ww) : 0;
    if (s.den == 0) { p.why = "the adapter's update for this matrix is zero"; return; }
    p.has_c = true;
    p.c = s.num / s.den;
    p.ratio = p.c / p.scale;
    const double resid = std::max(0.0, s.dd - s.num * s.num / s.den);
    p.se = s.n > 1 ? std::sqrt(resid / (double)(s.n - 1) / s.den) : 0;
    p.cos = s.dd > 0 ? s.num / std::sqrt(s.dd * s.den) : 0;
    if (p.se / std::fabs(p.scale) > tol) { p.why = "not resolved: the standard error of c is larger than the tolerance"; return; }
    if (std::fabs(p.ratio - 1.0) <= tol) p.cls = "merged";
    else if (std::fabs(p.ratio) <= tol) p.cls = "absent";
    else p.why = "the update is there at a scale that is not the adapter's";
}

// True when a sample decided nothing and every row should be read instead (README, "The row sample").
bool sample_missed(const Pair& p, const Sums& s, double tol) {
    if (!std::isfinite(s.num) || !std::isfinite(s.den) || !std::isfinite(s.dd)) return false;
    return s.den == 0 || (p.has_c && p.se / std::fabs(p.scale) > tol);
}

std::string signed3(double v) { return ssprintf("%+.3f", v); }

}  // namespace

Outcome run_census(const CensusArgs& a) {
    const Stopwatch sw;
    Outcome o;
    const char* verb = a.gate ? "gate" : "census";
    const int threads = clamp_threads(a.threads);
    if (a.base.empty() || a.adapter.empty() || a.merged.empty()) throw Fail("E_USAGE", std::string(verb) + " needs --base, --adapter and --merged");
    if (!(a.tol > 0) || !(a.tol < 0.5)) throw Fail("E_USAGE", "--tol must be above 0 and below 0.5 (it is a distance on c / scale)");
    if (!a.all_rows && a.rows == 0) throw Fail("E_USAGE", "--rows must be at least 1, or 'all'");
    if (a.has_scale && (a.scale == 0 || !std::isfinite(a.scale))) throw Fail("E_USAGE", "--scale must be a number other than 0");

    const Model ad = open_model(a.adapter);
    AdapterInfo info;
    std::vector<Pair> pairs = load_pairs(ad, a, info);
    const Model base = open_model(a.base);
    const Model merged = open_model(a.merged);

    // ---- find every matrix in the base and in the merged file; report all that cannot be found ----
    std::vector<std::string> bad;
    for (Pair& p : pairs) {
        std::string tried;
        p.base = resolve(base, p.target, tried);
        if (!p.base) { bad.push_back(p.module + ": no such weight in the base (looked for " + tried + ")"); continue; }
        p.merged = resolve(merged, p.target, tried);
        if (!p.merged) { bad.push_back(p.module + ": no such weight in the merged file (looked for " + tried + ")"); continue; }
        const std::vector<uint64_t> want = { p.d_out, p.d_in };
        if (p.base->shape != want || p.merged->shape != want) {
            bad.push_back(p.module + ": the adapter's update is " + shape_text(want) + ", but " + p.base->name + " in the base is " + shape_text(p.base->shape) +
                          " and " + p.merged->name + " in the merged file is " + shape_text(p.merged->shape));
            continue;
        }
        for (const Tensor* t : { p.base, p.merged })
            if (!dtype_info(t->dtype).decodable) {
                bad.push_back(p.module + ": " + t->name + " is stored as " + t->type_name + ", which this version cannot turn into numbers");
                break;
            }
    }
    if (!bad.empty())
        throw Fail("E_MAP", ssprintf("%zu of the adapter's %zu matrices cannot be measured; nothing was skipped, nothing was measured", bad.size(), pairs.size()), bad);

    std::sort(pairs.begin(), pairs.end(), [](const Pair& x, const Pair& y) {
        if (x.layer != y.layer) return x.layer < y.layer;
        if (x.kind != y.kind) return x.kind < y.kind;
        return x.module < y.module;
    });

    // ---- measure ----
    parallel_for(pairs.size(), threads, [&](size_t i) {
        Pair& p = pairs[i];
        const uint64_t want = a.all_rows ? p.d_out : std::min(a.rows, p.d_out);
        std::vector<std::pair<uint64_t, uint64_t>> ranges;
        if (want >= p.d_out) {
            ranges.emplace_back(0, p.d_out);
        } else {
            const uint64_t head = (want + 1) / 2, tail = want / 2;
            ranges.emplace_back(0, head);
            if (tail) ranges.emplace_back(p.d_out - tail, tail);
        }
        Sums s = measure(base, merged, ad, p, ranges);
        judge(p, s, a.tol);
        if (want < p.d_out && sample_missed(p, s, a.tol)) {
            s = measure(base, merged, ad, p, { { 0, p.d_out } });
            judge(p, s, a.tol);
        }
    });

    // ---- totals ----
    uint64_t n_merged = 0, n_absent = 0, n_other = 0, n_fallback = 0;
    double cm_lo = INFINITY, cm_hi = -INFINITY, ca_lo = INFINITY, ca_hi = -INFINITY;
    struct KindRow {
        std::string kind;
        uint64_t n = 0, merged = 0, absent = 0, other = 0;
        std::vector<double> c;
    };
    std::vector<KindRow> kinds;
    for (const Pair& p : pairs) {
        auto it = std::find_if(kinds.begin(), kinds.end(), [&](const KindRow& k) { return k.kind == p.kind; });
        if (it == kinds.end()) { kinds.push_back({}); it = kinds.end() - 1; it->kind = p.kind; }
        it->n++;
        if (p.has_c) it->c.push_back(p.c);
        if (p.cls[0] == 'm') { ++n_merged; it->merged++; cm_lo = std::min(cm_lo, p.c); cm_hi = std::max(cm_hi, p.c); }
        else if (p.cls[0] == 'a') { ++n_absent; it->absent++; ca_lo = std::min(ca_lo, p.c); ca_hi = std::max(ca_hi, p.c); }
        else { ++n_other; it->other++; }
        const uint64_t want = a.all_rows ? p.d_out : std::min(a.rows, p.d_out);
        if (p.rows > want) ++n_fallback;
        o.names.emplace_back(p.cls, p.merged->name);
    }
    const uint64_t require = a.has_require ? a.require : pairs.size();
    const bool pass = n_merged == require && n_other == 0;
    if (a.gate) o.exit_code = pass ? kExitOk : kExitNo;

    // ---- JSON ----
    JW j;
    j.begin_obj().ku("matrices", pairs.size());
    j.key("adapter").begin_obj().ks("style", info.style).ks("scale_source", info.scale_source);
    if (info.has_alpha && !a.has_scale) j.kn("alpha", info.alpha);
    if (info.has_r) j.ku("r", info.r);
    if (info.rslora) j.kb("rslora", true);
    if (info.uniform_scale) j.kn("scale", pairs[0].scale);
    else j.knull("scale");
    j.end_obj();
    j.kn("tolerance", a.tol);
    j.key("rows").begin_obj();
    if (a.all_rows) j.ks("requested", "all");
    else j.ku("requested", a.rows);
    j.ku("measured_on_all_rows_after_a_miss", n_fallback).end_obj();
    j.key("totals").begin_obj().ku("merged", n_merged).ku("absent", n_absent).ku("other", n_other).end_obj();
    auto range_json = [&](const char* key, uint64_t n, double lo, double hi) {
        if (n) j.key(key).begin_arr().num(lo).num(hi).end_arr();
        else j.knull(key);
    };
    range_json("c_merged", n_merged, cm_lo, cm_hi);
    range_json("c_absent", n_absent, ca_lo, ca_hi);
    j.key("by_kind").begin_arr();
    for (const KindRow& k : kinds) {
        j.begin_obj().ks("kind", k.kind).ku("n", k.n).ku("merged", k.merged).ku("absent", k.absent).ku("other", k.other);
        if (!k.c.empty()) j.kn("c_min", *std::min_element(k.c.begin(), k.c.end())).kn("c_median", median_of(k.c)).kn("c_max", *std::max_element(k.c.begin(), k.c.end()));
        j.end_obj();
    }
    j.end_arr();
    j.key("absent").begin_arr();
    for (const Pair& p : pairs)
        if (p.cls[0] == 'a') j.str(p.merged->name);
    j.end_arr();
    j.key("other").begin_arr();
    for (const Pair& p : pairs)
        if (p.cls[0] == 'o') {
            j.begin_obj().ks("name", p.merged->name).ks("why", p.why);
            if (p.has_c) j.kn("c", p.c).kn("ratio", p.ratio).kn("se", p.se);
            j.end_obj();
        }
    j.end_arr();
    if (a.gate) j.key("gate").begin_obj().ku("require", require).ku("merged", n_merged).ku("other", n_other).kb("pass", pass).end_obj();
    j.kb("records_listed", a.records);
    if (a.records) {
        j.key("records").begin_arr();
        for (const Pair& p : pairs) {
            j.begin_obj().ki("layer", p.layer).ks("kind", p.kind).ks("class", p.cls);
            if (p.has_c) j.kn("c", p.c).kn("ratio", p.ratio).kn("se", p.se).kn("cos", p.cos);
            else j.knull("c");
            if (*p.why) j.ks("why", p.why);
            j.kn("scale", p.scale).ku("r", p.r).ku("rows", p.rows);
            j.key("shape").begin_arr().u64(p.d_out).u64(p.d_in).end_arr();
            j.kn("ba_rel", p.ba_rel).kn("diff_rel", p.diff_rel);
            j.ks("adapter", p.module).ks("base", p.base->name).ks("base_type", p.base->type_name).ks("merged", p.merged->name).ks("merged_type", p.merged->type_name);
            j.end_obj();
        }
        j.end_arr();
    }
    j.end_obj();

    // ---- text ----
    std::string& x = o.text;
    x += ssprintf("base     %s  (%s)\n", path_slashes(a.base).c_str(), base.format == "gguf" ? "GGUF, dequantised" : "safetensors");
    x += ssprintf("adapter  %s  (%s)\n", path_slashes(a.adapter).c_str(), ad.format == "gguf" ? "GGUF run-time adapter" : "PEFT safetensors");
    x += ssprintf("merged   %s  (%s)\n", path_slashes(a.merged).c_str(), merged.format == "gguf" ? "GGUF" : "safetensors");
    std::string scale_txt;
    if (!info.uniform_scale) scale_txt = "scale as trained: varies by matrix";
    else if (a.has_scale) scale_txt = ssprintf("scale as trained: %.6g (--scale)", pairs[0].scale);
    else if (info.has_r) scale_txt = ssprintf("scale as trained: %.6g (alpha %.6g / %sr %llu)", pairs[0].scale, info.alpha, info.rslora ? "sqrt of " : "", (unsigned long long)info.r);
    else scale_txt = ssprintf("scale as trained: %.6g (alpha %.6g)", pairs[0].scale, info.alpha);
    x += ssprintf("%zu matrices; %s; tolerance %.6g on c / scale; rows %s of each matrix\n", pairs.size(), scale_txt.c_str(), a.tol,
                  a.all_rows ? "all" : ssprintf("%llu (first %llu, last %llu)", (unsigned long long)a.rows, (unsigned long long)((a.rows + 1) / 2),
                                                (unsigned long long)(a.rows / 2)).c_str());
    size_t kw = 5;
    for (const KindRow& k : kinds) kw = std::max(kw, k.kind.size());
    x += ssprintf("%-*s  %4s  %6s  %6s  %5s   %7s  %8s  %7s\n", (int)kw, "kind", "n", "merged", "absent", "other", "c min", "c median", "c max");
    for (const KindRow& k : kinds) {
        x += ssprintf("%-*s  %4llu  %6llu  %6llu  %5llu", (int)kw, k.kind.c_str(), (unsigned long long)k.n, (unsigned long long)k.merged,
                      (unsigned long long)k.absent, (unsigned long long)k.other);
        if (!k.c.empty())
            x += ssprintf("   %7s  %8s  %7s", signed3(*std::min_element(k.c.begin(), k.c.end())).c_str(), signed3(median_of(k.c)).c_str(),
                          signed3(*std::max_element(k.c.begin(), k.c.end())).c_str());
        x += "\n";
    }
    x += ssprintf("%-*s  %4zu  %6llu  %6llu  %5llu\n", (int)kw, "total", pairs.size(), (unsigned long long)n_merged, (unsigned long long)n_absent,
                  (unsigned long long)n_other);
    x += "c of the merged: " + (n_merged ? ssprintf("%.3f to %.3f", cm_lo, cm_hi) : std::string("none")) + ";  c of the absent: " +
         (n_absent ? ssprintf("%+.3f to %+.3f", ca_lo, ca_hi) : std::string("none")) + "\n";
    if (n_fallback) x += ssprintf("%llu matrices were measured on all rows because the row sample decided nothing\n", (unsigned long long)n_fallback);
    for (const Pair& p : pairs)
        if (p.cls[0] == 'o')
            x += ssprintf("other: %s  %s%s\n", p.merged->name.c_str(), p.has_c ? ssprintf("c %+.4f (c / scale %.4f, standard error %.4f): ", p.c, p.ratio, p.se).c_str() : "",
                          p.why);
    if (a.list) {
        x += "layer  kind              class    c         c/scale  std err  rows   merged file's tensor (storage type)\n";
        for (const Pair& p : pairs)
            x += ssprintf("%5lld  %-16s  %-7s  %s  %7.4f  %7.4f  %5llu  %s (%s)\n", p.layer, p.kind.c_str(), p.cls,
                          p.has_c ? ssprintf("%+8.4f", p.c).c_str() : "     n/a", p.ratio, p.se, (unsigned long long)p.rows, p.merged->name.c_str(),
                          p.merged->type_name.c_str());
    }
    std::vector<ReceiptInput> inputs;
    add_inputs(inputs, "base", base);
    add_inputs(inputs, "adapter", ad);
    if (info.has_config) inputs.push_back(info.config);
    add_inputs(inputs, "merged", merged);
    seal(o, verb, j.text(), inputs, sw.ms(), threads);
    x += ssprintf("%zu matrices in ", pairs.size()) + cost_text(sw.ms(), threads) + "\n";
    if (a.gate) {
        if (pass)
            x += ssprintf("GATE PASS: %llu of %zu matrices merged at the adapter's scale, none other (required: %llu)\n", (unsigned long long)n_merged, pairs.size(),
                          (unsigned long long)require);
        else
            x += ssprintf("GATE FAIL: %llu merged, %llu absent, %llu other, of %zu matrices (required: %llu merged, 0 other)\n", (unsigned long long)n_merged,
                          (unsigned long long)n_absent, (unsigned long long)n_other, pairs.size(), (unsigned long long)require);
    }
    return o;
}

}  // namespace assay
