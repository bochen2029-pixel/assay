// assay · selftest.cpp - `assay --selftest`: everything the tool promises, checked on files it writes itself.
// No model file is needed. It writes small synthetic safetensors and GGUF files to a folder under tmp/
// (next to assay.exe, or --tmp DIR), runs the readers, the decoders, the verbs and the MCP handler on
// them, and deletes the folder.
//
// Where the expected values come from:
//   - decoders: SHA-256 digests of 2,048 pseudo-random blocks per storage type, decoded by gguf-py and by
//     the compiled C reference of llama.cpp b9627 (tests/oracle/dequant_digests.py; both agreed bit for bit);
//   - half-precision: every one of the 65,536 patterns against plain arithmetic (ldexp);
//   - the scale estimate: merges planted here at a known scale, through this file's own simple quantisers
//     (written from the format description, not from the decoders);
//   - gate's exit codes: assay.exe run as a child process, as a merge script would run it.
#include <cmath>
#include <cstdio>
#include <functional>

#include "dequant.h"
#include "model.h"
#include "os.h"
#include "util.h"
#include "verbs.h"

namespace assay {

std::string mcp_handle(const std::string& line);  // mcp.cpp

namespace {

// ======================================================================
// reporting
// ======================================================================
int g_fails = 0, g_checks = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    printf("  %s %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_fails;
}
void section(const char* title) { printf("%s\n", title); }

// ======================================================================
// pseudo-random bytes: splitmix64, the same generator as tests/oracle/dequant_digests.py
// ======================================================================
struct SplitMix {
    uint64_t state;
    explicit SplitMix(uint64_t seed) : state(seed) {}
    uint64_t next() {
        state += 0x9E3779B97F4A7C15ull;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float uniform() { return (float)((double)(next() >> 11) * (1.0 / 9007199254740992.0) * 2.0 - 1.0); }  // [-1, 1)
};
std::vector<uint8_t> splitmix_bytes(uint64_t seed, size_t n) {
    std::vector<uint8_t> out((n + 7) / 8 * 8);
    SplitMix g(seed);
    for (size_t i = 0; i < out.size(); i += 8) {
        const uint64_t v = g.next();
        memcpy(out.data() + i, &v, 8);
    }
    out.resize(n);
    return out;
}

// ======================================================================
// encoders (selftest only: assay proper never writes a model file)
// ======================================================================
uint16_t f32_to_f16(float f) {  // round to nearest, ties to even
    uint32_t x;
    memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int exp = (int)((x >> 23) & 0xFF) - 127;
    uint32_t man = x & 0x7FFFFFu;
    if (exp == 128) return (uint16_t)(sign | 0x7C00u | (man ? 0x200u : 0u));
    if (exp > 15) return (uint16_t)(sign | 0x7C00u);
    if (exp >= -14) {
        uint32_t h = ((uint32_t)(exp + 15) << 10) | (man >> 13);
        const uint32_t rem = man & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
        return (uint16_t)(sign | h);
    }
    if (exp < -25) return (uint16_t)sign;
    man |= 0x800000u;
    const int shift = -exp - 1;
    uint32_t h = man >> shift;
    const uint32_t rem = man & ((1u << shift) - 1u), halfway = 1u << (shift - 1);
    if (rem > halfway || (rem == halfway && (h & 1u))) ++h;
    return (uint16_t)(sign | h);
}
uint16_t f32_to_bf16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    x += 0x7FFFu + ((x >> 16) & 1u);
    return (uint16_t)(x >> 16);
}
int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

// block_q8_0: half d; int8 qs[32]
void enc_q8_0(const float* x, uint8_t* out) {
    float amax = 0;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
    const uint16_t h = f32_to_f16(amax / 127.0f);
    const float d = f16_to_f32(h);
    memcpy(out, &h, 2);
    for (int i = 0; i < 32; ++i) out[2 + i] = (uint8_t)(int8_t)clampi(d > 0 ? (int)std::lround(x[i] / d) : 0, -127, 127);
}

// Q4_K (bits = 4) and Q5_K (bits = 5): eight sub-blocks of 32, each y = d*sc*q - dmin*m with 6-bit sc and m.
void enc_q45_k(const float* x, uint8_t* out, int bits) {
    const int qmax = (1 << bits) - 1;
    float scale[8], offs[8], smax = 0, omax = 0;
    for (int j = 0; j < 8; ++j) {
        float lo = 0, hi = 0;
        for (int l = 0; l < 32; ++l) {
            lo = std::min(lo, x[32 * j + l]);
            hi = std::max(hi, x[32 * j + l]);
        }
        scale[j] = (hi - lo) / (float)qmax;
        offs[j] = -lo;
        smax = std::max(smax, scale[j]);
        omax = std::max(omax, offs[j]);
    }
    const uint16_t hd = f32_to_f16(smax / 63.0f), hm = f32_to_f16(omax / 63.0f);
    const float d = f16_to_f32(hd), dm = f16_to_f32(hm);
    uint8_t sc[8], mn[8], q[256];
    for (int j = 0; j < 8; ++j) {
        sc[j] = (uint8_t)clampi(d > 0 ? (int)std::ceil(scale[j] / d) : 0, 0, 63);
        mn[j] = (uint8_t)clampi(dm > 0 ? (int)std::lround(offs[j] / dm) : 0, 0, 63);
        const float step = d * (float)sc[j], off = dm * (float)mn[j];
        for (int l = 0; l < 32; ++l) q[32 * j + l] = (uint8_t)clampi(step > 0 ? (int)std::lround((x[32 * j + l] + off) / step) : 0, 0, qmax);
    }
    const size_t total = bits == 5 ? 176 : 144;
    memset(out, 0, total);
    memcpy(out, &hd, 2);
    memcpy(out + 2, &hm, 2);
    uint8_t* s = out + 4;
    for (int j = 0; j < 4; ++j) {
        s[j] = (uint8_t)(sc[j] | ((sc[j + 4] >> 4) << 6));
        s[j + 4] = (uint8_t)(mn[j] | ((mn[j + 4] >> 4) << 6));
        s[j + 8] = (uint8_t)((sc[j + 4] & 0xF) | ((mn[j + 4] & 0xF) << 4));
    }
    uint8_t* qh = out + 16;                          // Q5_K only
    uint8_t* qs = out + (bits == 5 ? 48 : 16);
    for (int p = 0; p < 4; ++p)
        for (int l = 0; l < 32; ++l) {
            const uint8_t a = q[64 * p + l], b = q[64 * p + 32 + l];
            qs[32 * p + l] = (uint8_t)((a & 0xF) | ((b & 0xF) << 4));
            if (bits == 5) {
                if (a >> 4) qh[l] = (uint8_t)(qh[l] | (1u << (2 * p)));
                if (b >> 4) qh[l] = (uint8_t)(qh[l] | (2u << (2 * p)));
            }
        }
}

// block_q6_K: sixteen sub-blocks of 16, each y = d*sc*q with int8 sc and q in [-32, 31].
void enc_q6_k(const float* x, uint8_t* out) {
    float w[16], wmax = 0;
    for (int j = 0; j < 16; ++j) {
        float amax = 0;
        for (int l = 0; l < 16; ++l) amax = std::max(amax, std::fabs(x[16 * j + l]));
        w[j] = amax / 31.0f;
        wmax = std::max(wmax, w[j]);
    }
    const uint16_t h = f32_to_f16(wmax / 127.0f);
    const float d = f16_to_f32(h);
    uint8_t q[256];
    int8_t sc[16];
    for (int j = 0; j < 16; ++j) {
        sc[j] = (int8_t)clampi(d > 0 ? (int)std::ceil(w[j] / d) : 0, 0, 127);
        const float step = d * (float)sc[j];
        for (int l = 0; l < 16; ++l) q[16 * j + l] = (uint8_t)(clampi(step > 0 ? (int)std::lround(x[16 * j + l] / step) : 0, -32, 31) + 32);
    }
    memset(out, 0, 210);
    uint8_t* ql = out;
    uint8_t* qh = out + 128;
    for (int n = 0; n < 2; ++n)
        for (int l = 0; l < 32; ++l) {
            const uint8_t q1 = q[n * 128 + l], q2 = q[n * 128 + l + 32], q3 = q[n * 128 + l + 64], q4 = q[n * 128 + l + 96];
            ql[n * 64 + l] = (uint8_t)((q1 & 0xF) | ((q3 & 0xF) << 4));
            ql[n * 64 + l + 32] = (uint8_t)((q2 & 0xF) | ((q4 & 0xF) << 4));
            qh[n * 32 + l] = (uint8_t)((q1 >> 4) | ((q2 >> 4) << 2) | ((q3 >> 4) << 4) | ((q4 >> 4) << 6));
        }
    memcpy(out + 192, sc, 16);
    memcpy(out + 208, &h, 2);
}

// A whole tensor's values into stored bytes.
std::vector<uint8_t> encode(DType t, const std::vector<float>& v) {
    const DTypeInfo& info = dtype_info(t);
    std::vector<uint8_t> out(v.size() / info.block_elems * info.block_bytes);
    switch (t) {
        case DType::F32: memcpy(out.data(), v.data(), out.size()); break;
        case DType::F16:
            for (size_t i = 0; i < v.size(); ++i) { const uint16_t h = f32_to_f16(v[i]); memcpy(out.data() + 2 * i, &h, 2); }
            break;
        case DType::BF16:
            for (size_t i = 0; i < v.size(); ++i) { const uint16_t h = f32_to_bf16(v[i]); memcpy(out.data() + 2 * i, &h, 2); }
            break;
        case DType::Q8_0:
            for (size_t b = 0; b < v.size() / 32; ++b) enc_q8_0(v.data() + 32 * b, out.data() + 34 * b);
            break;
        case DType::Q4_K:
            for (size_t b = 0; b < v.size() / 256; ++b) enc_q45_k(v.data() + 256 * b, out.data() + 144 * b, 4);
            break;
        case DType::Q5_K:
            for (size_t b = 0; b < v.size() / 256; ++b) enc_q45_k(v.data() + 256 * b, out.data() + 176 * b, 5);
            break;
        case DType::Q6_K:
            for (size_t b = 0; b < v.size() / 256; ++b) enc_q6_k(v.data() + 256 * b, out.data() + 210 * b);
            break;
        default: throw Fail("E_INTERNAL", "selftest has no encoder for this type");
    }
    return out;
}
uint32_t gguf_id(DType t) {
    switch (t) {
        case DType::F32: return 0;
        case DType::F16: return 1;
        case DType::Q8_0: return 8;
        case DType::Q4_K: return 12;
        case DType::Q5_K: return 13;
        case DType::Q6_K: return 14;
        case DType::BF16: return 30;
        default: return 9999;
    }
}

// ======================================================================
// file writers
// ======================================================================
struct StTensor {
    std::string name, dtype;
    std::vector<uint64_t> shape;
    std::vector<uint8_t> data;
};
// The data is laid out in the order given; the JSON header lists the tensors in the reverse order, because
// a header's order is the writer's choice and a reader must not take it for the file order.
std::vector<uint8_t> build_safetensors(const std::vector<StTensor>& ts, bool with_meta) {
    std::vector<uint64_t> offs;
    uint64_t off = 0;
    for (const StTensor& t : ts) {
        offs.push_back(off);
        off += t.data.size();
    }
    JW j;
    j.begin_obj();
    if (with_meta) j.key("__metadata__").begin_obj().ks("format", "pt").end_obj();
    for (size_t i = ts.size(); i-- > 0;) {
        const StTensor& t = ts[i];
        j.key(t.name).begin_obj().ks("dtype", t.dtype);
        j.key("shape").begin_arr();
        for (const uint64_t d : t.shape) j.u64(d);
        j.end_arr();
        j.key("data_offsets").begin_arr().u64(offs[i]).u64(offs[i] + t.data.size()).end_arr().end_obj();
    }
    j.end_obj();
    std::string h = j.take();
    while ((8 + h.size()) % 8) h += ' ';  // writers pad the header with spaces
    std::vector<uint8_t> out(8);
    const uint64_t n = h.size();
    memcpy(out.data(), &n, 8);
    out.insert(out.end(), h.begin(), h.end());
    for (const StTensor& t : ts) out.insert(out.end(), t.data.begin(), t.data.end());
    return out;
}

struct Buf {
    std::vector<uint8_t> b;
    template <class T>
    Buf& put(T v) {
        const uint8_t* p = (const uint8_t*)&v;
        b.insert(b.end(), p, p + sizeof(T));
        return *this;
    }
    Buf& str(const std::string& s) {
        put<uint64_t>(s.size());
        b.insert(b.end(), s.begin(), s.end());
        return *this;
    }
};
struct GgKV {
    std::string key;
    uint32_t type;
    std::vector<uint8_t> payload;
};
template <class T>
GgKV kv_scalar(const std::string& key, uint32_t type, T v) {
    Buf b;
    b.put<T>(v);
    return { key, type, b.b };
}
GgKV kv_str(const std::string& key, const std::string& v) {
    Buf b;
    b.str(v);
    return { key, 8, b.b };
}
struct GgTensor {
    std::string name;
    std::vector<uint64_t> shape;  // outermost first; the writer stores it reversed, as GGUF does
    DType type;
    std::vector<uint8_t> data;
    uint32_t raw_type = 0xFFFFFFFFu;  // a type id to write instead (negative tests)
};
std::vector<uint8_t> build_gguf(const std::vector<GgKV>& kvs, const std::vector<GgTensor>& ts, uint32_t alignment = 32, uint32_t version = 3) {
    Buf b;
    b.put<uint32_t>(0x46554747u).put<uint32_t>(version).put<uint64_t>(ts.size()).put<uint64_t>(kvs.size());
    for (const GgKV& kv : kvs) {
        b.str(kv.key).put<uint32_t>(kv.type);
        b.b.insert(b.b.end(), kv.payload.begin(), kv.payload.end());
    }
    uint64_t off = 0;
    std::vector<uint64_t> offs;
    for (const GgTensor& t : ts) {
        b.str(t.name).put<uint32_t>((uint32_t)t.shape.size());
        for (size_t i = t.shape.size(); i-- > 0;) b.put<uint64_t>(t.shape[i]);
        b.put<uint32_t>(t.raw_type != 0xFFFFFFFFu ? t.raw_type : gguf_id(t.type)).put<uint64_t>(off);
        offs.push_back(off);
        off += t.data.size();
        if (off % alignment) off += alignment - off % alignment;
    }
    while (b.b.size() % alignment) b.b.push_back(0);
    const size_t data0 = b.b.size();
    for (size_t i = 0; i < ts.size(); ++i) {
        b.b.resize(data0 + (size_t)offs[i], 0);
        b.b.insert(b.b.end(), ts[i].data.begin(), ts[i].data.end());
    }
    return b.b;
}
void save(const std::string& path, const std::vector<uint8_t>& bytes) { write_file(path, bytes.data(), bytes.size()); }
void save(const std::string& path, const std::string& text) { write_file(path, text.data(), text.size()); }

// ======================================================================
// small helpers for the checks
// ======================================================================
// Walks a parsed answer: a key, or "#3" for the fourth item of an array. Null when anything is missing, so a
// wrong answer fails its check instead of crashing the selftest.
const JV* dig(const JV& root, std::initializer_list<const char*> path) {
    const JV* v = &root;
    for (const char* k : path) {
        if (!v) return nullptr;
        if (k[0] == '#') {
            const size_t i = (size_t)atoi(k + 1);
            v = v->is_arr() && i < v->arr.size() ? &v->arr[i] : nullptr;
        } else {
            v = v->get(k);
        }
    }
    return v;
}
double num_at(const JV& root, std::initializer_list<const char*> path, double fallback = -12345.0) {
    const JV* v = dig(root, path);
    return v && v->is_num() ? v->num : fallback;
}
std::string str_at(const JV& root, std::initializer_list<const char*> path) {
    const JV* v = dig(root, path);
    return v && v->is_str() ? v->s : std::string("<missing>");
}
bool bool_at(const JV& root, std::initializer_list<const char*> path, bool fallback) {
    const JV* v = dig(root, path);
    return v && v->t == JV::Bool ? v->b : fallback;
}
const std::vector<JV>& arr_at(const JV& root, std::initializer_list<const char*> path) {
    static const std::vector<JV> none;
    const JV* v = dig(root, path);
    return v && v->is_arr() ? v->arr : none;
}
bool parse(const std::string& json, JV& out) {
    std::string err;
    return jparse(json, out, err);
}
// Runs something that must fail on purpose; returns the failure's code ("" when it did not fail).
std::string fail_code(const std::function<void()>& fn) {
    try {
        fn();
    } catch (const Fail& f) {
        return f.code;
    } catch (...) {
        return "other exception";
    }
    return "";
}
Outcome census(const CensusArgs& a) {
    try {
        return run_census(a);
    } catch (const Fail& f) {
        return error_outcome(a.gate ? "gate" : "census", f);
    }
}

// The oracle digests: generated by tests/oracle/dequant_digests.py (gguf-py and ggml-base.dll of llama.cpp b9627).
struct Digest {
    DType type;
    uint32_t ggml_id;
    std::vector<int> half_fields;  // offsets of the half-precision scale fields inside a block
    const char* sha256;
    uint32_t first[4];
};
const Digest kDigests[] = {
    { DType::Q4_0, 2, { 0 }, "449571345250d766c0e6ffc95709e0f619673ae6f747c84b7f7df8f6d144123b", { 0xbf9fa000, 0xc01fa000, 0xc08bac00, 0x408bac00 } },
    { DType::Q4_1, 3, { 0, 2 }, "75ffc7e07927faf62c72332bc43f8743b34fe1df35f48edff367fd55238bf760", { 0x388cc000, 0x4009411a, 0x40b7008d, 0x40e4c08d } },
    { DType::Q5_0, 6, { 0 }, "89409d6d61e7b0158294007b2133cdb3dc927bfefeb06b991a12c57edf902ec5", { 0x80000000, 0x3f230200, 0x3e7ac800, 0x3e167800 } },
    { DType::Q5_1, 7, { 0, 2 }, "1197910c1c8f90a3861c33a32652d27aded2c3b8739375427efc518b087616de", { 0xbb9df300, 0xbbae8200, 0xbb4d8200, 0xbb6ea000 } },
    { DType::Q8_0, 8, { 0 }, "6482e9264e8895472ab1ed678fec5bdfe0bf2d8b9d5482c4f12ddc00ec3483b9", { 0x429fd800, 0xc2cb7000, 0xc21fd800, 0xc1bce800 } },
    { DType::Q2_K, 10, { 80, 82 }, "3c063cf5f0f330f9d829866d97f40cf7f877a98c3e5aa63573f269ac785952bd", { 0xbdf97380, 0xbac4e000, 0xbac4e000, 0xbdf97380 } },
    { DType::Q3_K, 11, { 108 }, "59e6b21d34274342ff8b5c08e3cd7950aa4ebda3b6c2a1912af7eaf4fcf39872", { 0xc164ec00, 0x00000000, 0xc1e4ec00, 0xc1abb100 } },
    { DType::Q4_K, 12, { 0, 2 }, "bf4860f8b54055e15e1e15e0fc2ade6c433f873241bf50978fc4a5fe2818673f", { 0x3e291580, 0x3ebc85c0, 0x3f34e960, 0x3f463de0 } },
    { DType::Q5_K, 13, { 0, 2 }, "13dd6e896590e8e416ec2d9078478db4e7963dac2f9d4633a934c7761b3a4441", { 0xbfb1b6a0, 0xbf9b74a0, 0xbfa3cd60, 0xbfac2620 } },
    { DType::Q6_K, 14, { 208 }, "42ef5bfde4e08ac275495369ea4c51cef80ffd8b37aa419a854366d7e5e790cc", { 0xbec01700, 0xbec01700, 0xbfc01700, 0xc0701cc0 } },
};
constexpr const char* kF16Digest = "680bbc22915f61aa1bbfc7265bc3882a6aa42d299bfd2c571807196e5544de2e";   // the 63,490 patterns that are not NaN
constexpr const char* kBf16Digest = "9207d7eb28680a098c73dbe536d1ff7b94311dc417b9a385e0af6660683e93ca";  // all 65,536 patterns
constexpr size_t kDigestBlocks = 2048;

std::vector<uint8_t> oracle_blocks(const Digest& d) {
    const size_t bb = dtype_info(d.type).block_bytes;
    std::vector<uint8_t> raw = splitmix_bytes(1000 + d.ggml_id, kDigestBlocks * bb);
    for (size_t b = 0; b < kDigestBlocks; ++b)
        for (const int off : d.half_fields) raw[b * bb + (size_t)off + 1] &= 0xBF;  // finite scales, as in the oracle script
    return raw;
}

// ======================================================================
// 1. foundations
// ======================================================================
void test_foundations() {
    section("foundations");
    check(sha256_hex(std::string_view("abc")) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "sha256 of \"abc\" (FIPS 180-4 example)");
    check(sha256_hex(std::string_view("")) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "sha256 of the empty string");
    check(sha256_hex(std::string_view("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")) ==
              "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
          "sha256 of the 448-bit FIPS example");
    {
        Sha256 h;
        const std::string a(1000, 'a');
        for (int i = 0; i < 1000; ++i) h.update(a.data(), a.size());
        check(h.hex() == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0", "sha256 of one million 'a', fed in pieces");
    }
    {
        JV v;
        std::string err;
        const bool ok = jparse(R"j( {"a":[1,2.5,-3e2,true,false,null],"s":"x\né😀\"","big":18446744073709551615,"o":{}} )j", v, err);
        uint64_t big = 0;
        check(ok && arr_at(v, { "a" }).size() == 6 && num_at(v, { "a", "#2" }) == -300.0 && str_at(v, { "s" }) == "x\n\xC3\xA9\xF0\x9F\x98\x80\"" &&
                  dig(v, { "big" }) && dig(v, { "big" })->as_u64(big) && big == 18446744073709551615ull,
              "JSON: values, escapes, surrogate pairs, a 64-bit integer read exactly");
        check(!jparse(R"j({"a":1,"a":2})j", v, err), "JSON: a duplicate key is refused");
        check(!jparse("{\"a\":1} x", v, err) && !jparse("{\"a\":01}", v, err) && !jparse("[1,]", v, err) && !jparse("\"abc", v, err), "JSON: malformed text is refused");
        std::string deep(100, '[');
        check(!jparse(deep, v, err), "JSON: nesting 100 deep is refused, not followed");
        JW w;
        w.begin_obj().ks("name", std::string("a\"b\\c\x01\xFF", 7)).kn("x", 0.1).kn("nan", std::nan("")).ku("n", 18446744073709551615ull).kb("t", true);
        w.key("arr").begin_arr().num(1.5).str("z").end_arr().end_obj();
        check(w.text() == "{\"name\":\"a\\\"b\\\\c\\u0001\xEF\xBF\xBD\",\"x\":0.1,\"nan\":null,\"n\":18446744073709551615,\"t\":true,\"arr\":[1.5,\"z\"]}",
              "JSON writer: escapes, an invalid UTF-8 byte becomes U+FFFD, shortest numbers, NaN is null");
        check(jparse(w.text(), v, err) && num_at(v, { "x" }) == 0.1, "JSON writer output parses back");
    }
    {
        // every half-precision pattern against plain arithmetic
        size_t bad = 0, nan_bad = 0;
        std::vector<float> finite;
        finite.reserve(65536);
        for (uint32_t h = 0; h < 65536; ++h) {
            const float got = f16_to_f32((uint16_t)h);
            const int exp = (int)((h >> 10) & 0x1F), man = (int)(h & 0x3FF);
            if (exp == 31 && man != 0) {
                if (!std::isnan(got)) ++nan_bad;
                continue;
            }
            double want;
            if (exp == 31) want = INFINITY;
            else if (exp == 0) want = std::ldexp((double)man, -24);
            else want = std::ldexp(1.0 + man / 1024.0, exp - 15);
            if (h & 0x8000u) want = -want;
            if ((double)got != want || std::signbit(got) != std::signbit(want)) ++bad;
            finite.push_back(got);
            if (f32_to_f16(got) != (uint16_t)h) ++bad;
        }
        check(bad == 0 && nan_bad == 0, "half to float: all 65,536 patterns equal 2^(e-15) * (1 + m/1024), and convert back");
        check(sha256_hex(finite.data(), finite.size() * 4) == kF16Digest, "half to float: digest of all non-NaN patterns equals gguf-py and the C reference");
        std::vector<float> b(65536);
        for (uint32_t h = 0; h < 65536; ++h) b[h] = bf16_to_f32((uint16_t)h);
        check(sha256_hex(b.data(), b.size() * 4) == kBf16Digest, "bfloat16 to float: digest of all 65,536 patterns equals gguf-py and the C reference");
        check(bf16_to_f32(0x3FC0) == 1.5f && f32_to_bf16(1.5f) == 0x3FC0, "bfloat16: 1.5 both ways");
    }
}

// ======================================================================
// 2. decoders on whole blocks
// ======================================================================
void test_decoders() {
    section("decoders, whole blocks against the reference (2,048 pseudo-random blocks per type)");
    for (const Digest& d : kDigests) {
        const DTypeInfo& info = dtype_info(d.type);
        const std::vector<uint8_t> raw = oracle_blocks(d);
        std::vector<float> out(kDigestBlocks * info.block_elems);
        decode_blocks(d.type, raw.data(), kDigestBlocks, out.data());
        uint32_t first[4];
        memcpy(first, out.data(), 16);
        const bool first_ok = memcmp(first, d.first, 16) == 0;
        check(first_ok && sha256_hex(out.data(), out.size() * 4) == d.sha256,
              ssprintf("%-5s %zu values bit-identical to gguf-py and to llama.cpp's compiled dequantize_row", info.name, out.size()));
    }
    {
        // the check itself must be able to fail: one flipped bit in one block has to change the digest
        const Digest& d = kDigests[8];  // Q5_K
        std::vector<uint8_t> raw = oracle_blocks(d);
        raw[1000 * 176 + 60] ^= 0x10;
        std::vector<float> out(kDigestBlocks * 256);
        decode_blocks(d.type, raw.data(), kDigestBlocks, out.data());
        check(d.type == DType::Q5_K && sha256_hex(out.data(), out.size() * 4) != d.sha256, "one flipped bit in one of the 2,048 Q5_K blocks changes the digest (the check can fail)");
    }
    check(fail_code([] { float y[256]; const uint8_t x[512] = {}; decode_blocks(DType::IQ4_XS, x, 1, y); }) == "E_TYPE",
          "a storage type without a decoder is an error, not a guess");

    section("decoders against this file's own encoders (round trip within the quantisation step)");
    SplitMix g(42);
    std::vector<float> x(256 * 64);
    for (float& v : x) v = g.uniform() * 0.05f + 0.01f;
    const struct { DType t; double max_rel; } cases[] = { { DType::Q8_0, 0.006 }, { DType::Q6_K, 0.03 }, { DType::Q5_K, 0.06 }, { DType::Q4_K, 0.12 }, { DType::F16, 1e-3 }, { DType::BF16, 5e-3 } };
    for (const auto& c : cases) {
        const std::vector<uint8_t> enc = encode(c.t, x);
        std::vector<float> y(x.size());
        decode_blocks(c.t, enc.data(), x.size() / dtype_info(c.t).block_elems, y.data());
        double dd = 0, xx = 0;
        for (size_t i = 0; i < x.size(); ++i) {
            dd += ((double)y[i] - x[i]) * ((double)y[i] - x[i]);
            xx += (double)x[i] * x[i];
        }
        const double rel = std::sqrt(dd / xx);
        check(rel > 0 && rel < c.max_rel, ssprintf("%-5s encode then decode: relative error %.4f (limit %.3f)", dtype_info(c.t).name, rel, c.max_rel));
    }
}

// ======================================================================
// 3. files
// ======================================================================
std::vector<float> ramp(size_t n, float start, float step) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = start + step * (float)i;
    return v;
}

void test_files(const std::string& dir) {
    section("safetensors");
    const std::vector<float> a = ramp(24, -1.0f, 0.125f), b = ramp(6, 0.5f, 0.25f), c = ramp(8, -2.0f, 0.5f);
    const std::string st = path_join(dir, "plain.safetensors");
    {
        // the header lists tensors in an order that is not the data order: file order must win
        std::vector<StTensor> ts = { { "w.f32", "F32", { 4, 6 }, encode(DType::F32, a) }, { "w.f16", "F16", { 2, 3 }, encode(DType::F16, b) },
                                     { "w.bf16", "BF16", { 8 }, encode(DType::BF16, c) }, { "ids", "I64", { 2 }, std::vector<uint8_t>(16, 7) },
                                     { "scalar", "F32", {}, encode(DType::F32, { 3.5f }) } };
        save(st, build_safetensors(ts, true));
        const Model m = open_model(st);
        check(m.format == "safetensors" && m.tensors.size() == 5 && m.files.size() == 1, "one file: format and tensor count");
        const Tensor* t = m.find("w.f32");
        check(t && t->shape == std::vector<uint64_t>{ 4, 6 } && t->dtype == DType::F32 && t->nbytes == 96 && t->elems == 24, "F32 tensor: shape, type, size");
        std::vector<float> got(24);
        if (t) m.read_f32(*t, 0, 24, got.data());
        check(got == a, "F32 values read back exactly");
        t = m.find("w.f16");
        std::vector<float> got2(4);
        if (t) m.read_f32(*t, 2, 4, got2.data());
        check(t && t->dtype == DType::F16 && got2 == std::vector<float>(b.begin() + 2, b.end()), "F16 values, a range that starts inside the tensor");
        t = m.find("w.bf16");
        std::vector<float> got3(8);
        if (t) m.read_f32(*t, 0, 8, got3.data());
        check(t && t->dtype == DType::BF16 && got3 == c, "BF16 values read back exactly");
        t = m.find("scalar");
        check(t && t->shape.empty() && t->elems == 1, "a scalar tensor (empty shape) holds one value");
        t = m.find("ids");
        check(t && t->type_name == "I64" && fail_code([&] { float y[2]; m.read_f32(*t, 0, 2, y); }) == "E_TYPE", "an I64 tensor is listed, and asking for its values is an error");
        check(m.meta.size() == 1 && m.meta[0].key == "format" && m.meta[0].value == "pt", "__metadata__ is read");
        check(m.files[0].header_bytes % 8 == 0 && m.files[0].header_sha256 == sha256_hex(m.files[0].map->data(), (size_t)m.files[0].header_bytes),
              "header region = 8 bytes + JSON (space padded), hashed");
        check(m.tensors.size() == 5 && m.tensors[0].name == "w.f32" && m.tensors[4].name == "scalar" && m.tensors[1].offset > m.tensors[0].offset,
              "tensors are listed in file order, whatever order the header names them in");
    }
    {
        std::vector<uint8_t> bytes = build_safetensors({ { "w", "F32", { 4, 6 }, encode(DType::F32, a) } }, false);
        std::vector<uint8_t> cut(bytes.begin(), bytes.end() - 10);
        save(path_join(dir, "cut.safetensors"), cut);
        check(fail_code([&] { open_model(path_join(dir, "cut.safetensors")); }) == "E_FORMAT", "a truncated safetensors file is refused");
        std::vector<uint8_t> big = bytes;
        const uint64_t huge = 1ull << 40;
        memcpy(big.data(), &huge, 8);
        save(path_join(dir, "biglen.safetensors"), big);
        check(fail_code([&] { open_model(path_join(dir, "biglen.safetensors")); }) == "E_FORMAT", "a header length larger than the file is refused");
        save(path_join(dir, "wrongsize.safetensors"), build_safetensors({ { "w", "F32", { 5, 6 }, encode(DType::F32, a) } }, false));
        check(fail_code([&] { open_model(path_join(dir, "wrongsize.safetensors")); }) == "E_FORMAT", "a tensor whose bytes do not match shape x dtype is refused");
        save(path_join(dir, "junk.bin"), std::string("this is not a model file at all, just text"));
        check(fail_code([&] { open_model(path_join(dir, "junk.bin")); }) == "E_FORMAT", "a file that is neither format is refused");
        save(path_join(dir, "empty.bin"), std::string());
        check(fail_code([&] { open_model(path_join(dir, "empty.bin")); }) == "E_FORMAT", "an empty file is refused");
        check(fail_code([&] { open_model(path_join(dir, "no_such_file.gguf")); }) == "E_OPEN", "a missing file is an open error");
    }

    section("GGUF");
    const std::string gg = path_join(dir, "plain.gguf");
    SplitMix g(7);
    std::vector<float> q(2 * 384);  // 2 rows of 384: three Q5_K blocks, so the second row starts inside a block
    for (float& v : q) v = g.uniform() * 0.1f;
    const std::vector<uint8_t> q_enc = encode(DType::Q5_K, q);
    {
        Buf arr;
        arr.put<uint32_t>(5).put<uint64_t>(4).put<int32_t>(11).put<int32_t>(11).put<int32_t>(10).put<int32_t>(0);
        Buf strs;
        strs.put<uint32_t>(8).put<uint64_t>(40);
        for (int i = 0; i < 40; ++i) strs.str("tok" + std::to_string(i));
        std::vector<GgKV> kvs = { kv_str("general.architecture", "testarch"),
                                  kv_scalar<uint32_t>("general.alignment", 4, 64),
                                  kv_scalar<uint8_t>("t.u8", 0, 200),
                                  kv_scalar<int8_t>("t.i8", 1, -5),
                                  kv_scalar<uint16_t>("t.u16", 2, 65000),
                                  kv_scalar<int16_t>("t.i16", 3, -300),
                                  kv_scalar<int32_t>("t.i32", 5, -70000),
                                  kv_scalar<float>("t.f32", 6, 0.25f),
                                  kv_scalar<uint8_t>("t.bool", 7, 1),
                                  kv_scalar<uint64_t>("t.u64", 10, 1ull << 40),
                                  kv_scalar<int64_t>("t.i64", 11, -(1ll << 40)),
                                  kv_scalar<double>("t.f64", 12, 1e-7),
                                  { "t.arr", 9, arr.b },
                                  { "t.tokens", 9, strs.b },
                                  kv_str("t.long", std::string(600, 'x')) };
        std::vector<GgTensor> ts = { { "m.f32", { 4, 6 }, DType::F32, encode(DType::F32, a) },
                                     { "v.f16", { 6 }, DType::F16, encode(DType::F16, b) },
                                     { "m.q5k", { 2, 384 }, DType::Q5_K, q_enc },
                                     { "m.q80", { 3, 32 }, DType::Q8_0, encode(DType::Q8_0, ramp(96, -0.3f, 0.01f)) } };
        save(gg, build_gguf(kvs, ts, 64));
        const Model m = open_model(gg);
        check(m.format == "gguf" && m.tensors.size() == 4 && m.files[0].gguf_version == 3 && m.files[0].alignment == 64 && m.files[0].header_bytes % 64 == 0,
              "format, tensor count, version, a non-default alignment honoured");
        const auto mv = [&](const char* k) {
            const MetaItem* it = m.meta_find(k);
            return it ? it->value : std::string("<missing>");
        };
        check(m.meta.size() == 15 && mv("t.u8") == "200" && mv("t.i8") == "-5" && mv("t.u16") == "65000" && mv("t.i16") == "-300" && mv("t.i32") == "-70000" &&
                  mv("t.f32") == "0.25" && mv("t.bool") == "true" && mv("t.u64") == "1099511627776" && mv("t.i64") == "-1099511627776" && mv("t.f64") == "1e-07" &&
                  mv("general.architecture") == "testarch",
              "metadata scalars of every type");
        const MetaItem* toks = m.meta_find("t.tokens");
        const MetaItem* lng = m.meta_find("t.long");
        check(mv("t.arr") == "[11, 11, 10, 0]" && toks && toks->count == 40 && toks->elem_type == "string" && lng && lng->truncated && lng->count == 600,
              "metadata arrays (short ones shown, long ones counted) and a long string cut");
        const Tensor* t = m.find("m.f32");
        std::vector<float> got(24);
        if (t) m.read_f32(*t, 0, 24, got.data());
        check(t && t->shape == std::vector<uint64_t>{ 4, 6 } && got == a, "a matrix's shape is turned round to rows, columns; F32 values exact");
        t = m.find("m.q5k");
        std::vector<float> whole(768), row(384), mid(300);
        decode_blocks(DType::Q5_K, q_enc.data(), 3, whole.data());
        if (t) {
            m.read_f32(*t, 384, 384, row.data());
            m.read_f32(*t, 100, 300, mid.data());
        }
        check(t && t->shape == std::vector<uint64_t>{ 2, 384 } && t->nbytes == 3 * 176 && row == std::vector<float>(whole.begin() + 384, whole.end()) &&
                  mid == std::vector<float>(whole.begin() + 100, whole.begin() + 400),
              "a row that starts inside a block: whole blocks are decoded around it");
        t = m.find("m.q80");
        check(t && t->dtype == DType::Q8_0 && t->nbytes == 3 * 34, "Q8_0 tensor size from its type");
    }
    {
        const std::vector<GgKV> kvs = { kv_str("general.architecture", "x") };
        const std::vector<GgTensor> ts = { { "m", { 4, 6 }, DType::F32, encode(DType::F32, a) } };
        std::vector<uint8_t> ok = build_gguf(kvs, ts);
        std::vector<uint8_t> v1 = build_gguf(kvs, ts, 32, 1);
        save(path_join(dir, "v1.gguf"), v1);
        check(fail_code([&] { open_model(path_join(dir, "v1.gguf")); }) == "E_FORMAT", "GGUF version 1 is refused");
        save(path_join(dir, "cuthead.gguf"), std::vector<uint8_t>(ok.begin(), ok.begin() + 30));
        check(fail_code([&] { open_model(path_join(dir, "cuthead.gguf")); }) == "E_FORMAT", "a GGUF cut inside its header is refused");
        save(path_join(dir, "cutdata.gguf"), std::vector<uint8_t>(ok.begin(), ok.end() - 4));
        check(fail_code([&] { open_model(path_join(dir, "cutdata.gguf")); }) == "E_FORMAT", "a GGUF cut inside its tensor data is refused");
        std::vector<GgTensor> odd = ts;
        odd[0].raw_type = 99;
        save(path_join(dir, "oddtype.gguf"), build_gguf(kvs, odd));
        check(fail_code([&] { open_model(path_join(dir, "oddtype.gguf")); }) == "E_FORMAT", "an unknown tensor type id is refused (its size cannot be known)");
        save(path_join(dir, "dup.gguf"), build_gguf(kvs, { ts[0], ts[0] }));
        check(fail_code([&] { open_model(path_join(dir, "dup.gguf")); }) == "E_FORMAT", "two tensors with one name are refused");
        std::vector<uint8_t> counts = ok;
        const uint64_t many = 1ull << 60;
        memcpy(counts.data() + 8, &many, 8);
        save(path_join(dir, "counts.gguf"), counts);
        check(fail_code([&] { open_model(path_join(dir, "counts.gguf")); }) == "E_FORMAT", "an impossible tensor count is refused before any loop runs");
        std::vector<GgTensor> q5 = { { "m", { 3, 100 }, DType::Q5_K, std::vector<uint8_t>(176, 0) } };
        save(path_join(dir, "blocks.gguf"), build_gguf(kvs, q5));
        check(fail_code([&] { open_model(path_join(dir, "blocks.gguf")); }) == "E_FORMAT", "a quantised tensor that is not a whole number of blocks is refused");
    }

    section("info and diff");
    {
        InfoArgs ia;
        ia.path = gg;
        ia.hash = true;
        const Outcome o = run_info(ia);
        JV v;
        const std::string whole_file = read_text_file(gg, 1 << 20);
        check(parse(o.json, v) && num_at(v, { "result", "tensor_count" }) == 4 && str_at(v, { "result", "format" }) == "gguf" && bool_at(v, { "ok" }, false) &&
                  arr_at(v, { "result", "tensors" }).size() == 4 && str_at(v, { "result", "files", "#0", "sha256" }) == sha256_hex(whole_file),
              "info: JSON answer with every tensor, and --hash equals the sha256 of the file's bytes");
        const size_t r0 = o.json.find("\"result\":"), r1 = o.json.rfind(",\"receipt\":");
        const std::string result_text = r0 != std::string::npos && r1 != std::string::npos && r1 > r0 + 9 ? o.json.substr(r0 + 9, r1 - r0 - 9) : std::string();
        check(str_at(v, { "receipt", "result_sha256" }) == sha256_hex(result_text) && starts_with(o.receipt_id, "assay1:") && o.receipt_id.size() == 19 &&
                  str_at(v, { "receipt", "id" }) == o.receipt_id && str_at(v, { "receipt", "inputs", "#0", "header_sha256" }).size() == 64,
              "receipt: result_sha256 is the hash of the result as printed; the id and the input header hash are there");
        ia.tensor = "m.q5k";
        ia.hash = false;
        const Outcome o2 = run_info(ia);
        std::vector<float> whole(768);
        decode_blocks(DType::Q5_K, q_enc.data(), 3, whole.data());
        check(parse(o2.json, v) && arr_at(v, { "result", "tensors" }).size() == 1 &&
                  str_at(v, { "result", "tensors", "#0", "values", "f32_sha256" }) == sha256_hex(whole.data(), 768 * 4) &&
                  str_at(v, { "result", "tensors", "#0", "bytes_sha256" }) == sha256_hex(q_enc.data(), q_enc.size()),
              "info --tensor: sha256 of the stored bytes and of the float32 values");
        ia.tensor = "nope";
        check(fail_code([&] { run_info(ia); }) == "E_NAME", "info --tensor with a name that is not there is an error");
    }
    {
        // B: one tensor scaled by 1.5 (different bytes), one re-stored in another type, one reshaped, one removed, one added
        std::vector<float> a15 = a;
        for (float& v : a15) v *= 1.5f;
        const std::vector<GgKV> kvs = { kv_str("general.architecture", "x") };
        const std::vector<GgTensor> ta = { { "same", { 8 }, DType::F32, encode(DType::F32, c) },      { "scaled", { 4, 6 }, DType::F32, encode(DType::F32, a) },
                                           { "retyped", { 4, 6 }, DType::F32, encode(DType::F32, a) }, { "reshaped", { 4, 6 }, DType::F32, encode(DType::F32, a) },
                                           { "gone", { 6 }, DType::F16, encode(DType::F16, b) } };
        const std::vector<GgTensor> tb = { { "same", { 8 }, DType::F32, encode(DType::F32, c) },       { "scaled", { 4, 6 }, DType::F32, encode(DType::F32, a15) },
                                           { "retyped", { 4, 6 }, DType::F16, encode(DType::F16, a) }, { "reshaped", { 6, 4 }, DType::F32, encode(DType::F32, a) },
                                           { "new", { 6 }, DType::F16, encode(DType::F16, b) } };
        const std::string pa = path_join(dir, "diff_a.gguf"), pb = path_join(dir, "diff_b.gguf");
        save(pa, build_gguf(kvs, ta));
        save(pb, build_gguf(kvs, tb));
        DiffArgs da;
        da.a = pa;
        da.b = pb;
        const Outcome o = run_diff(da);
        JV v;
        const bool ok = parse(o.json, v);
        const auto total = [&](const char* k) { return num_at(v, { "result", "totals", k }); };
        check(ok && o.exit_code == kExitNo && total("in_both") == 4 && total("identical") == 1 && total("different") == 1 && total("type") == 1 &&
                  total("shape") == 1 && total("only_a") == 1 && total("only_b") == 1,
              "diff: identical, different bytes, type differs, shape differs, only in A, only in B are told apart; exit 1");
        double rel = -1, rel_type = -1;
        for (const JV& t : arr_at(v, { "result", "tensors" })) {
            if (str_at(t, { "name" }) == "scaled") rel = num_at(t, { "rel" }, -1);
            if (str_at(t, { "name" }) == "retyped") rel_type = num_at(t, { "rel" }, -1);
        }
        check(std::fabs(rel - 0.5) < 1e-6 && rel_type == 0.0, "diff: a tensor scaled by 1.5 is 0.5 away (|A - B| / |A|); the same values in another type are 0 away");
        da.b = pa;
        const Outcome same = run_diff(da);
        check(same.exit_code == kExitOk && parse(same.json, v) && bool_at(v, { "result", "same" }, false), "diff: a file against itself is the same, exit 0");
    }
}

// ======================================================================
// 4. the census on planted merges
// ======================================================================
struct PM {  // one adapted matrix of the planted model
    int layer;
    const char* hf;
    const char* gg;
    size_t rows, cols;
    std::vector<float> base, A, B, BA;  // base as the base file stores it (BF16 values); A [r x cols]; B [rows x r]
    const char* prefix = "model.language_model.layers.";  // how the checkpoint spells the path to a layer
    std::string hf_name() const { return ssprintf("%s%d.%s.weight", prefix, layer, hf); }
    std::string gg_name() const { return ssprintf("blk.%d.%s.weight", layer, gg); }
    std::string peft(const char* which) const { return ssprintf("base_model.model.%s%d.%s.lora_%s.weight", prefix, layer, hf, which); }
};
constexpr size_t kRank = 4;

std::vector<PM> planted_model() {
    const struct { int layer; const char* hf; const char* gg; size_t rows, cols; } shape[] = {
        { 0, "mlp.down_proj", "ffn_down", 256, 512 },    { 0, "mlp.gate_proj", "ffn_gate", 512, 256 },       { 0, "mlp.up_proj", "ffn_up", 512, 256 },
        { 1, "mlp.down_proj", "ffn_down", 256, 512 },    { 1, "mlp.gate_proj", "ffn_gate", 512, 256 },       { 1, "mlp.up_proj", "ffn_up", 512, 256 },
        { 1, "self_attn.q_proj", "attn_q", 256, 256 },   { 1, "self_attn.k_proj", "attn_k", 64, 256 },       { 1, "self_attn.v_proj", "attn_v", 64, 256 },
        { 1, "self_attn.o_proj", "attn_output", 256, 256 }, { 2, "mlp.down_proj", "ffn_down", 64, 384 },  // 384: a row is not a whole number of blocks
    };
    std::vector<PM> out;
    SplitMix g(2026);
    for (const auto& s : shape) {
        PM m{ s.layer, s.hf, s.gg, s.rows, s.cols, {}, {}, {}, {} };
        m.base.resize(s.rows * s.cols);
        for (float& v : m.base) v = bf16_to_f32(f32_to_bf16(g.uniform() * 0.05f));
        m.A.resize(kRank * s.cols);
        for (float& v : m.A) v = g.uniform() * 0.1f;
        m.B.resize(s.rows * kRank);
        for (float& v : m.B) v = g.uniform() * 0.065f;
        m.BA.resize(s.rows * s.cols);
        for (size_t i = 0; i < s.rows; ++i)
            for (size_t j = 0; j < s.cols; ++j) {
                double acc = 0;
                for (size_t k = 0; k < kRank; ++k) acc += (double)m.B[i * kRank + k] * m.A[k * s.cols + j];
                m.BA[i * s.cols + j] = (float)acc;
            }
        out.push_back(std::move(m));
    }
    return out;
}

// The base as a Hugging Face folder: two shards and an index, BF16, plus tensors no adapter touches.
void write_base_folder(const std::string& dir, const std::vector<PM>& ms) {
    make_dir(dir);
    std::vector<StTensor> s1, s2;
    JW idx;
    idx.begin_obj().key("metadata").begin_obj().ku("total_size", 0).end_obj().key("weight_map").begin_obj();
    const char* f1 = "model-00001-of-00002.safetensors";
    const char* f2 = "model-00002-of-00002.safetensors";
    s1.push_back({ "model.language_model.embed_tokens.weight", "BF16", { 16, 256 }, encode(DType::BF16, ramp(16 * 256, -0.5f, 0.0003f)) });
    idx.ks("model.language_model.embed_tokens.weight", f1);
    for (const PM& m : ms) {
        const bool first = m.layer == 0;
        (first ? s1 : s2).push_back({ m.hf_name(), "BF16", { m.rows, m.cols }, encode(DType::BF16, m.base) });
        idx.ks(m.hf_name(), first ? f1 : f2);
    }
    s2.push_back({ "model.language_model.norm.weight", "F32", { 256 }, encode(DType::F32, ramp(256, 1.0f, 0.001f)) });
    idx.ks("model.language_model.norm.weight", f2);
    idx.end_obj().end_obj();
    save(path_join(dir, f1), build_safetensors(s1, false));
    save(path_join(dir, f2), build_safetensors(s2, false));
    save(path_join(dir, "model.safetensors.index.json"), idx.text());
}

struct AdapterSpec {
    double alpha = 8;        // with r = 4 the scale is 2
    float b_mul = 1.0f;      // B is written multiplied by this
    bool zero_ends = false;  // B is zero on the first and last 16 rows of the first matrix (the default sample sees nothing)
    int zero_all = -1;       // index of a matrix whose B is zero everywhere
    bool stray = false;      // add a tensor that is not a LoRA factor
    bool unknown = false;    // add a pair for a module the base does not have
    std::vector<size_t> only;  // write only these matrices (empty: all)
};
std::vector<float> adapter_b(const PM& m, size_t index, const AdapterSpec& spec) {
    std::vector<float> b = m.B;
    for (float& v : b) v *= spec.b_mul;
    if (spec.zero_ends && index == 0)
        for (size_t i = 0; i < m.rows; ++i)
            if (i < 16 || i >= m.rows - 16)
                for (size_t k = 0; k < kRank; ++k) b[i * kRank + k] = 0;
    if ((int)index == spec.zero_all) std::fill(b.begin(), b.end(), 0.0f);
    return b;
}
void write_peft(const std::string& dir, const std::vector<PM>& ms, const AdapterSpec& spec) {
    make_dir(dir);
    std::vector<StTensor> ts;
    for (size_t i = 0; i < ms.size(); ++i) {
        if (!spec.only.empty() && std::find(spec.only.begin(), spec.only.end(), i) == spec.only.end()) continue;
        ts.push_back({ ms[i].peft("A"), "F32", { kRank, ms[i].cols }, encode(DType::F32, ms[i].A) });
        ts.push_back({ ms[i].peft("B"), "F32", { ms[i].rows, kRank }, encode(DType::F32, adapter_b(ms[i], i, spec)) });
    }
    if (spec.stray) ts.push_back({ "base_model.model.lm_head.weight", "F32", { 4, 6 }, encode(DType::F32, ramp(24, 0, 1)) });
    if (spec.unknown) {
        ts.push_back({ "base_model.model.model.language_model.layers.9.mlp.down_proj.lora_A.weight", "F32", { kRank, 512 }, encode(DType::F32, ramp(kRank * 512, 0, 0.001f)) });
        ts.push_back({ "base_model.model.model.language_model.layers.9.mlp.down_proj.lora_B.weight", "F32", { 256, kRank }, encode(DType::F32, ramp(256 * kRank, 0, 0.001f)) });
    }
    save(path_join(dir, "adapter_model.safetensors"), build_safetensors(ts, true));
    save(path_join(dir, "adapter_config.json"),
         ssprintf("{\n  \"peft_type\": \"LORA\",\n  \"r\": %zu,\n  \"lora_alpha\": %g,\n  \"use_rslora\": false,\n  \"use_dora\": false,\n"
                  "  \"fan_in_fan_out\": false,\n  \"alpha_pattern\": {},\n  \"rank_pattern\": {},\n  \"target_modules\": [\"down_proj\"]\n}\n",
                  kRank, spec.alpha));
}
// The same adapter as a GGUF run-time adapter: GGUF tensor names, alpha in the metadata.
void write_gguf_adapter(const std::string& path, const std::vector<PM>& ms, float alpha) {
    std::vector<GgTensor> ts;
    for (const PM& m : ms) {
        ts.push_back({ m.gg_name() + ".lora_a", { kRank, m.cols }, DType::F32, encode(DType::F32, m.A) });
        ts.push_back({ m.gg_name() + ".lora_b", { m.rows, kRank }, DType::F32, encode(DType::F32, m.B) });
    }
    save(path, build_gguf({ kv_str("general.architecture", "testarch"), kv_str("general.type", "adapter"), kv_str("adapter.type", "lora"),
                            kv_scalar<float>("adapter.lora.alpha", 6, alpha) },
                          ts));
}
// A model file in GGUF: matrix i is base + scale[i] * BA, stored as type[i]; plus tensors no adapter touches.
void write_gguf_model(const std::string& path, const std::vector<PM>& ms, const std::vector<double>& scale, const std::vector<DType>& type) {
    std::vector<GgTensor> ts;
    ts.push_back({ "token_embd.weight", { 16, 256 }, DType::F32, encode(DType::F32, ramp(16 * 256, -0.5f, 0.0003f)) });
    for (size_t i = 0; i < ms.size(); ++i) {
        std::vector<float> w(ms[i].base.size());
        for (size_t k = 0; k < w.size(); ++k) w[k] = (float)((double)ms[i].base[k] + scale[i] * (double)ms[i].BA[k]);
        ts.push_back({ ms[i].gg_name(), { ms[i].rows, ms[i].cols }, type[i], encode(type[i], w) });
    }
    ts.push_back({ "output_norm.weight", { 256 }, DType::F32, encode(DType::F32, ramp(256, 1.0f, 0.001f)) });
    save(path, build_gguf({ kv_str("general.architecture", "testarch"), kv_str("general.type", "model") }, ts));
}

uint64_t count_class(const Outcome& o, const char* cls) {
    uint64_t n = 0;
    for (const auto& kv : o.names)
        if (kv.first == cls) ++n;
    return n;
}

void test_census(const std::string& dir) {
    section("census on planted merges (scale 2 = alpha 8 / r 4; 11 matrices; quantised with this file's own encoders)");
    const std::vector<PM> ms = planted_model();
    const size_t n = ms.size();
    const std::string base = path_join(dir, "base"), ad = path_join(dir, "adapter");
    write_base_folder(base, ms);
    write_peft(ad, ms, {});
    const std::vector<DType> mixed = { DType::Q6_K, DType::Q5_K, DType::Q5_K, DType::Q5_K, DType::Q4_K, DType::Q8_0, DType::Q5_K, DType::F16, DType::Q6_K, DType::Q5_K, DType::Q5_K };
    const std::vector<DType> exact(n, DType::F32);
    std::vector<double> full(n, 2.0), partial(n, 2.0), half = full;
    for (size_t i = 6; i <= 9; ++i) partial[i] = 0.0;  // the four attention matrices never got their update
    half[4] = 1.0;                                     // one matrix merged at half the trained scale
    const std::string f_exact = path_join(dir, "merged_f32.gguf"), f_full = path_join(dir, "merged_q.gguf"), f_part = path_join(dir, "partial_q.gguf"),
                      f_half = path_join(dir, "half_q.gguf");
    write_gguf_model(f_exact, ms, full, exact);
    write_gguf_model(f_full, ms, full, mixed);
    write_gguf_model(f_part, ms, partial, mixed);
    write_gguf_model(f_half, ms, half, mixed);

    CensusArgs ca;
    ca.base = base;
    ca.adapter = ad;
    ca.rows = 32;
    JV v;
    {
        ca.merged = f_exact;
        const Outcome o = census(ca);
        double worst = 0;
        const bool ok = parse(o.json, v) && arr_at(v, { "result", "records" }).size() == n;
        for (const JV& r : arr_at(v, { "result", "records" })) worst = std::max(worst, std::fabs(num_at(r, { "c" }) - 2.0));
        check(ok && o.exit_code == kExitOk && num_at(v, { "result", "totals", "merged" }) == (double)n && worst < 1e-4,
              ssprintf("a full-precision merge at scale 2: all %zu merged, every c within %.1e of 2", n, worst));
        check(ok && num_at(v, { "result", "adapter", "scale" }) == 2.0 && num_at(v, { "result", "adapter", "alpha" }) == 8.0 && num_at(v, { "result", "adapter", "r" }) == 4.0 &&
                  str_at(v, { "result", "records", "#0", "base" }) == "model.language_model.layers.0.mlp.down_proj.weight" &&
                  str_at(v, { "result", "records", "#0", "merged" }) == "blk.0.ffn_down.weight" && num_at(v, { "result", "records", "#0", "rows" }) == 32,
              "alpha and r come from adapter_config.json; checkpoint names are matched to GGUF names; 32 rows were read");
    }
    {
        ca.merged = f_full;
        const Outcome o = census(ca);
        const bool ok = parse(o.json, v) && count_class(o, "merged") == n && num_at(v, { "result", "totals", "other" }) == 0;
        const double lo = num_at(v, { "result", "c_merged", "#0" }), hi = num_at(v, { "result", "c_merged", "#1" });
        check(ok && lo < hi && lo > 1.94 && hi < 2.06, ssprintf("the same merge through Q4_K, Q5_K, Q6_K, Q8_0 and F16: all merged (c %.4f to %.4f)", lo, hi));
        CensusArgs all = ca;
        all.all_rows = true;
        const Outcome oa = census(all);
        check(count_class(oa, "merged") == n, "the same with every row read (--rows all)");
        CensusArgs t1 = ca, t8 = ca;
        t1.threads = 1;
        t8.threads = 8;
        const Outcome o1 = census(t1), o8 = census(t8);
        JV v1, v8;
        check(parse(o1.json, v1) && parse(o8.json, v8) && !o1.receipt_id.empty() && o1.receipt_id == o8.receipt_id &&
                  str_at(v1, { "receipt", "result_sha256" }) == str_at(v8, { "receipt", "result_sha256" }),
              "one thread and eight threads give the same result, byte for byte (same receipt)");
    }
    {
        ca.merged = f_part;
        const Outcome o = census(ca);
        bool right = parse(o.json, v) && count_class(o, "merged") == 7 && count_class(o, "absent") == 4 && count_class(o, "other") == 0;
        if (arr_at(v, { "result", "records" }).size() != n) right = false;
        for (const JV& r : arr_at(v, { "result", "records" })) {
            const bool attn = starts_with(str_at(r, { "kind" }), "self_attn");
            if (str_at(r, { "class" }) != (attn ? "absent" : "merged")) right = false;
        }
        check(right, "a merge that stopped early: 7 merged, 4 absent, 0 other, and the absent ones are exactly the four attention matrices");
        check(right && arr_at(v, { "result", "absent" }).size() == 4 && str_at(v, { "result", "absent", "#0" }) == "blk.1.attn_k.weight",
              "the absent matrices are named by the merged file's tensor names");
        CensusArgs g = ca;
        g.gate = true;
        check(census(g).exit_code == kExitNo, "gate on the partial merge: fail (exit 1)");
        g.has_require = true;
        g.require = 7;
        check(census(g).exit_code == kExitOk, "gate --require 7 on the partial merge: pass (exactly 7 are merged, none other)");
        g.require = 8;
        check(census(g).exit_code == kExitNo, "gate --require 8 on the partial merge: fail");
        g.merged = f_full;
        g.has_require = false;
        check(census(g).exit_code == kExitOk, "gate on the complete merge: pass (exit 0)");
    }
    {
        ca.merged = f_half;
        const Outcome o = census(ca);
        const bool ok = parse(o.json, v) && count_class(o, "other") == 1 && count_class(o, "merged") == n - 1;
        check(ok && str_at(v, { "result", "other", "#0", "name" }) == "blk.1.ffn_gate.weight" && std::fabs(num_at(v, { "result", "other", "#0", "c" }) - 1.0) < 0.05,
              "one matrix merged at half the scale is 'other' with c near 1, not merged and not absent");
        CensusArgs g = ca;
        g.gate = true;
        g.has_require = true;
        g.require = n - 1;
        check(census(g).exit_code == kExitNo, "gate fails when any matrix is 'other', even if the required count is met");
        CensusArgs s1 = ca;
        s1.has_scale = true;
        s1.scale = 1.0;
        const Outcome os = census(s1);
        check(count_class(os, "merged") == 1 && count_class(os, "other") == n - 1, "--scale 1 judges against 1: now only that matrix is merged");
    }
    {
        // the adapter's own scale decides: the same update written with alpha = r (scale 1) and B doubled
        const std::string ad1 = path_join(dir, "adapter_scale1");
        AdapterSpec spec;
        spec.alpha = 4;
        spec.b_mul = 2.0f;
        write_peft(ad1, ms, spec);
        CensusArgs c1 = ca;
        c1.adapter = ad1;
        c1.merged = f_part;
        const Outcome o = census(c1);
        const bool ok = parse(o.json, v) && count_class(o, "merged") == 7 && count_class(o, "absent") == 4;
        check(ok && std::fabs(num_at(v, { "result", "c_merged", "#0" }) - 1.0) < 0.03 && std::fabs(num_at(v, { "result", "c_merged", "#1" }) - 1.0) < 0.03 &&
                  num_at(v, { "result", "adapter", "scale" }) == 1.0,
              "the same update as a scale-1 adapter: the same 7 are merged, at c near 1.0");
    }
    {
        // the merged model still as a checkpoint (before any conversion to GGUF): same names as the base, no mapping
        std::vector<StTensor> ts;
        for (const PM& m : ms) {
            std::vector<float> w(m.base.size());
            for (size_t k = 0; k < w.size(); ++k) w[k] = (float)((double)m.base[k] + 2.0 * (double)m.BA[k]);
            if (m.layer == 2) w = m.base;  // one matrix left unmerged
            ts.push_back({ m.hf_name(), "F32", { m.rows, m.cols }, encode(DType::F32, w) });
        }
        const std::string st_dir = path_join(dir, "merged_checkpoint");
        make_dir(st_dir);
        save(path_join(st_dir, "model.safetensors"), build_safetensors(ts, true));
        CensusArgs cs = ca;
        cs.merged = st_dir;
        const Outcome o = census(cs);
        check(parse(o.json, v) && count_class(o, "merged") == n - 1 && count_class(o, "absent") == 1 && str_at(v, { "result", "absent", "#0" }) == ms[10].hf_name() &&
                  num_at(v, { "result", "c_absent", "#0" }) == 0.0,
              "a merged checkpoint in safetensors (a folder with model.safetensors): 10 merged, the unmerged one absent at exactly 0");
    }
    {
        // the plain llama-style spelling of the checkpoint names (model.layers.N.), for the first layer's three matrices
        std::vector<PM> plain(ms.begin(), ms.begin() + 3);
        for (PM& m : plain) m.prefix = "model.layers.";
        const std::string base2 = path_join(dir, "base_plain"), ad2 = path_join(dir, "adapter_plain");
        write_base_folder(base2, plain);
        write_peft(ad2, plain, {});
        CensusArgs c2 = ca;
        c2.base = base2;
        c2.adapter = ad2;
        c2.merged = f_part;
        const Outcome o = census(c2);
        check(parse(o.json, v) && count_class(o, "merged") == 3 && str_at(v, { "result", "records", "#0", "base" }) == "model.layers.0.mlp.down_proj.weight" &&
                  str_at(v, { "result", "records", "#0", "merged" }) == "blk.0.ffn_down.weight",
              "checkpoint names spelt model.layers.N. are matched to GGUF names as well");
    }
    {
        // three GGUF files and no name mapping: GGUF base, GGUF run-time adapter, GGUF merged
        const std::string gad = path_join(dir, "adapter.gguf"), gbase = path_join(dir, "base_q.gguf");
        write_gguf_adapter(gad, ms, 8.0f);
        write_gguf_model(gbase, ms, std::vector<double>(n, 0.0), mixed);
        CensusArgs c3;
        c3.base = gbase;
        c3.adapter = gad;
        c3.merged = f_part;
        c3.rows = 64;
        const Outcome o = census(c3);
        check(parse(o.json, v) && count_class(o, "merged") == 7 && count_class(o, "absent") == 4 && str_at(v, { "result", "adapter", "style" }) == "gguf" &&
                  num_at(v, { "result", "adapter", "scale" }) == 2.0,
              "three GGUF files (quantised base, run-time adapter, merged): 7 merged, 4 absent; alpha from adapter.lora.alpha");
        c3.base = base;
        const Outcome o2 = census(c3);
        check(count_class(o2, "merged") == 7 && count_class(o2, "absent") == 4, "a GGUF adapter with the checkpoint as base: GGUF names are matched to checkpoint names");
        c3.adapter = f_full;
        check(census(c3).exit_code == kExitError, "a model file given as the adapter is refused");
    }
    {
        // the row sample can miss: B is zero on the sampled rows of one matrix
        const std::string adz = path_join(dir, "adapter_zero_ends"), merged_z = path_join(dir, "merged_zero_ends.gguf");
        AdapterSpec spec;
        spec.zero_ends = true;
        write_peft(adz, ms, spec);
        std::vector<PM> mz = ms;  // the merged file holds this adapter's update, zero rows included
        mz[0].B = adapter_b(ms[0], 0, spec);
        for (size_t i = 0; i < mz[0].rows; ++i)
            for (size_t j = 0; j < mz[0].cols; ++j) {
                double acc = 0;
                for (size_t k = 0; k < kRank; ++k) acc += (double)mz[0].B[i * kRank + k] * mz[0].A[k * mz[0].cols + j];
                mz[0].BA[i * mz[0].cols + j] = (float)acc;
            }
        write_gguf_model(merged_z, mz, full, mixed);
        CensusArgs cz = ca;
        cz.adapter = adz;
        cz.merged = merged_z;
        const Outcome o = census(cz);
        const bool ok = parse(o.json, v) && count_class(o, "merged") == n;
        check(ok && num_at(v, { "result", "records", "#0", "rows" }) == 256 && num_at(v, { "result", "records", "#1", "rows" }) == 32 &&
                  num_at(v, { "result", "rows", "measured_on_all_rows_after_a_miss" }) == 1,
              "B zero on the 32 sampled rows: no division by zero; that matrix is measured on all 256 rows and is merged");
        const std::string ad0 = path_join(dir, "adapter_zero_all");
        AdapterSpec z;
        z.zero_all = 2;
        write_peft(ad0, ms, z);
        cz.adapter = ad0;
        cz.merged = f_full;
        cz.gate = true;
        const Outcome o0 = census(cz);
        check(parse(o0.json, v) && count_class(o0, "other") == 1 && o0.exit_code == kExitNo && str_at(v, { "result", "other", "#0", "why" }).find("zero") != std::string::npos,
              "B zero everywhere: that matrix has no c, it is 'other' with the reason, and the gate fails");
    }
    {
        // nothing is skipped silently
        const std::string adu = path_join(dir, "adapter_unknown"), ads = path_join(dir, "adapter_stray");
        AdapterSpec u;
        u.unknown = true;
        write_peft(adu, ms, u);
        CensusArgs cu = ca;
        cu.adapter = adu;
        cu.merged = f_full;
        const Outcome o = census(cu);
        check(o.exit_code == kExitError && parse(o.json, v) && str_at(v, { "error", "code" }) == "E_MAP" && arr_at(v, { "error", "details" }).size() == 1 &&
                  str_at(v, { "error", "details", "#0" }).find("layers.9.mlp.down_proj") != std::string::npos && !bool_at(v, { "ok" }, true),
              "an adapter matrix that is not in the base: exit 2, the matrix is named, nothing is measured");
        AdapterSpec s;
        s.stray = true;
        write_peft(ads, ms, s);
        cu.adapter = ads;
        const Outcome o2 = census(cu);
        check(o2.exit_code == kExitError && parse(o2.json, v) && str_at(v, { "error", "code" }) == "E_ADAPTER" &&
                  str_at(v, { "error", "details", "#0" }).find("lm_head") != std::string::npos,
              "a tensor in the adapter that is not a LoRA factor: exit 2, the tensor is named");
        // a merged file whose matrix has another shape
        std::vector<PM> wrong = ms;
        wrong[1].rows = 256;
        wrong[1].base.resize(256 * 256);
        wrong[1].BA.resize(256 * 256);
        const std::string f_shape = path_join(dir, "merged_wrong_shape.gguf");
        write_gguf_model(f_shape, wrong, full, exact);
        cu.adapter = ad;
        cu.merged = f_shape;
        const Outcome o3 = census(cu);
        check(o3.exit_code == kExitError && parse(o3.json, v) && str_at(v, { "error", "code" }) == "E_MAP" &&
                  str_at(v, { "error", "details", "#0" }).find("[256, 256]") != std::string::npos,
              "a matrix with another shape in the merged file: exit 2, both shapes are shown");
        CensusArgs bad = ca;
        bad.merged = f_full;
        bad.tol = 0.7;
        check(census(bad).exit_code == kExitError, "a tolerance of 0.7 is refused (merged and absent would overlap)");
    }

    section("the command line, as a script sees it (assay.exe run as a child process)");
    {
        const std::string exe = exe_path();
        const std::vector<std::string> common = { "--base", base, "--adapter", ad, "--rows", "32" };
        const auto run = [&](std::vector<std::string> args, const std::string& out = "") { return run_child(exe, args, out); };
        const auto with = [&](const char* verb, const std::string& merged, std::vector<std::string> extra = {}) {
            std::vector<std::string> a = { verb };
            a.insert(a.end(), common.begin(), common.end());
            a.push_back("--merged");
            a.push_back(merged);
            a.insert(a.end(), extra.begin(), extra.end());
            return a;
        };
        check(run(with("gate", f_full)) == 0, "assay gate on the complete merge exits 0");
        check(run(with("gate", f_part)) == 1, "assay gate on the partial merge exits 1");
        check(run(with("gate", f_part, { "--require", "7" })) == 0, "assay gate --require 7 on the partial merge exits 0");
        check(run(with("gate", path_join(dir, "missing.gguf"))) == 2, "assay gate on a file that does not exist exits 2");
        check(run(with("census", f_part)) == 0, "assay census exits 0 whatever it finds (it measures; gate judges)");
        check(run({ "gate", "--base", base }) == 2 && run({ "frobnicate" }) == 2 && run({ "census", "--tol" }) == 2, "bad arguments exit 2");
        check(run({ "diff", f_full, f_full }) == 0 && run({ "diff", f_full, f_part }) == 1, "assay diff exits 0 for the same file and 1 for different files");
        const std::string out_json = path_join(dir, "child.json"), out_names = path_join(dir, "child.names");
        const int rc = run(with("gate", f_part, { "--json" }), out_json);
        JV v2;
        check(rc == 1 && parse(read_text_file(out_json, 1 << 22), v2) && !bool_at(v2, { "result", "gate", "pass" }, true) &&
                  num_at(v2, { "result", "gate", "require" }) == (double)n && num_at(v2, { "result", "totals", "absent" }) == 4,
              "assay gate --json prints one JSON object with the verdict");
        run(with("census", f_part, { "--names", "absent" }), out_names);
        check(read_text_file(out_names, 1 << 20) == "blk.1.attn_k.weight\nblk.1.attn_output.weight\nblk.1.attn_q.weight\nblk.1.attn_v.weight\n",
              "assay census --names absent prints the four tensor names, one per line");
        run({ "diff", f_full, f_part, "--names", "different" }, out_names);
        check(read_text_file(out_names, 1 << 20) == "blk.1.attn_q.weight\nblk.1.attn_k.weight\nblk.1.attn_v.weight\nblk.1.attn_output.weight\n",
              "assay diff --names different on complete against partial: the same four tensors");
    }

    section("MCP");
    {
        JV r;
        const std::string init = mcp_handle(R"j({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"selftest","version":"1"}}})j");
        check(parse(init, r) && str_at(r, { "result", "protocolVersion" }) == "2025-06-18" && str_at(r, { "result", "serverInfo", "name" }) == "assay", "initialize answers with the client's protocol version");
        check(mcp_handle(R"j({"jsonrpc":"2.0","method":"notifications/initialized"})j").empty(), "a notification gets no answer");
        const std::string list = mcp_handle(R"j({"jsonrpc":"2.0","id":2,"method":"tools/list"})j");
        bool tools_ok = parse(list, r) && arr_at(r, { "result", "tools" }).size() == 4 && str_at(r, { "result", "tools", "#0", "name" }) == "info" &&
                        str_at(r, { "result", "tools", "#3", "name" }) == "gate";
        for (const JV& t : arr_at(r, { "result", "tools" }))
            if (!dig(t, { "name" }) || !dig(t, { "description" }) || !dig(t, { "inputSchema", "properties" })) tools_ok = false;
        check(tools_ok, "tools/list: info, diff, census, gate, each with a description and an input schema");
        check(list.find('\n') == std::string::npos && init.find('\n') == std::string::npos, "every answer is one line (the transport is one message per line)");
        JW call;
        call.begin_obj().ks("jsonrpc", "2.0").ku("id", 3).ks("method", "tools/call").key("params").begin_obj().ks("name", "gate");
        call.key("arguments").begin_obj().ks("base", base).ks("adapter", ad).ks("merged", f_part).ku("rows", 32).end_obj();
        call.key("_meta").begin_obj().ks("io.modelcontextprotocol/protocolVersion", "2026-07-28").key("io.modelcontextprotocol/clientCapabilities").begin_obj().end_obj().end_obj();
        call.end_obj().end_obj();
        const std::string ans = mcp_handle(call.text());
        JV inner;
        check(parse(ans, r) && ans.find('\n') == std::string::npos && !bool_at(r, { "result", "isError" }, true) && str_at(r, { "result", "resultType" }) == "complete" &&
                  num_at(r, { "result", "structuredContent", "result", "totals", "merged" }) == 7 &&
                  !bool_at(r, { "result", "structuredContent", "result", "gate", "pass" }, true) &&
                  parse(str_at(r, { "result", "content", "#0", "text" }), inner) && num_at(inner, { "result", "totals", "absent" }) == 4 &&
                  !bool_at(inner, { "result", "records_listed" }, true),
              "tools/call gate (2026-07-28 request): the verdict as structuredContent and as text; records left out unless asked");
        const std::string bad = mcp_handle(R"j({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"census","arguments":{"base":"x","adapter":"y","merged":"z","mergd":"typo"}}})j");
        check(parse(bad, r) && bool_at(r, { "result", "isError" }, false) && str_at(r, { "result", "structuredContent", "error", "code" }) == "E_USAGE",
              "tools/call with an argument the tool does not have: an error answer, not a silent ignore");
        check(parse(mcp_handle(R"j({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"nope","arguments":{}}})j"), r) && num_at(r, { "error", "code" }) == -32602 &&
                  parse(mcp_handle(R"j({"jsonrpc":"2.0","id":6,"method":"no/such"})j"), r) && num_at(r, { "error", "code" }) == -32601 &&
                  parse(mcp_handle("not json"), r) && num_at(r, { "error", "code" }) == -32700 &&
                  parse(mcp_handle(R"j({"jsonrpc":"2.0","id":"s7","method":"ping"})j"), r) && str_at(r, { "id" }) == "s7",
              "unknown tool, unknown method and unparseable input get JSON-RPC errors; ping answers; a string id is echoed");
        check(parse(mcp_handle(R"j({"jsonrpc":"2.0","id":8,"method":"tools/list","params":{"_meta":{"io.modelcontextprotocol/protocolVersion":"1900-01-01"}}})j"), r) &&
                  num_at(r, { "error", "code" }) == -32022,
              "a protocol version the server does not speak is refused with the list of those it does");
    }
}

}  // namespace

// A few seconds of the checks above, for --about: is this build able to hash and decode at all?
bool quick_health(std::string& detail) {
    try {
        if (sha256_hex(std::string_view("abc")) != "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") {
            detail = "sha256 gives a wrong answer";
            return false;
        }
        for (const Digest& d : kDigests) {
            if (d.type != DType::Q5_K && d.type != DType::Q6_K && d.type != DType::Q8_0) continue;
            const std::vector<uint8_t> raw = oracle_blocks(d);
            std::vector<float> out(kDigestBlocks * dtype_info(d.type).block_elems);
            decode_blocks(d.type, raw.data(), kDigestBlocks, out.data());
            if (sha256_hex(out.data(), out.size() * 4) != d.sha256) {
                detail = std::string("the ") + dtype_info(d.type).name + " decoder does not match the reference";
                return false;
            }
        }
    } catch (const std::exception& e) {
        detail = e.what();
        return false;
    }
    detail = "sha256 answers; the Q5_K, Q6_K and Q8_0 decoders match the reference digests; run --selftest for everything";
    return true;
}

int run_selftest(const std::string& tmp_root, bool keep) {
    printf("assay %s --selftest\n", kVersion);
    const std::string root = tmp_root.empty() ? path_join(exe_dir(), "tmp") : tmp_root;
    const std::string dir = path_join(root, ssprintf("selftest-%u", process_id()));
    if (!make_dir(dir)) {
        printf("  FAIL cannot create %s (give --tmp DIR to choose another place)\nSELFTEST: 1 FAILURE(S)\n", path_slashes(dir).c_str());
        return kExitSelftest;
    }
    const Stopwatch sw;
    const std::function<void()> parts[] = { [] { test_foundations(); }, [] { test_decoders(); }, [&] { test_files(dir); }, [&] { test_census(dir); } };
    for (const auto& part : parts) {
        try {
            part();
        } catch (const Fail& f) {
            check(false, std::string("stopped by an error: ") + f.what() + (f.details.empty() ? "" : " | " + f.details[0]));
        } catch (const std::exception& e) {
            check(false, std::string("stopped by an exception: ") + e.what());
        }
    }
    if (keep) printf("files kept in %s\n", path_slashes(dir).c_str());
    else remove_tree(dir);
    if (g_fails) printf("SELFTEST: %d FAILURE(S) of %d checks (%.1f s)\n", g_fails, g_checks, sw.ms() / 1000.0);
    else printf("SELFTEST: ALL PASS (%d checks, %.1f s)\n", g_checks, sw.ms() / 1000.0);
    return g_fails ? kExitSelftest : kExitOk;
}

}  // namespace assay
