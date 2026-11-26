// assay · util.h - shared helpers: errors, formatting, JSON emit and parse, a thread pool of last resort.
// Pure std; no windows.h here.
#pragma once
#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace assay {

constexpr const char* kVersion = "0.1.0";

// Exit codes (README, "Exit codes"). 1 always means "the check ran and the answer is no".
constexpr int kExitOk = 0;
constexpr int kExitNo = 1;
constexpr int kExitError = 2;
constexpr int kExitSelftest = 3;

// Every failure the tool reports on purpose: a short code, one sentence, and optional detail lines
// (for example every adapter matrix that could not be mapped: none is ever dropped quietly).
struct Fail : std::runtime_error {
    std::string code;
    std::vector<std::string> details;
    Fail(std::string c, const std::string& msg) : std::runtime_error(msg), code(std::move(c)) {}
    Fail(std::string c, const std::string& msg, std::vector<std::string> d)
        : std::runtime_error(msg), code(std::move(c)), details(std::move(d)) {}
};

inline std::string ssprintf(const char* f, ...) {
    va_list ap, ap2;
    va_start(ap, f);
    va_copy(ap2, ap);
    char buf[512];
    const int n = vsnprintf(buf, sizeof buf, f, ap);
    va_end(ap);
    std::string out;
    if (n >= 0) {
        if ((size_t)n < sizeof buf) {
            out.assign(buf, (size_t)n);
        } else {
            out.resize((size_t)n);
            vsnprintf(out.data(), (size_t)n + 1, f, ap2);
        }
    }
    va_end(ap2);
    return out;
}

// 6642544288 -> "6,642,544,288"
inline std::string with_commas(uint64_t v) {
    std::string d = std::to_string(v), out;
    const size_t n = d.size();
    for (size_t i = 0; i < n; ++i) {
        out += d[i];
        if ((n - 1 - i) % 3 == 0 && i + 1 < n) out += ',';
    }
    return out;
}

inline std::string human_bytes(uint64_t b) {
    if (b < (1ull << 10)) return ssprintf("%llu B", (unsigned long long)b);
    if (b < (1ull << 20)) return ssprintf("%.1f KB", (double)b / 1024.0);
    if (b < (1ull << 30)) return ssprintf("%.1f MB", (double)b / 1048576.0);
    return ssprintf("%.2f GB", (double)b / 1073741824.0);
}

inline bool starts_with(std::string_view s, std::string_view p) { return s.size() >= p.size() && s.compare(0, p.size(), p) == 0; }
inline bool ends_with(std::string_view s, std::string_view p) {
    return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0;
}

inline std::string to_hex(const uint8_t* p, size_t n) {
    static const char* d = "0123456789abcdef";
    std::string s(n * 2, '0');
    for (size_t i = 0; i < n; ++i) {
        s[2 * i] = d[p[i] >> 4];
        s[2 * i + 1] = d[p[i] & 15];
    }
    return s;
}

struct Stopwatch {
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    double ms() const { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); }
};

// ======================================================================
// JSON emit
// ======================================================================
// Escapes for a JSON string. Bytes that are not well-formed UTF-8 become U+FFFD, so whatever a model
// file holds in a tensor name, the output is valid JSON and a hash covers the bytes that were printed.
inline std::string jesc(std::string_view s) {
    std::string o;
    o.reserve(s.size() + 8);
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        const unsigned char c = (unsigned char)s[i];
        if (c < 0x80) {
            switch (c) {
                case '"': o += "\\\""; break;
                case '\\': o += "\\\\"; break;
                case '\n': o += "\\n"; break;
                case '\r': o += "\\r"; break;
                case '\t': o += "\\t"; break;
                default:
                    if (c < 0x20 || c == 0x7F) o += ssprintf("\\u%04x", c);
                    else o += (char)c;
            }
            ++i;
            continue;
        }
        size_t len = 0;
        uint32_t cp = 0;
        if (c >= 0xC2 && c <= 0xDF) { len = 2; cp = c & 0x1Fu; }
        else if (c >= 0xE0 && c <= 0xEF) { len = 3; cp = c & 0x0Fu; }
        else if (c >= 0xF0 && c <= 0xF4) { len = 4; cp = c & 0x07u; }
        bool ok = len != 0 && i + len <= n;
        for (size_t k = 1; ok && k < len; ++k) {
            const unsigned char cc = (unsigned char)s[i + k];
            if ((cc & 0xC0) != 0x80) ok = false;
            cp = (cp << 6) | (cc & 0x3Fu);
        }
        if (ok && ((len == 3 && (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF))) || (len == 4 && (cp < 0x10000 || cp > 0x10FFFF))))
            ok = false;
        if (ok) {
            o.append(s.data() + i, len);
            i += len;
        } else {
            o += "\xEF\xBF\xBD";
            ++i;
        }
    }
    return o;
}
inline std::string jstr(std::string_view s) { return "\"" + jesc(s) + "\""; }

// Shortest text that reads back as the same double (std::to_chars); a non-finite value is null.
inline std::string jnum(double v) {
    if (!std::isfinite(v)) return "null";
    char buf[40];
    const auto r = std::to_chars(buf, buf + sizeof buf, v);
    return std::string(buf, (size_t)(r.ptr - buf));
}

// Append-only JSON writer with automatic commas. Key order is the call order, so the same result always
// prints as the same bytes: that is what a receipt hashes.
class JW {
public:
    JW& begin_obj() { pre(); s_ += '{'; first_.push_back(true); return *this; }
    JW& end_obj() { s_ += '}'; first_.pop_back(); return *this; }
    JW& begin_arr() { pre(); s_ += '['; first_.push_back(true); return *this; }
    JW& end_arr() { s_ += ']'; first_.pop_back(); return *this; }
    JW& key(std::string_view k) { comma(); s_ += '"'; s_ += jesc(k); s_ += "\":"; keyed_ = true; return *this; }
    JW& str(std::string_view v) { pre(); s_ += '"'; s_ += jesc(v); s_ += '"'; return *this; }
    JW& num(double v) { pre(); s_ += jnum(v); return *this; }
    JW& u64(uint64_t v) { pre(); s_ += std::to_string(v); return *this; }
    JW& i64(int64_t v) { pre(); s_ += std::to_string(v); return *this; }
    JW& boolean(bool v) { pre(); s_ += v ? "true" : "false"; return *this; }
    JW& null() { pre(); s_ += "null"; return *this; }
    JW& raw(std::string_view json) { pre(); s_ += json; return *this; }
    JW& ks(std::string_view k, std::string_view v) { return key(k).str(v); }
    JW& kn(std::string_view k, double v) { return key(k).num(v); }
    JW& ku(std::string_view k, uint64_t v) { return key(k).u64(v); }
    JW& ki(std::string_view k, int64_t v) { return key(k).i64(v); }
    JW& kb(std::string_view k, bool v) { return key(k).boolean(v); }
    JW& knull(std::string_view k) { return key(k).null(); }
    JW& kraw(std::string_view k, std::string_view json) { return key(k).raw(json); }
    const std::string& text() const { return s_; }
    std::string take() { return std::move(s_); }

private:
    void comma() {
        if (!first_.empty()) {
            if (!first_.back()) s_ += ',';
            first_.back() = false;
        }
    }
    void pre() {
        if (keyed_) keyed_ = false;
        else comma();
    }
    std::string s_;
    std::vector<bool> first_;
    bool keyed_ = false;
};

// ======================================================================
// JSON parse (safetensors headers, adapter_config.json, the shard index, MCP requests). Strict, bounded.
// ======================================================================
struct JV {
    enum T : uint8_t { Null, Bool, Num, Str, Arr, Obj } t = Null;
    bool b = false;
    double num = 0;
    std::string s;  // Str: the text. Num: the token as written (offsets are read from it exactly).
    std::vector<JV> arr;
    std::vector<std::pair<std::string, JV>> obj;  // in file order

    const JV* get(std::string_view k) const {
        for (const auto& kv : obj)
            if (kv.first == k) return &kv.second;
        return nullptr;
    }
    bool is_obj() const { return t == Obj; }
    bool is_arr() const { return t == Arr; }
    bool is_str() const { return t == Str; }
    bool is_num() const { return t == Num; }
    double as_num(double d) const { return t == Num ? num : d; }
    bool as_bool(bool d) const { return t == Bool ? b : d; }
    std::string as_str(const char* d) const { return t == Str ? s : std::string(d); }
    // A non-negative integer written without fraction or exponent, read exactly.
    bool as_u64(uint64_t& out) const {
        if (t != Num || s.empty()) return false;
        const auto r = std::from_chars(s.data(), s.data() + s.size(), out);
        return r.ec == std::errc{} && r.ptr == s.data() + s.size();
    }
};

namespace detail {
struct JP {
    std::string_view in;
    size_t i = 0;
    std::string err;
    bool fail(const char* what) {
        if (err.empty()) err = ssprintf("%s at byte %zu", what, i);
        return false;
    }
    void ws() {
        while (i < in.size() && (in[i] == ' ' || in[i] == '\t' || in[i] == '\r' || in[i] == '\n')) ++i;
    }
    static int hexv(char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    }
    bool hex4(unsigned& cp) {
        if (i + 4 > in.size()) return fail("truncated \\u escape");
        cp = 0;
        for (int k = 0; k < 4; ++k) {
            const int h = hexv(in[i + (size_t)k]);
            if (h < 0) return fail("bad \\u escape");
            cp = (cp << 4) | (unsigned)h;
        }
        i += 4;
        return true;
    }
    static void put_utf8(std::string& out, unsigned cp) {
        if (cp < 0x80) out += (char)cp;
        else if (cp < 0x800) {
            out += (char)(0xC0 | (cp >> 6));
            out += (char)(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            out += (char)(0xE0 | (cp >> 12));
            out += (char)(0x80 | ((cp >> 6) & 0x3F));
            out += (char)(0x80 | (cp & 0x3F));
        } else {
            out += (char)(0xF0 | (cp >> 18));
            out += (char)(0x80 | ((cp >> 12) & 0x3F));
            out += (char)(0x80 | ((cp >> 6) & 0x3F));
            out += (char)(0x80 | (cp & 0x3F));
        }
    }
    bool string(std::string& out) {
        if (i >= in.size() || in[i] != '"') return fail("expected a string");
        ++i;
        out.clear();
        while (i < in.size()) {
            const char c = in[i++];
            if (c == '"') return true;
            if ((unsigned char)c < 0x20) return fail("control character in a string");
            if (c != '\\') { out += c; continue; }
            if (i >= in.size()) break;
            const char e = in[i++];
            switch (e) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'n': out += '\n'; break;
                case 't': out += '\t'; break;
                case 'r': out += '\r'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'u': {
                    unsigned cp = 0;
                    if (!hex4(cp)) return false;
                    if (cp >= 0xD800 && cp <= 0xDBFF && i + 6 <= in.size() && in[i] == '\\' && in[i + 1] == 'u') {
                        const size_t save = i;
                        i += 2;
                        unsigned lo = 0;
                        if (!hex4(lo)) return false;
                        if (lo >= 0xDC00 && lo <= 0xDFFF) cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        else i = save;
                    }
                    if (cp >= 0xD800 && cp <= 0xDFFF) cp = 0xFFFD;  // a lone surrogate
                    put_utf8(out, cp);
                    break;
                }
                default: return fail("bad escape");
            }
        }
        return fail("unterminated string");
    }
    bool number(JV& out) {
        const size_t start = i;
        if (i < in.size() && in[i] == '-') ++i;
        if (i >= in.size() || in[i] < '0' || in[i] > '9') return fail("bad number");
        if (in[i] == '0') ++i;
        else
            while (i < in.size() && in[i] >= '0' && in[i] <= '9') ++i;
        if (i < in.size() && in[i] == '.') {
            ++i;
            if (i >= in.size() || in[i] < '0' || in[i] > '9') return fail("bad number");
            while (i < in.size() && in[i] >= '0' && in[i] <= '9') ++i;
        }
        if (i < in.size() && (in[i] == 'e' || in[i] == 'E')) {
            ++i;
            if (i < in.size() && (in[i] == '+' || in[i] == '-')) ++i;
            if (i >= in.size() || in[i] < '0' || in[i] > '9') return fail("bad number");
            while (i < in.size() && in[i] >= '0' && in[i] <= '9') ++i;
        }
        out.t = JV::Num;
        out.s.assign(in.data() + start, i - start);
        out.num = strtod(out.s.c_str(), nullptr);
        return true;
    }
    bool value(JV& out, int depth) {
        if (depth > 64) return fail("nested too deeply");
        ws();
        if (i >= in.size()) return fail("unexpected end");
        const char c = in[i];
        if (c == '{') {
            out.t = JV::Obj;
            ++i;
            ws();
            if (i < in.size() && in[i] == '}') { ++i; return true; }
            for (;;) {
                ws();
                std::string k;
                if (!string(k)) return false;
                for (const auto& kv : out.obj)
                    if (kv.first == k) return fail("duplicate key");
                ws();
                if (i >= in.size() || in[i] != ':') return fail("expected ':'");
                ++i;
                JV v;
                if (!value(v, depth + 1)) return false;
                out.obj.emplace_back(std::move(k), std::move(v));
                ws();
                if (i < in.size() && in[i] == ',') { ++i; continue; }
                if (i < in.size() && in[i] == '}') { ++i; return true; }
                return fail("expected ',' or '}'");
            }
        }
        if (c == '[') {
            out.t = JV::Arr;
            ++i;
            ws();
            if (i < in.size() && in[i] == ']') { ++i; return true; }
            for (;;) {
                JV v;
                if (!value(v, depth + 1)) return false;
                out.arr.push_back(std::move(v));
                ws();
                if (i < in.size() && in[i] == ',') { ++i; continue; }
                if (i < in.size() && in[i] == ']') { ++i; return true; }
                return fail("expected ',' or ']'");
            }
        }
        if (c == '"') { out.t = JV::Str; return string(out.s); }
        if (in.compare(i, 4, "true") == 0) { out.t = JV::Bool; out.b = true; i += 4; return true; }
        if (in.compare(i, 5, "false") == 0) { out.t = JV::Bool; out.b = false; i += 5; return true; }
        if (in.compare(i, 4, "null") == 0) { out.t = JV::Null; i += 4; return true; }
        return number(out);
    }
};
}  // namespace detail

// Parses one JSON value that fills the whole input (surrounding whitespace allowed). A duplicate key in an
// object is an error: in a safetensors header it would be two tensors with one name.
// Object lookup is a linear scan, so the duplicate check costs n^2/2 comparisons: nothing for the headers
// this reads (hundreds to a few thousand keys).
inline bool jparse(std::string_view in, JV& out, std::string& err) {
    detail::JP p;
    p.in = in;
    out = JV{};
    if (!p.value(out, 0)) { err = p.err; return false; }
    p.ws();
    if (p.i != in.size()) { err = ssprintf("unexpected text after the JSON value at byte %zu", p.i); return false; }
    return true;
}

// ======================================================================
// Work sharing: n independent items over up to `threads` threads. Item i always computes the same thing,
// so results do not depend on the thread count. The first exception thrown by an item is rethrown here.
// ======================================================================
inline void parallel_for(size_t n, int threads, const std::function<void(size_t)>& fn) {
    if (n == 0) return;
    const size_t nt = std::min<size_t>(n, (size_t)std::max(1, threads));
    std::atomic<size_t> next{ 0 };
    std::exception_ptr first;
    std::mutex mu;
    auto work = [&] {
        for (;;) {
            const size_t i = next.fetch_add(1);
            if (i >= n) return;
            try {
                fn(i);
            } catch (...) {
                std::lock_guard<std::mutex> lk(mu);
                if (!first) first = std::current_exception();
                next.store(n);
                return;
            }
        }
    };
    if (nt == 1) {
        work();
    } else {
        std::vector<std::thread> pool;
        pool.reserve(nt);
        for (size_t t = 0; t < nt; ++t) pool.emplace_back(work);
        for (auto& t : pool) t.join();
    }
    if (first) std::rethrow_exception(first);
}

inline double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

}  // namespace assay
