// assay · model.cpp - the safetensors and GGUF header readers, and value access through the mapping.
//
// safetensors: 8 bytes (little-endian header length N), N bytes of JSON, then raw tensor data.
//              Each JSON entry: {"dtype": "...", "shape": [...], "data_offsets": [begin, end]} relative to the data.
// GGUF v2/v3 : "GGUF", version, tensor count, key-value count, the key-values, the tensor infos
//              (name, dimensions innermost first, ggml type, offset), padding to the alignment, tensor data.
// Every read of a header is bounds-checked: a truncated or hostile file gets an error, never a wild read.
#include "model.h"

#include <algorithm>

#include "util.h"

namespace assay {

std::string shape_text(const std::vector<uint64_t>& shape) {
    std::string s = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i) s += ", ";
        s += std::to_string(shape[i]);
    }
    return s + "]";
}

static bool mul_overflows(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0 && b > UINT64_MAX / a) return true;
    out = a * b;
    return false;
}

// ======================================================================
// values
// ======================================================================
static void byte_range(const Tensor& t, uint64_t e0, uint64_t n, uint64_t& off, uint64_t& len) {
    const DTypeInfo& info = dtype_info(t.dtype);
    const uint64_t be = info.block_elems, bb = info.block_bytes;
    if (n == 0 || bb == 0) { off = 0; len = 0; return; }
    const uint64_t b0 = e0 / be, b1 = (e0 + n - 1) / be;
    off = b0 * bb;
    len = (b1 - b0 + 1) * bb;
}

void Model::prefetch(const Tensor& t, uint64_t elem0, uint64_t n) const {
    if (elem0 >= t.elems) return;
    n = std::min(n, t.elems - elem0);
    uint64_t off = 0, len = 0;
    byte_range(t, elem0, n, off, len);
    if (len) files[(size_t)t.file].map->prefetch(t.offset + off, len);
}

void Model::release(const Tensor& t, uint64_t elem0, uint64_t n) const {
    if (elem0 >= t.elems) return;
    n = std::min(n, t.elems - elem0);
    uint64_t off = 0, len = 0;
    byte_range(t, elem0, n, off, len);
    if (len) files[(size_t)t.file].map->release(t.offset + off, len);
}

void Model::read_f32(const Tensor& t, uint64_t e0, uint64_t n, float* out) const {
    if (n == 0) return;
    if (e0 > t.elems || n > t.elems - e0) throw Fail("E_INTERNAL", "value range outside tensor " + t.name);
    const DTypeInfo& info = dtype_info(t.dtype);
    if (!info.decodable)
        throw Fail("E_TYPE", "tensor " + t.name + " is stored as " + t.type_name + ", which this version of assay cannot turn into numbers");
    const uint8_t* base = bytes(t);
    const uint64_t be = info.block_elems, bb = info.block_bytes;
    if (be == 1) {
        decode_blocks(t.dtype, base + e0 * bb, (size_t)n, out);
        return;
    }
    float tmp[256];  // the largest block
    if (be > 256) throw Fail("E_INTERNAL", "block larger than the scratch buffer");
    uint64_t e = e0, left = n;
    if (e % be) {  // the range starts inside a block
        decode_blocks(t.dtype, base + (e / be) * bb, 1, tmp);
        const uint64_t take = std::min(left, be - e % be);
        memcpy(out, tmp + e % be, (size_t)take * sizeof(float));
        out += take;
        e += take;
        left -= take;
    }
    const uint64_t whole = left / be;
    if (whole) {
        decode_blocks(t.dtype, base + (e / be) * bb, (size_t)whole, out);
        out += whole * be;
        e += whole * be;
        left -= whole * be;
    }
    if (left) {  // the range ends inside a block
        decode_blocks(t.dtype, base + (e / be) * bb, 1, tmp);
        memcpy(out, tmp, (size_t)left * sizeof(float));
    }
}

// ======================================================================
// safetensors
// ======================================================================
static void parse_safetensors(Model& m, int file_index) {
    SourceFile& sf = m.files[(size_t)file_index];
    const MapFile& f = *sf.map;
    const std::string where = path_slashes(sf.path);
    if (f.size() < 8) throw Fail("E_FORMAT", where + ": too small to be a safetensors file");
    uint64_t hlen = 0;
    memcpy(&hlen, f.data(), 8);
    if (hlen < 2 || hlen > f.size() - 8)
        throw Fail("E_FORMAT", where + ": not a safetensors file (the header length field says " + with_commas(hlen) + " bytes, the file has " +
                                   with_commas(f.size()) + ")");
    if (hlen > 100ull * 1024 * 1024) throw Fail("E_FORMAT", where + ": the safetensors header is larger than 100 MB");
    JV root;
    std::string err;
    if (!jparse(std::string_view((const char*)f.data() + 8, (size_t)hlen), root, err) || !root.is_obj())
        throw Fail("E_FORMAT", where + ": the safetensors header is not a JSON object" + (err.empty() ? "" : " (" + err + ")"));
    const uint64_t data0 = 8 + hlen, data_len = f.size() - data0;
    sf.header_bytes = data0;
    const size_t first = m.tensors.size();
    for (const auto& [name, v] : root.obj) {
        if (name == "__metadata__") {
            if (!v.is_obj()) continue;
            for (const auto& [k, mv] : v.obj) {
                MetaItem it;
                it.key = k;
                it.type = "string";
                it.value = mv.is_str() ? mv.s : std::string();
                it.count = it.value.size();
                if (it.value.size() > 512) {
                    size_t cut = 512;
                    while (cut > 0 && ((unsigned char)it.value[cut] & 0xC0) == 0x80) --cut;
                    it.value.resize(cut);
                    it.truncated = true;
                }
                m.meta.push_back(std::move(it));
            }
            continue;
        }
        const JV* dt = v.get("dtype");
        const JV* sh = v.get("shape");
        const JV* off = v.get("data_offsets");
        if (!v.is_obj() || !dt || !dt->is_str() || !sh || !sh->is_arr() || !off || !off->is_arr() || off->arr.size() != 2)
            throw Fail("E_FORMAT", where + ": header entry for tensor " + name + " lacks dtype, shape or data_offsets");
        Tensor t;
        t.name = name;
        t.file = file_index;
        t.elems = 1;
        for (const JV& d : sh->arr) {
            uint64_t dim = 0;
            if (!d.as_u64(dim) || mul_overflows(t.elems, dim, t.elems))
                throw Fail("E_FORMAT", where + ": tensor " + name + " has a shape that is not a list of sizes");
            t.shape.push_back(dim);
        }
        uint64_t b = 0, e = 0;
        if (!off->arr[0].as_u64(b) || !off->arr[1].as_u64(e) || b > e || e > data_len)
            throw Fail("E_FORMAT", where + ": tensor " + name + " has data_offsets outside the file (the file may be truncated)");
        t.offset = data0 + b;
        t.nbytes = e - b;
        t.dtype = dtype_from_safetensors(dt->s);
        t.type_name = dt->s;
        if (t.dtype != DType::Unknown) {
            uint64_t want = 0;
            if (mul_overflows(t.elems, dtype_info(t.dtype).block_bytes, want) || want != t.nbytes)
                throw Fail("E_FORMAT", where + ": tensor " + name + " stores " + with_commas(t.nbytes) + " bytes, but its shape " + shape_text(t.shape) +
                                           " as " + t.type_name + " needs " + with_commas(want));
        }
        m.tensors.push_back(std::move(t));
    }
    // file order: by where the data sits (the JSON order is the writer's choice)
    std::stable_sort(m.tensors.begin() + (ptrdiff_t)first, m.tensors.end(), [](const Tensor& a, const Tensor& b) { return a.offset < b.offset; });
}

// ======================================================================
// GGUF
// ======================================================================
namespace {

struct Cur {
    const uint8_t* p;
    uint64_t n;
    uint64_t i;
    const std::string* where;
    void need(uint64_t k) const {
        if (k > n - i) throw Fail("E_FORMAT", *where + ": the GGUF header runs past the end of the file (truncated or corrupt)");
    }
    template <class T>
    T get() {
        need(sizeof(T));
        T v;
        memcpy(&v, p + i, sizeof(T));
        i += sizeof(T);
        return v;
    }
    std::string_view str() {
        const uint64_t len = get<uint64_t>();
        need(len);
        const std::string_view s((const char*)p + i, (size_t)len);
        i += len;
        return s;
    }
    void skip(uint64_t k) {
        need(k);
        i += k;
    }
};

const char* gguf_type_name(uint32_t t) {
    static const char* names[] = { "u8", "i8", "u16", "i16", "u32", "i32", "f32", "bool", "string", "array", "u64", "i64", "f64" };
    return t < 13 ? names[t] : "unknown";
}
uint32_t gguf_scalar_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}

// Reads one scalar as text (and as a number).
void gguf_scalar(Cur& c, uint32_t t, std::string& text, double& num) {
    switch (t) {
        case 0: { const auto v = c.get<uint8_t>(); text = std::to_string(v); num = v; break; }
        case 1: { const auto v = c.get<int8_t>(); text = std::to_string(v); num = v; break; }
        case 2: { const auto v = c.get<uint16_t>(); text = std::to_string(v); num = v; break; }
        case 3: { const auto v = c.get<int16_t>(); text = std::to_string(v); num = v; break; }
        case 4: { const auto v = c.get<uint32_t>(); text = std::to_string(v); num = v; break; }
        case 5: { const auto v = c.get<int32_t>(); text = std::to_string(v); num = v; break; }
        case 6: {  // printed as the shortest text that reads back as the same float32
            const auto v = c.get<float>();
            char buf[40];
            const auto r = std::to_chars(buf, buf + sizeof buf, v);
            text = std::isfinite(v) ? std::string(buf, (size_t)(r.ptr - buf)) : std::string("null");
            num = (double)v;
            break;
        }
        case 7: { const auto v = c.get<uint8_t>(); text = v ? "true" : "false"; num = v ? 1 : 0; break; }
        case 10: { const auto v = c.get<uint64_t>(); text = std::to_string(v); num = (double)v; break; }
        case 11: { const auto v = c.get<int64_t>(); text = std::to_string(v); num = (double)v; break; }
        case 12: { const auto v = c.get<double>(); text = jnum(v); num = v; break; }
        default: throw Fail("E_FORMAT", *c.where + ": unknown GGUF value type " + std::to_string(t));
    }
}

std::string cut_utf8(std::string_view s, size_t max, bool& truncated) {
    if (s.size() <= max) { truncated = false; return std::string(s); }
    size_t cut = max;
    while (cut > 0 && ((unsigned char)s[cut] & 0xC0) == 0x80) --cut;
    truncated = true;
    return std::string(s.substr(0, cut));
}

// Steps over one value; arrays may nest.
void gguf_skip(Cur& c, uint32_t t, int depth) {
    if (t == 8) { c.str(); return; }
    if (t == 9) {
        if (depth > 8) throw Fail("E_FORMAT", *c.where + ": GGUF arrays nested too deeply");
        const uint32_t et = c.get<uint32_t>();
        const uint64_t count = c.get<uint64_t>();
        const uint32_t es = gguf_scalar_size(et);
        if (es) {
            if (count > (c.n - c.i) / es) c.need(UINT64_MAX);
            c.skip(count * es);
        } else {
            if (count > c.n - c.i) c.need(UINT64_MAX);  // every element takes at least one byte
            for (uint64_t k = 0; k < count; ++k) gguf_skip(c, et, depth + 1);
        }
        return;
    }
    const uint32_t s = gguf_scalar_size(t);
    if (!s) throw Fail("E_FORMAT", *c.where + ": unknown GGUF value type " + std::to_string(t));
    c.skip(s);
}

void gguf_value(Cur& c, uint32_t t, MetaItem& it) {
    it.type = gguf_type_name(t);
    if (t == 8) {
        const std::string_view s = c.str();
        it.count = s.size();
        it.value = cut_utf8(s, 512, it.truncated);
        return;
    }
    if (t == 9) {
        const uint64_t at = c.i;
        const uint32_t et = c.get<uint32_t>();
        const uint64_t count = c.get<uint64_t>();
        it.elem_type = gguf_type_name(et);
        it.count = count;
        if (gguf_scalar_size(et) && count <= 16) {  // short numeric arrays are worth showing
            std::string txt = "[";
            for (uint64_t k = 0; k < count; ++k) {
                std::string one;
                double num = 0;
                gguf_scalar(c, et, one, num);
                txt += (k ? ", " : "") + one;
            }
            it.value = txt + "]";
            return;
        }
        c.i = at;
        gguf_skip(c, t, 0);
        return;
    }
    gguf_scalar(c, t, it.value, it.num);
    it.is_num = true;
}

}  // namespace

static void parse_gguf(Model& m, int file_index) {
    SourceFile& sf = m.files[(size_t)file_index];
    const MapFile& f = *sf.map;
    const std::string where = path_slashes(sf.path);
    Cur c{ f.data(), f.size(), 0, &where };
    if (c.get<uint32_t>() != 0x46554747u) throw Fail("E_FORMAT", where + ": not a GGUF file");
    const uint32_t version = c.get<uint32_t>();
    if (version != 0 && (version & 0xFFFFu) == 0) throw Fail("E_FORMAT", where + ": big-endian GGUF files are not supported");
    if (version != 2 && version != 3) throw Fail("E_FORMAT", where + ": GGUF version " + std::to_string(version) + " is not supported (2 and 3 are)");
    const uint64_t n_tensors = c.get<uint64_t>();
    const uint64_t n_kv = c.get<uint64_t>();
    if (n_kv > f.size() / 13 || n_tensors > f.size() / 24)
        throw Fail("E_FORMAT", where + ": the GGUF header declares more entries than the file could hold (corrupt)");
    sf.gguf_version = version;
    uint32_t alignment = 32;
    for (uint64_t k = 0; k < n_kv; ++k) {
        MetaItem it;
        it.key = std::string(c.str());
        const uint32_t t = c.get<uint32_t>();
        gguf_value(c, t, it);
        if (it.key == "general.alignment") {
            if (it.type != "u32" || it.num < 1 || ((uint32_t)it.num & ((uint32_t)it.num - 1)) != 0)
                throw Fail("E_FORMAT", where + ": general.alignment is not a power of two");
            alignment = (uint32_t)it.num;
        }
        m.meta.push_back(std::move(it));
    }
    sf.alignment = alignment;
    struct Raw {
        std::string name;
        std::vector<uint64_t> dims;
        uint32_t type;
        uint64_t offset;
    };
    std::vector<Raw> raws;
    raws.reserve((size_t)n_tensors);
    for (uint64_t k = 0; k < n_tensors; ++k) {
        Raw r;
        r.name = std::string(c.str());
        const uint32_t nd = c.get<uint32_t>();
        if (nd > 8) throw Fail("E_FORMAT", where + ": tensor " + r.name + " declares " + std::to_string(nd) + " dimensions (corrupt)");
        for (uint32_t d = 0; d < nd; ++d) r.dims.push_back(c.get<uint64_t>());
        r.type = c.get<uint32_t>();
        r.offset = c.get<uint64_t>();
        raws.push_back(std::move(r));
    }
    uint64_t data0 = c.i;
    if (data0 % alignment) data0 += alignment - data0 % alignment;
    sf.header_bytes = std::min<uint64_t>(data0, f.size());
    for (Raw& r : raws) {
        Tensor t;
        t.name = std::move(r.name);
        t.file = file_index;
        t.dtype = dtype_from_gguf(r.type);
        if (t.dtype == DType::Unknown)
            throw Fail("E_FORMAT", where + ": tensor " + t.name + " has storage type id " + std::to_string(r.type) +
                                       ", which this version of assay does not know, so its size cannot be worked out");
        const DTypeInfo& info = dtype_info(t.dtype);
        t.type_name = info.name;
        t.elems = 1;
        for (const uint64_t d : r.dims)
            if (mul_overflows(t.elems, d, t.elems)) throw Fail("E_FORMAT", where + ": tensor " + t.name + " has impossible dimensions");
        t.shape.assign(r.dims.rbegin(), r.dims.rend());  // GGUF lists the innermost dimension first
        if (t.elems % info.block_elems)
            throw Fail("E_FORMAT", where + ": tensor " + t.name + " has " + with_commas(t.elems) + " values, not a whole number of " + info.name + " blocks");
        if (mul_overflows(t.elems / info.block_elems, info.block_bytes, t.nbytes))
            throw Fail("E_FORMAT", where + ": tensor " + t.name + " has impossible dimensions");
        if (data0 > f.size() || r.offset > f.size() - data0 || t.nbytes > f.size() - data0 - r.offset)
            throw Fail("E_FORMAT", where + ": tensor " + t.name + " ends past the end of the file (" + with_commas(f.size()) +
                                       " bytes): the file is truncated");
        t.offset = data0 + r.offset;
        m.tensors.push_back(std::move(t));
    }
}

// ======================================================================
// opening
// ======================================================================
static int add_file(Model& m, const std::string& path, const char* kind) {
    SourceFile sf;
    sf.path = path;
    sf.kind = kind;
    sf.map = MapFile::open(path);
    sf.bytes = sf.map->size();
    m.files.push_back(std::move(sf));
    return (int)m.files.size() - 1;
}

static void index_names(Model& m) {
    m.by_name.reserve(m.tensors.size() * 2);
    for (size_t i = 0; i < m.tensors.size(); ++i) {
        const auto ins = m.by_name.emplace(m.tensors[i].name, i);
        if (!ins.second) {
            const Tensor& a = m.tensors[ins.first->second];
            const Tensor& b = m.tensors[i];
            throw Fail("E_FORMAT", "tensor " + b.name + " appears twice (" + path_slashes(m.files[(size_t)a.file].path) + " and " +
                                       path_slashes(m.files[(size_t)b.file].path) + ")");
        }
    }
}

static void hash_headers(Model& m) {
    for (SourceFile& sf : m.files)
        if (sf.map && sf.header_sha256.empty()) sf.header_sha256 = sha256_hex(sf.map->data(), (size_t)sf.header_bytes);
}

static bool is_gguf(const MapFile& f) { return f.size() >= 4 && memcmp(f.data(), "GGUF", 4) == 0; }

static void open_folder(Model& m, const std::string& dir) {
    const std::string index_path = path_join(dir, "model.safetensors.index.json");
    if (path_is_file(index_path)) {
        const std::string text = read_text_file(index_path, 256ull << 20);
        JV root;
        std::string err;
        if (!jparse(text, root, err) || !root.is_obj()) throw Fail("E_FORMAT", path_slashes(index_path) + ": not a JSON object (" + err + ")");
        const JV* wm = root.get("weight_map");
        if (!wm || !wm->is_obj() || wm->obj.empty()) throw Fail("E_FORMAT", path_slashes(index_path) + ": no weight_map");
        std::vector<std::string> shards;
        for (const auto& [name, v] : wm->obj) {
            if (!v.is_str()) throw Fail("E_FORMAT", path_slashes(index_path) + ": weight_map entry for " + name + " is not a file name");
            if (v.s.find_first_of("/\\") != std::string::npos || v.s == "..")
                throw Fail("E_FORMAT", path_slashes(index_path) + ": weight_map names a file outside the folder (" + v.s + ")");
            if (std::find(shards.begin(), shards.end(), v.s) == shards.end()) shards.push_back(v.s);
        }
        std::sort(shards.begin(), shards.end());
        for (const std::string& s : shards) parse_safetensors(m, add_file(m, path_join(dir, s), "safetensors"));
        index_names(m);
        for (const auto& [name, v] : wm->obj) {  // the index is a claim; check it against the shards themselves
            const Tensor* t = m.find(name);
            if (!t || path_base(m.files[(size_t)t->file].path) != v.s)
                throw Fail("E_FORMAT", path_slashes(index_path) + ": says " + name + " is in " + v.s + ", but that shard does not hold it");
        }
        SourceFile side;
        side.path = index_path;
        side.kind = "json";
        side.bytes = side.header_bytes = text.size();
        side.header_sha256 = sha256_hex(text);
        m.files.push_back(std::move(side));
        return;
    }
    for (const char* single : { "adapter_model.safetensors", "model.safetensors" }) {
        const std::string p = path_join(dir, single);
        if (path_is_file(p)) {
            parse_safetensors(m, add_file(m, p, "safetensors"));
            index_names(m);
            return;
        }
    }
    bool any = false;
    for (const std::string& name : list_dir(dir)) {
        if (!ends_with(name, ".safetensors")) continue;
        parse_safetensors(m, add_file(m, path_join(dir, name), "safetensors"));
        any = true;
    }
    if (!any)
        throw Fail("E_OPEN", path_slashes(dir) + ": no safetensors model in this folder (looked for model.safetensors.index.json, "
                                                 "adapter_model.safetensors, model.safetensors, *.safetensors); name a .gguf file by its own path");
    index_names(m);
}

Model open_model(const std::string& path) {
    Model m;
    m.path = path;
    if (path_is_dir(path)) {
        m.format = "safetensors";
        open_folder(m, path);
    } else {
        const int fi = add_file(m, path, "safetensors");
        if (is_gguf(*m.files[(size_t)fi].map)) {
            m.files[(size_t)fi].kind = "gguf";
            m.format = "gguf";
            parse_gguf(m, fi);
        } else {
            m.format = "safetensors";
            parse_safetensors(m, fi);
        }
        index_names(m);
    }
    hash_headers(m);
    return m;
}

}  // namespace assay
