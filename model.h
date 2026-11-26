// assay · model.h - one view of a model on disk: safetensors (a file, or a folder of shards) and GGUF.
// Opening a model parses headers only; tensor data stays on disk until someone asks for values.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "dequant.h"
#include "os.h"

namespace assay {

struct Tensor {
    std::string name;
    std::vector<uint64_t> shape;  // outermost dimension first: a matrix is [rows, columns]. GGUF stores the reverse.
    DType dtype = DType::Unknown;
    std::string type_name;        // as printed: "BF16", "Q5_K"; an unknown safetensors dtype keeps the file's own word
    int file = 0;                 // index into Model::files
    uint64_t offset = 0;          // absolute byte offset of the data in that file
    uint64_t nbytes = 0;
    uint64_t elems = 0;
};

struct MetaItem {
    std::string key;
    std::string type;       // "string", "u32", "f32", "bool", "array", ...
    std::string value;      // scalars, strings (possibly cut) and short numeric arrays as text; else empty
    std::string elem_type;  // arrays: the element type
    uint64_t count = 0;     // arrays: number of items; strings: full length in bytes
    bool truncated = false; // the string was longer than `value` shows
    bool is_num = false;    // numeric scalars are also kept as a number
    double num = 0;
};

struct SourceFile {
    std::string path;              // as opened
    std::string kind;              // "safetensors" | "gguf" | "json"
    std::shared_ptr<MapFile> map;  // null for JSON side files
    uint64_t bytes = 0;
    uint64_t header_bytes = 0;     // the region a receipt hashes: everything before the tensor data
    std::string header_sha256;
    uint32_t gguf_version = 0;     // GGUF only
    uint32_t alignment = 0;        // GGUF only
};

struct Model {
    std::string path;    // as given
    std::string format;  // "safetensors" | "gguf"
    std::vector<SourceFile> files;
    std::vector<Tensor> tensors;  // file order
    std::vector<MetaItem> meta;
    std::unordered_map<std::string, size_t> by_name;

    const Tensor* find(const std::string& name) const {
        const auto it = by_name.find(name);
        return it == by_name.end() ? nullptr : &tensors[it->second];
    }
    const MetaItem* meta_find(const std::string& key) const {
        for (const auto& m : meta)
            if (m.key == key) return &m;
        return nullptr;
    }
    const uint8_t* bytes(const Tensor& t) const { return files[(size_t)t.file].map->data() + t.offset; }
    uint64_t tensor_bytes() const {
        uint64_t n = 0;
        for (const auto& t : tensors) n += t.nbytes;
        return n;
    }
    // Advisory read-ahead for values [elem0, elem0 + n) of a tensor, and the matching "done with these".
    void prefetch(const Tensor& t, uint64_t elem0, uint64_t n) const;
    void release(const Tensor& t, uint64_t elem0, uint64_t n) const;
    // Values [elem0, elem0 + n) of a tensor as float32, in storage order (row-major). Whole blocks are
    // decoded around a range that does not start or end on a block boundary. Throws Fail E_TYPE when the
    // storage type has no decoder.
    void read_f32(const Tensor& t, uint64_t elem0, uint64_t n, float* out) const;
};

// Opens a .safetensors file, a .gguf file, or a folder: a sharded model (model.safetensors.index.json),
// an adapter folder (adapter_model.safetensors), model.safetensors, or every *.safetensors in it.
// Throws Fail (E_OPEN, E_FORMAT).
Model open_model(const std::string& path);

std::string shape_text(const std::vector<uint64_t>& shape);  // "[4096, 12288]"

}  // namespace assay
