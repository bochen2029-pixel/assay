// assay · dequant.h - storage types (safetensors dtypes and GGUF/ggml tensor types) and their decoders.
// Pure std. The block decoders in dequant.cpp are ported from llama.cpp's ggml (MIT); see that file.
#pragma once
#include <cstdint>
#include <cstring>
#include <string_view>

namespace assay {

enum class DType : uint8_t {
    Unknown = 0,
    // plain element types (safetensors and GGUF)
    F32, F16, BF16, F64, I8, I16, I32, I64, U8, U16, U32, U64, Bool,
    // GGUF block quantisations
    Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K,
    IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, IQ1_M, TQ1_0, TQ2_0, MXFP4, NVFP4, Q1_0,
    Count
};

struct DTypeInfo {
    const char* name;      // as assay prints it ("BF16", "Q5_K")
    uint32_t block_elems;  // values per block (1 for plain types)
    uint32_t block_bytes;  // stored bytes per block
    bool decodable;        // assay can turn it into float32 values
};

const DTypeInfo& dtype_info(DType t);
DType dtype_from_gguf(uint32_t ggml_type_id);        // Unknown when the id is not a known tensor type
DType dtype_from_safetensors(std::string_view name);  // Unknown when the name is not a known dtype

// Decodes `nblocks` whole blocks of type `t` at `src` into nblocks * block_elems float32 values.
// Throws Fail E_TYPE when the type has no decoder. `src` need not be aligned.
void decode_blocks(DType t, const uint8_t* src, size_t nblocks, float* dst);

// IEEE 754 binary16 to binary32, exact for every pattern (a NaN keeps its payload).
inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;  // +0 or -0
        } else {          // subnormal: man * 2^-24, renormalised
            uint32_t e = 113;
            do {
                man <<= 1;
                --e;
            } while (!(man & 0x400u));
            bits = sign | (e << 23) | ((man & 0x3FFu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);  // infinity or NaN
    } else {
        bits = sign | ((exp + 112u) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

// bfloat16 is the top half of a binary32.
inline float bf16_to_f32(uint16_t h) {
    const uint32_t bits = (uint32_t)h << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

}  // namespace assay
