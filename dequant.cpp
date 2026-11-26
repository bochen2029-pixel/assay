// assay · dequant.cpp - turning stored tensor bytes into float32 values.
//
// The block layouts and the decoding arithmetic for the Q* types are ported from llama.cpp's ggml:
// ggml/src/ggml-common.h (block structs) and ggml/src/ggml-quants.c (dequantize_row_*), build b9627.
// That code is under the MIT License:
//
//   Copyright (c) 2023-2026 The ggml authors
//
//   Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
//   associated documentation files (the "Software"), to deal in the Software without restriction,
//   including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense,
//   and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so,
//   subject to the following conditions:
//
//   The above copyright notice and this permission notice shall be included in all copies or substantial
//   portions of the Software.
//
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT
//   LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
//   IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
//   WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
//
// What is different from the original: blocks are read from unaligned bytes at explicit offsets instead of
// through structs, and every product and sum is a separate float32 operation (no fused multiply-add), so
// the values are the same on every machine and equal to gguf-py's quants.dequantize bit for bit.
#include "dequant.h"

#include "util.h"

#pragma fp_contract(off)

namespace assay {

static const DTypeInfo kInfo[(size_t)DType::Count] = {
    { "UNKNOWN", 1, 0, false },
    { "F32", 1, 4, true },
    { "F16", 1, 2, true },
    { "BF16", 1, 2, true },
    { "F64", 1, 8, false },
    { "I8", 1, 1, false },
    { "I16", 1, 2, false },
    { "I32", 1, 4, false },
    { "I64", 1, 8, false },
    { "U8", 1, 1, false },
    { "U16", 1, 2, false },
    { "U32", 1, 4, false },
    { "U64", 1, 8, false },
    { "BOOL", 1, 1, false },
    { "Q4_0", 32, 18, true },
    { "Q4_1", 32, 20, true },
    { "Q5_0", 32, 22, true },
    { "Q5_1", 32, 24, true },
    { "Q8_0", 32, 34, true },
    { "Q8_1", 32, 36, false },
    { "Q2_K", 256, 84, true },
    { "Q3_K", 256, 110, true },
    { "Q4_K", 256, 144, true },
    { "Q5_K", 256, 176, true },
    { "Q6_K", 256, 210, true },
    { "Q8_K", 256, 292, false },
    { "IQ2_XXS", 256, 66, false },
    { "IQ2_XS", 256, 74, false },
    { "IQ3_XXS", 256, 98, false },
    { "IQ1_S", 256, 50, false },
    { "IQ4_NL", 32, 18, false },
    { "IQ3_S", 256, 110, false },
    { "IQ2_S", 256, 82, false },
    { "IQ4_XS", 256, 136, false },
    { "IQ1_M", 256, 56, false },
    { "TQ1_0", 256, 54, false },
    { "TQ2_0", 256, 66, false },
    { "MXFP4", 32, 17, false },
    { "NVFP4", 64, 36, false },
    { "Q1_0", 128, 18, false },
};

const DTypeInfo& dtype_info(DType t) {
    const size_t i = (size_t)t;
    return kInfo[i < (size_t)DType::Count ? i : 0];
}

// ggml_type ids as GGUF stores them (ggml.h, enum ggml_type). Ids 4, 5, 31-33 and 36-38 were removed upstream.
DType dtype_from_gguf(uint32_t id) {
    switch (id) {
        case 0: return DType::F32;
        case 1: return DType::F16;
        case 2: return DType::Q4_0;
        case 3: return DType::Q4_1;
        case 6: return DType::Q5_0;
        case 7: return DType::Q5_1;
        case 8: return DType::Q8_0;
        case 9: return DType::Q8_1;
        case 10: return DType::Q2_K;
        case 11: return DType::Q3_K;
        case 12: return DType::Q4_K;
        case 13: return DType::Q5_K;
        case 14: return DType::Q6_K;
        case 15: return DType::Q8_K;
        case 16: return DType::IQ2_XXS;
        case 17: return DType::IQ2_XS;
        case 18: return DType::IQ3_XXS;
        case 19: return DType::IQ1_S;
        case 20: return DType::IQ4_NL;
        case 21: return DType::IQ3_S;
        case 22: return DType::IQ2_S;
        case 23: return DType::IQ4_XS;
        case 24: return DType::I8;
        case 25: return DType::I16;
        case 26: return DType::I32;
        case 27: return DType::I64;
        case 28: return DType::F64;
        case 29: return DType::IQ1_M;
        case 30: return DType::BF16;
        case 34: return DType::TQ1_0;
        case 35: return DType::TQ2_0;
        case 39: return DType::MXFP4;
        case 40: return DType::NVFP4;
        case 41: return DType::Q1_0;
        default: return DType::Unknown;
    }
}

DType dtype_from_safetensors(std::string_view n) {
    static const DType plain[] = { DType::F32, DType::F16, DType::BF16, DType::F64, DType::I8,  DType::I16, DType::I32,
                                   DType::I64, DType::U8,  DType::U16,  DType::U32, DType::U64, DType::Bool };
    for (const DType t : plain)
        if (n == dtype_info(t).name) return t;
    return DType::Unknown;
}

// ----------------------------------------------------------------------
// little-endian field readers (blocks are not aligned in a mapped file)
// ----------------------------------------------------------------------
static inline uint16_t rd16(const uint8_t* p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}
static inline uint32_t rd32(const uint8_t* p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}
static inline float half(const uint8_t* p) { return f16_to_f32(rd16(p)); }

// ----------------------------------------------------------------------
// 32-value blocks
// ----------------------------------------------------------------------
// block_q4_0: half d; uint8 qs[16]                                   (18 bytes)
static void dec_q4_0(const uint8_t* x, float* y) {
    const float d = half(x);
    const uint8_t* qs = x + 2;
    for (int j = 0; j < 16; ++j) {
        const int x0 = (qs[j] & 0x0F) - 8;
        const int x1 = (qs[j] >> 4) - 8;
        y[j] = (float)x0 * d;
        y[j + 16] = (float)x1 * d;
    }
}

// block_q4_1: half d; half m; uint8 qs[16]                           (20 bytes)
static void dec_q4_1(const uint8_t* x, float* y) {
    const float d = half(x), m = half(x + 2);
    const uint8_t* qs = x + 4;
    for (int j = 0; j < 16; ++j) {
        const int x0 = qs[j] & 0x0F;
        const int x1 = qs[j] >> 4;
        y[j] = (float)x0 * d + m;
        y[j + 16] = (float)x1 * d + m;
    }
}

// block_q5_0: half d; uint8 qh[4]; uint8 qs[16]                      (22 bytes)
static void dec_q5_0(const uint8_t* x, float* y) {
    const float d = half(x);
    const uint32_t qh = rd32(x + 2);
    const uint8_t* qs = x + 6;
    for (int j = 0; j < 16; ++j) {
        const uint32_t xh_0 = ((qh >> (j + 0)) << 4) & 0x10u;
        const uint32_t xh_1 = (qh >> (j + 12)) & 0x10u;
        const int x0 = (int)((qs[j] & 0x0Fu) | xh_0) - 16;
        const int x1 = (int)((uint32_t)(qs[j] >> 4) | xh_1) - 16;
        y[j] = (float)x0 * d;
        y[j + 16] = (float)x1 * d;
    }
}

// block_q5_1: half d; half m; uint8 qh[4]; uint8 qs[16]              (24 bytes)
static void dec_q5_1(const uint8_t* x, float* y) {
    const float d = half(x), m = half(x + 2);
    const uint32_t qh = rd32(x + 4);
    const uint8_t* qs = x + 8;
    for (int j = 0; j < 16; ++j) {
        const uint32_t xh_0 = ((qh >> (j + 0)) << 4) & 0x10u;
        const uint32_t xh_1 = (qh >> (j + 12)) & 0x10u;
        const int x0 = (int)((qs[j] & 0x0Fu) | xh_0);
        const int x1 = (int)((uint32_t)(qs[j] >> 4) | xh_1);
        y[j] = (float)x0 * d + m;
        y[j + 16] = (float)x1 * d + m;
    }
}

// block_q8_0: half d; int8 qs[32]                                    (34 bytes)
static void dec_q8_0(const uint8_t* x, float* y) {
    const float d = half(x);
    const int8_t* qs = (const int8_t*)(x + 2);
    for (int j = 0; j < 32; ++j) y[j] = (float)qs[j] * d;
}

// ----------------------------------------------------------------------
// 256-value "K" super-blocks
// ----------------------------------------------------------------------
// block_q2_K: uint8 scales[16]; uint8 qs[64]; half d; half dmin      (84 bytes)
static void dec_q2_k(const uint8_t* x, float* y) {
    const uint8_t* scales = x;
    const uint8_t* q = x + 16;
    const float d = half(x + 80), mn = half(x + 82);
    int is = 0;
    for (int n = 0; n < 256; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc = scales[is++];
            float dl = d * (float)(sc & 0xF), ml = mn * (float)(sc >> 4);
            for (int l = 0; l < 16; ++l) *y++ = dl * (float)((q[l] >> shift) & 3) - ml;
            sc = scales[is++];
            dl = d * (float)(sc & 0xF);
            ml = mn * (float)(sc >> 4);
            for (int l = 0; l < 16; ++l) *y++ = dl * (float)((q[l + 16] >> shift) & 3) - ml;
            shift += 2;
        }
        q += 32;
    }
}

// block_q3_K: uint8 hmask[32]; uint8 qs[64]; uint8 scales[12]; half d (110 bytes)
static void dec_q3_k(const uint8_t* x, float* y) {
    const uint8_t* hm = x;
    const uint8_t* q = x + 32;
    const float d_all = half(x + 108);
    const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;
    uint32_t aux[4] = { 0, 0, 0, 0 };  // sixteen 6-bit scales, unpacked to one byte each
    memcpy(aux, x + 96, 12);
    const uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    int8_t scales[16];
    memcpy(scales, aux, 16);
    int is = 0;
    unsigned m = 1;
    for (int n = 0; n < 256; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            float dl = d_all * (float)(scales[is++] - 32);
            for (int l = 0; l < 16; ++l) *y++ = dl * (float)((int)((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
            dl = d_all * (float)(scales[is++] - 32);
            for (int l = 0; l < 16; ++l) *y++ = dl * (float)((int)((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
            shift += 2;
            m <<= 1;
        }
        q += 32;
    }
}

// The 12 scale bytes of Q4_K and Q5_K hold eight 6-bit scales and eight 6-bit minimums.
static inline void scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = (uint8_t)(q[j] & 63);
        m = (uint8_t)(q[j + 4] & 63);
    } else {
        d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

// block_q4_K: half d; half dmin; uint8 scales[12]; uint8 qs[128]     (144 bytes)
static void dec_q4_k(const uint8_t* x, float* y) {
    const float d = half(x), mn = half(x + 2);
    const uint8_t* scales = x + 4;
    const uint8_t* q = x + 16;
    int is = 0;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc, m;
        scale_min_k4(is + 0, scales, sc, m);
        const float d1 = d * (float)sc, m1 = mn * (float)m;
        scale_min_k4(is + 1, scales, sc, m);
        const float d2 = d * (float)sc, m2 = mn * (float)m;
        for (int l = 0; l < 32; ++l) *y++ = d1 * (float)(q[l] & 0xF) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * (float)(q[l] >> 4) - m2;
        q += 32;
        is += 2;
    }
}

// block_q5_K: half d; half dmin; uint8 scales[12]; uint8 qh[32]; uint8 qs[128]  (176 bytes)
static void dec_q5_k(const uint8_t* x, float* y) {
    const float d = half(x), mn = half(x + 2);
    const uint8_t* scales = x + 4;
    const uint8_t* qh = x + 16;
    const uint8_t* ql = x + 48;
    int is = 0;
    unsigned u1 = 1, u2 = 2;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc, m;
        scale_min_k4(is + 0, scales, sc, m);
        const float d1 = d * (float)sc, m1 = mn * (float)m;
        scale_min_k4(is + 1, scales, sc, m);
        const float d2 = d * (float)sc, m2 = mn * (float)m;
        for (int l = 0; l < 32; ++l) *y++ = d1 * (float)((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * (float)((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
        ql += 32;
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }
}

// block_q6_K: uint8 ql[128]; uint8 qh[64]; int8 scales[16]; half d   (210 bytes)
static void dec_q6_k(const uint8_t* x, float* y) {
    const uint8_t* ql = x;
    const uint8_t* qh = x + 128;
    const int8_t* sc = (const int8_t*)(x + 192);
    const float d = half(x + 208);
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = (int)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int q3 = (int)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l + 0] = d * (float)sc[is + 0] * (float)q1;
            y[l + 32] = d * (float)sc[is + 2] * (float)q2;
            y[l + 64] = d * (float)sc[is + 4] * (float)q3;
            y[l + 96] = d * (float)sc[is + 6] * (float)q4;
        }
        y += 128;
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

void decode_blocks(DType t, const uint8_t* src, size_t nblocks, float* dst) {
    const DTypeInfo& info = dtype_info(t);
    if (!info.decodable) throw Fail("E_TYPE", std::string("no decoder for storage type ") + info.name + " in this version of assay");
    switch (t) {
        case DType::F32:
            memcpy(dst, src, nblocks * 4);
            return;
        case DType::F16:
            for (size_t i = 0; i < nblocks; ++i) dst[i] = f16_to_f32(rd16(src + 2 * i));
            return;
        case DType::BF16:
            for (size_t i = 0; i < nblocks; ++i) dst[i] = bf16_to_f32(rd16(src + 2 * i));
            return;
        default: break;
    }
    void (*one)(const uint8_t*, float*) = nullptr;
    switch (t) {
        case DType::Q4_0: one = dec_q4_0; break;
        case DType::Q4_1: one = dec_q4_1; break;
        case DType::Q5_0: one = dec_q5_0; break;
        case DType::Q5_1: one = dec_q5_1; break;
        case DType::Q8_0: one = dec_q8_0; break;
        case DType::Q2_K: one = dec_q2_k; break;
        case DType::Q3_K: one = dec_q3_k; break;
        case DType::Q4_K: one = dec_q4_k; break;
        case DType::Q5_K: one = dec_q5_k; break;
        case DType::Q6_K: one = dec_q6_k; break;
        default: throw Fail("E_INTERNAL", std::string("decoder table is missing ") + info.name);
    }
    const size_t be = info.block_elems, bb = info.block_bytes;
    for (size_t i = 0; i < nblocks; ++i) one(src + i * bb, dst + i * be);
}

}  // namespace assay
