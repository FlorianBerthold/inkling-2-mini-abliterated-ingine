// Routed-expert decode to BF16 (ported from engine/csrc/prefill/dequant.cu; kernel bodies unchanged).
//
// A prefill that multiplies many tokens per expert can decode the selected experts' matrices once into a
// BF16 scratch buffer and run grouped GEMMs on it. Decoding follows the checkpoint semantics exactly
// (FP32 product, one BF16 rounding), matching model.decode_experts:
//   NVFP4: value = e2m1(code) * e4m3(block scale per 16) * factor[expert]
//   MXFP8: value = e4m3(code) * 2^(e8m0 per 32 - 127)
// One thread decodes one scale block (16 or 32 values) and writes it with 16-byte stores.
#include "kernels/moe/moe.h"

#include "core/device.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <stdexcept>

namespace ingine::kernels::moe {
namespace {

__constant__ float kE2M1[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

__global__ void dequant_nvfp4(const uint8_t* __restrict__ codes, const __nv_fp8_e4m3* __restrict__ scales,
                              const float* __restrict__ factor, const int32_t* __restrict__ experts,
                              __nv_bfloat16* __restrict__ out, int64_t blocks_per_expert, int64_t total) {
    int64_t b = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (b >= total) return;
    int64_t slot = b / blocks_per_expert, within = b % blocks_per_expert;
    int64_t e = experts[slot];
    int64_t src = e * blocks_per_expert + within;
    // the reference forms e2m1 * block_scale, then multiplies by the expert factor (both FP32)
    const float scale = float(scales[src]), f = factor[e];
    uint2 c = *reinterpret_cast<const uint2*>(codes + src * 8);
    uint32_t w[2] = {c.x, c.y};
    __align__(16) __nv_bfloat16 v[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t byte = (w[i / 4] >> (8 * (i % 4))) & 0xFF;
        v[2 * i] = __float2bfloat16((kE2M1[byte & 0xF] * scale) * f);
        v[2 * i + 1] = __float2bfloat16((kE2M1[byte >> 4] * scale) * f);
    }
    uint4* dst = reinterpret_cast<uint4*>(out + (slot * blocks_per_expert + within) * 16);
    dst[0] = reinterpret_cast<uint4*>(v)[0];
    dst[1] = reinterpret_cast<uint4*>(v)[1];
}

__global__ void dequant_mxfp8(const __nv_fp8_e4m3* __restrict__ codes, const uint8_t* __restrict__ scales,
                              const int32_t* __restrict__ experts, __nv_bfloat16* __restrict__ out,
                              int64_t blocks_per_expert, int64_t total) {
    int64_t b = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (b >= total) return;
    int64_t slot = b / blocks_per_expert, within = b % blocks_per_expert;
    int64_t src = experts[slot] * blocks_per_expert + within;
    float s = exp2f(float(scales[src]) - 127.f);
    const uint4* c = reinterpret_cast<const uint4*>(codes + src * 32);
    uint4* dst = reinterpret_cast<uint4*>(out + (slot * blocks_per_expert + within) * 32);
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        uint4 raw = c[q];
        const __nv_fp8_e4m3* f = reinterpret_cast<const __nv_fp8_e4m3*>(&raw);
        __align__(16) __nv_bfloat16 v[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = __float2bfloat16(float(f[i]) * s);
        dst[2 * q] = reinterpret_cast<uint4*>(v)[0];
        dst[2 * q + 1] = reinterpret_cast<uint4*>(v)[1];
    }
}

}  // namespace

// codes [128, R, C/2] uint8 (NVFP4) or [128, R, C] float8_e4m3fn (MXFP8); experts int32 [n];
// out bf16 [n, R, C].
void dequant_experts(const void* codes, const void* scales, const float* factor, const std::int32_t* experts, int n,
                     int rows, int cols, Format fmt, __nv_bfloat16* out, cudaStream_t stream) {
    const bool nv = fmt == Format::NVFP4;
    if (n < 0 || rows <= 0 || cols % (nv ? 16 : 32) != 0 || (nv && !factor))
        throw std::invalid_argument("moe: dequant_experts: bad arguments");
    if (n == 0) return;
    int64_t per_expert_blocks = int64_t(rows) * (cols / (nv ? 16 : 32));
    int64_t total = n * per_expert_blocks;
    int threads = 256;
    int64_t grid = (total + threads - 1) / threads;
    if (nv) {
        dequant_nvfp4<<<grid, threads, 0, stream>>>(
            static_cast<const uint8_t*>(codes), static_cast<const __nv_fp8_e4m3*>(scales), factor, experts, out,
            per_expert_blocks, total);
    } else {
        dequant_mxfp8<<<grid, threads, 0, stream>>>(
            static_cast<const __nv_fp8_e4m3*>(codes), static_cast<const uint8_t*>(scales), experts, out,
            per_expert_blocks, total);
    }
    CUDA_CHECK(cudaGetLastError());
}

namespace {

__global__ void expert_amax_mxfp8(const __nv_fp8_e4m3* __restrict__ codes, const uint8_t* __restrict__ scales,
                                  int64_t mblocks_per_expert, float* __restrict__ factor_out) {
    const int64_t e = blockIdx.x;
    const int64_t base = e * mblocks_per_expert;
    float local_max = 0.f;
    for (int64_t mb = threadIdx.x; mb < mblocks_per_expert; mb += blockDim.x) {
        const float s = exp2f(float(scales[base + mb]) - 127.f);
        const uint4* c = reinterpret_cast<const uint4*>(codes + (base + mb) * 32);
        float bmax = 0.f;
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            uint4 raw = c[q];
            const __nv_fp8_e4m3* f = reinterpret_cast<const __nv_fp8_e4m3*>(&raw);
#pragma unroll
            for (int i = 0; i < 16; ++i) bmax = fmaxf(bmax, fabsf(float(f[i])));
        }
        local_max = fmaxf(local_max, bmax * s);
    }
    for (int o = 16; o > 0; o >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, o));
    __shared__ float smem[8];
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = local_max;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = 0.f;
        for (int w = 0; w < 8; ++w) m = fmaxf(m, smem[w]);
        // Max representable NVFP4 value is 6.0 * 448.0 * factor[e].
        factor_out[e] = fmaxf(m, 1e-12f) / (6.f * 448.f);
    }
}

__device__ __forceinline__ int e2m1_mag_idx(float a, float& qmag) {
    if (a < 0.25f) { qmag = 0.f; return 0; }
    if (a < 0.75f) { qmag = 0.5f; return 1; }
    if (a < 1.25f) { qmag = 1.f; return 2; }
    if (a < 1.75f) { qmag = 1.5f; return 3; }
    if (a < 2.5f)  { qmag = 2.f; return 4; }
    if (a < 3.5f)  { qmag = 3.f; return 5; }
    if (a < 5.0f)  { qmag = 4.f; return 6; }
    qmag = 6.f;
    return 7;
}

__global__ void quantize_mxfp8_to_nvfp4_opt(const __nv_fp8_e4m3* __restrict__ src_codes,
                                            const uint8_t* __restrict__ src_scales,
                                            const float* __restrict__ factor,
                                            uint8_t* __restrict__ dst_codes,
                                            __nv_fp8_e4m3* __restrict__ dst_scales,
                                            int64_t nv_blocks_per_expert,
                                            int64_t total_nv_blocks) {
    const int64_t b = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (b >= total_nv_blocks) return;
    const int64_t e = b / nv_blocks_per_expert;
    const int64_t mb = b >> 1;
    const float ms = exp2f(float(src_scales[mb]) - 127.f);
    const uint4 raw = *reinterpret_cast<const uint4*>(src_codes + b * 16);
    const __nv_fp8_e4m3* src_f = reinterpret_cast<const __nv_fp8_e4m3*>(&raw);

    float v[16];
    float bmax = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        v[i] = float(src_f[i]) * ms;
        bmax = fmaxf(bmax, fabsf(v[i]));
    }

    if (bmax == 0.f) {
        __nv_fp8_e4m3 z;
        z.__x = 0;
        dst_scales[b] = z;
        *reinterpret_cast<uint2*>(dst_codes + b * 8) = make_uint2(0u, 0u);
        return;
    }

    const float f = factor[e];
    const float s0 = bmax / (6.f * f);
    const uint8_t c0_raw = __nv_cvt_float_to_fp8(s0, __NV_SATFINITE, __NV_E4M3);
    const int c0 = int(c0_raw & 0x7Fu);
    const int lo = max(1, c0 - 10);
    const int hi = min(126, c0 + 10);

    int best_c = max(1, min(126, c0));
    float best_err = 1e30f;
    for (int c = lo; c <= hi; ++c) {
        __nv_fp8_e4m3 cand;
        cand.__x = static_cast<uint8_t>(c);
        const float sc = float(cand) * f;
        const float inv = 1.f / sc;
        float err = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float av = fabsf(v[i]);
            float qm;
            e2m1_mag_idx(av * inv, qm);
            const float d = av - qm * sc;
            err += d * d;
        }
        if (err < best_err) {
            best_err = err;
            best_c = c;
        }
    }

    __nv_fp8_e4m3 best_fp8;
    best_fp8.__x = static_cast<uint8_t>(best_c);
    dst_scales[b] = best_fp8;
    const float inv_best = 1.f / (float(best_fp8) * f);

    uint8_t packed[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float qm0, qm1;
        const float v0 = v[2 * i], v1 = v[2 * i + 1];
        const uint8_t n0 = uint8_t(e2m1_mag_idx(fabsf(v0) * inv_best, qm0) | (v0 < 0.f ? 8 : 0));
        const uint8_t n1 = uint8_t(e2m1_mag_idx(fabsf(v1) * inv_best, qm1) | (v1 < 0.f ? 8 : 0));
        packed[i] = uint8_t(n0 | (n1 << 4));
    }
    uint2 out_w;
    memcpy(&out_w, packed, 8);
    *reinterpret_cast<uint2*>(dst_codes + b * 8) = out_w;
}

}  // namespace

void transcode_mxfp8_to_nvfp4(const void* src_codes, const void* src_scales, int experts, int rows, int cols,
                              void* dst_codes, void* dst_scales, float* dst_factor, cudaStream_t stream) {
    if (experts <= 0 || rows <= 0 || cols <= 0 || (cols % 32) != 0)
        throw std::invalid_argument("moe: transcode_mxfp8_to_nvfp4: bad arguments");
    const int64_t mblocks_per_expert = int64_t(rows) * (cols / 32);
    expert_amax_mxfp8<<<experts, 256, 0, stream>>>(
        static_cast<const __nv_fp8_e4m3*>(src_codes), static_cast<const uint8_t*>(src_scales),
        mblocks_per_expert, dst_factor);
    CUDA_CHECK(cudaGetLastError());

    const int64_t nv_blocks_per_expert = int64_t(rows) * (cols / 16);
    const int64_t total_nv_blocks = int64_t(experts) * nv_blocks_per_expert;
    const int threads = 256;
    const int64_t grid = (total_nv_blocks + threads - 1) / threads;
    quantize_mxfp8_to_nvfp4_opt<<<grid, threads, 0, stream>>>(
        static_cast<const __nv_fp8_e4m3*>(src_codes), static_cast<const uint8_t*>(src_scales),
        dst_factor, static_cast<uint8_t*>(dst_codes), static_cast<__nv_fp8_e4m3*>(dst_scales),
        nv_blocks_per_expert, total_nv_blocks);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace ingine::kernels::moe
