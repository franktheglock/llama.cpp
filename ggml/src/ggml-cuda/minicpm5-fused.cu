#include "minicpm5-fused.cuh"
#include "fattn-common.cuh"
#include "vecdotq.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <cstring>

static bool env_flag_enabled(const char * name) {
    const char * env = getenv(name);
    if (env != nullptr && (strcmp(env, "0") == 0 || strcmp(env, "false") == 0 || strcmp(env, "off") == 0)) {
        return false;
    }
    return true;
}

bool ggml_cuda_minicpm5_fused_enabled() {
    static const bool enabled = env_flag_enabled("GGML_CUDA_MINICPM5_FUSED");
    return enabled;
}

// ============================================================================
// 1. Tensor-Core GQA-16 Q8_0 FlashAttention Decode / Small-Batch Verify (D=128)
// ============================================================================
// Uses Ampere MMA:
//   - mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32  (Q_q8 * K_q8^T, k=32 matches QK8_0!)
//   - ldmatrix.sync.aligned.m8n8.x2.trans.b16 +
//     mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 (P_f16 * V_f16 -> O_f32)
//
// Mode 1 (n_tokens == 1): 4 warps/block split KV tiles independently (ZERO __syncthreads
//   inside the main loop; K streams directly from global/L2 into MMA registers; every warp
//   reuses each K/V load across all 16 GQA Q-heads).
// Mode 2 (2 <= n_tokens <= 4): 4 warps/block = up to 4 query tokens x 16 GQA Q-heads =
//   64 query vectors sharing ONE cooperative K/V load per 16-token KV tile.

static constexpr int FATTN_GQA_D        = 128;
static constexpr int FATTN_GQA_TILE_KV  = 16;
static constexpr int FATTN_GQA_NWARPS   = 4; // 128 threads/block
static constexpr int FATTN_GQA_SV_STRIDE = 136; // 128 + 8 halfs = 272B (16B aligned, bank-conflict-free)

static __device__ __forceinline__ void fattn_gqa_quantize_q_lane(
        const float * __restrict__ Q_vec,
        const float                scale,
        int32_t &                  q_i32,
        float &                    q_d) {
    const int lane = threadIdx.x;
    const float q0 = Q_vec[4 * lane + 0] * scale;
    const float q1 = Q_vec[4 * lane + 1] * scale;
    const float q2 = Q_vec[4 * lane + 2] * scale;
    const float q3 = Q_vec[4 * lane + 3] * scale;

    float amax = fmaxf(fmaxf(fabsf(q0), fabsf(q1)), fmaxf(fabsf(q2), fabsf(q3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));

    q_d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    const int8_t b0 = (int8_t) roundf(q0 * inv_d);
    const int8_t b1 = (int8_t) roundf(q1 * inv_d);
    const int8_t b2 = (int8_t) roundf(q2 * inv_d);
    const int8_t b3 = (int8_t) roundf(q3 * inv_d);

    q_i32 = (int32_t) (
        ((uint32_t) (uint8_t) b0) |
        ((uint32_t) (uint8_t) b1 << 8) |
        ((uint32_t) (uint8_t) b2 << 16) |
        ((uint32_t) (uint8_t) b3 << 24));
}

static __device__ __forceinline__ void mma_m16n8k32_s8(
        int32_t & d0, int32_t & d1, int32_t & d2, int32_t & d3,
        int32_t a0, int32_t a1, int32_t a2, int32_t a3,
        int32_t b0, int32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    GGML_UNUSED_VARS(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void mma_m16n8k16_f16_f32(
        float & d0, float & d1, float & d2, float & d3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    GGML_UNUSED_VARS(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void ldmatrix_x2_trans(
        uint32_t & b0, uint32_t & b1, const half * smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.b16 {%0, %1}, [%2];"
        : "=r"(b0), "=r"(b1)
        : "l"(smem_ptr));
#else
    GGML_UNUSED_VARS(b0, b1, smem_ptr);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void fattn_gqa_dequant_v_row(
        const char * __restrict__ V_head,
        const int64_t             nb21,
        const int                 phys_k,
        half * __restrict__       dst_row) {
    const int lane  = threadIdx.x;
    const int v_ib  = lane >> 3;
    const int v_iqs = lane & 7;
    const block_q8_0 * v_blk = (const block_q8_0 *) (V_head + (int64_t) phys_k * nb21) + v_ib;
    int32_t vi;
    ggml_cuda_memcpy_1<4, 2>(&vi, v_blk->qs + 4 * v_iqs);
    const half2 vd = __half2half2(v_blk->d);
    half2 * dst_h2 = (half2 *) dst_row;
    dst_h2[2 * lane + 0] = __hmul2(vd, make_half2((float) (int8_t) (vi),       (float) (int8_t) (vi >> 8)));
    dst_h2[2 * lane + 1] = __hmul2(vd, make_half2((float) (int8_t) (vi >> 16), (float) (int8_t) (vi >> 24)));
}

static __device__ __forceinline__ void fattn_gqa_softmax_and_pv(
        float (&S)[8],
        float (&m_cur)[2],
        float (&l_cur)[2],
        float (&O)[16][4],
        const half * __restrict__ sV_tile,
        const int                 lane) {
    // Row 0 = g, Row 1 = g + 8. Each row's 16 keys are spread across 4 lanes (tid4 = 0..3).
    float mx0 = fmaxf(fmaxf(S[0], S[1]), fmaxf(S[4], S[5]));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));

    float mx1 = fmaxf(fmaxf(S[2], S[3]), fmaxf(S[6], S[7]));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));

    const bool valid0 = mx0 > -FLT_MAX * 0.25f;
    const bool valid1 = mx1 > -FLT_MAX * 0.25f;

    float p0 = 0.0f, p1 = 0.0f, p4 = 0.0f, p5 = 0.0f;
    if (valid0) {
        const float m_new   = fmaxf(m_cur[0], mx0);
        const float rescale = (m_cur[0] > -FLT_MAX * 0.25f) ? expf(m_cur[0] - m_new) : 0.0f;
        p0 = (S[0] > -FLT_MAX * 0.25f) ? expf(S[0] - m_new) : 0.0f;
        p1 = (S[1] > -FLT_MAX * 0.25f) ? expf(S[1] - m_new) : 0.0f;
        p4 = (S[4] > -FLT_MAX * 0.25f) ? expf(S[4] - m_new) : 0.0f;
        p5 = (S[5] > -FLT_MAX * 0.25f) ? expf(S[5] - m_new) : 0.0f;
        float sum0 = p0 + p1 + p4 + p5;
        sum0 += __shfl_xor_sync(0xffffffff, sum0, 1);
        sum0 += __shfl_xor_sync(0xffffffff, sum0, 2);
        l_cur[0] = l_cur[0] * rescale + sum0;
        m_cur[0] = m_new;
#pragma unroll
        for (int d = 0; d < 16; ++d) {
            O[d][0] *= rescale;
            O[d][1] *= rescale;
        }
    }

    float p2 = 0.0f, p3 = 0.0f, p6 = 0.0f, p7 = 0.0f;
    if (valid1) {
        const float m_new   = fmaxf(m_cur[1], mx1);
        const float rescale = (m_cur[1] > -FLT_MAX * 0.25f) ? expf(m_cur[1] - m_new) : 0.0f;
        p2 = (S[2] > -FLT_MAX * 0.25f) ? expf(S[2] - m_new) : 0.0f;
        p3 = (S[3] > -FLT_MAX * 0.25f) ? expf(S[3] - m_new) : 0.0f;
        p6 = (S[6] > -FLT_MAX * 0.25f) ? expf(S[6] - m_new) : 0.0f;
        p7 = (S[7] > -FLT_MAX * 0.25f) ? expf(S[7] - m_new) : 0.0f;
        float sum1 = p2 + p3 + p6 + p7;
        sum1 += __shfl_xor_sync(0xffffffff, sum1, 1);
        sum1 += __shfl_xor_sync(0xffffffff, sum1, 2);
        l_cur[1] = l_cur[1] * rescale + sum1;
        m_cur[1] = m_new;
#pragma unroll
        for (int d = 0; d < 16; ++d) {
            O[d][2] *= rescale;
            O[d][3] *= rescale;
        }
    }

    const half2 ph0 = make_half2(p0, p1);
    const half2 ph1 = make_half2(p2, p3);
    const half2 ph2 = make_half2(p4, p5);
    const half2 ph3 = make_half2(p6, p7);
    uint32_t pa0, pa1, pa2, pa3;
    memcpy(&pa0, &ph0, 4);
    memcpy(&pa1, &ph1, 4);
    memcpy(&pa2, &ph2, 4);
    memcpy(&pa3, &ph3, 4);

    const int v_row = lane & 15;
#pragma unroll
    for (int d = 0; d < 16; ++d) {
        uint32_t vb0, vb1;
        ldmatrix_x2_trans(vb0, vb1, sV_tile + v_row * FATTN_GQA_SV_STRIDE + d * 8);
        mma_m16n8k16_f16_f32(O[d][0], O[d][1], O[d][2], O[d][3], pa0, pa1, pa2, pa3, vb0, vb1);
    }
}

// Mode 1: single-token decode (n_tokens == 1), 4 warps independently split KV tiles
template <bool use_kv_rows>
__launch_bounds__(FATTN_GQA_NWARPS * 32, 3)
static __global__ void flash_attn_gqa_q8_tc_n1_kernel(
        const float   * __restrict__ Q_ptr,
        const char    * __restrict__ K_ptr,
        const char    * __restrict__ V_ptr,
        const half    * __restrict__ mask_ptr,
        const int32_t * __restrict__ kv_rows_ptr,
        float         * __restrict__ dst_ptr,
        float2        * __restrict__ dst_meta_ptr,
        const float                  scale,
        const int                    n_head,
        const int                    n_head_kv,
        const int                    n_kv,
        const int                    tiles_per_warp,
        const int64_t                s02,
        const int64_t                s03,
        const int64_t                nb11,
        const int64_t                nb12,
        const int64_t                nb13,
        const int64_t                nb21,
        const int64_t                nb22,
        const int64_t                nb23,
        const int                    ne33,
        const int64_t                s33) {
    const int lane     = threadIdx.x;
    const int warp     = threadIdx.y;
    const int g        = lane >> 2; // 0..7
    const int t        = lane & 3;  // 0..3

    const int split    = blockIdx.y;
    const int n_splits = gridDim.y;
    const int seq      = blockIdx.z / n_head_kv;
    const int kv_head  = blockIdx.z - seq * n_head_kv;

    // Shared memory union:
    //   Prologue: sQ_qs[16][32] (2KB) + sQ_d[16][4] (256B)
    //   Main loop: sV[4][16][136] half (17,408 bytes)
    //   Epilogue: sO[4][16][64] float (16,384 bytes) + sM/sL (256B)
    __shared__ union {
        struct {
            int32_t qs[16][32];
            float   d[16][4];
        } q;
        half  v[FATTN_GQA_NWARPS][FATTN_GQA_TILE_KV][FATTN_GQA_SV_STRIDE];
        float o[FATTN_GQA_NWARPS][16][64];
    } smem;

    __shared__ float sM[FATTN_GQA_NWARPS][16];
    __shared__ float sL[FATTN_GQA_NWARPS][16];

    // Prologue: quantize all 16 Q-heads (4 heads per warp) into shared memory
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int h_rel = warp * 4 + m;
        const int head  = kv_head * 16 + h_rel;
        int32_t qi;
        float   qd;
        fattn_gqa_quantize_q_lane(Q_ptr + seq * s03 + head * s02, scale, qi, qd);
        smem.q.qs[h_rel][lane] = qi;
        if ((lane & 7) == 0) {
            smem.q.d[h_rel][lane >> 3] = qd;
        }
    }
    __syncthreads();

    // Load all 16 Q-heads into MMA A fragments in registers
    int32_t q_a[4][4];
    float   q_d[4][2];
#pragma unroll
    for (int ib = 0; ib < 4; ++ib) {
        q_a[ib][0] = smem.q.qs[g    ][ib * 8 + t];
        q_a[ib][1] = smem.q.qs[g + 8][ib * 8 + t];
        q_a[ib][2] = smem.q.qs[g    ][ib * 8 + t + 4];
        q_a[ib][3] = smem.q.qs[g + 8][ib * 8 + t + 4];
        q_d[ib][0] = smem.q.d[g    ][ib];
        q_d[ib][1] = smem.q.d[g + 8][ib];
    }
    __syncthreads();

    float m_cur[2] = { -FLT_MAX * 0.5f, -FLT_MAX * 0.5f };
    float l_cur[2] = { 0.0f, 0.0f };
    float O[16][4];
#pragma unroll
    for (int d = 0; d < 16; ++d) {
        O[d][0] = O[d][1] = O[d][2] = O[d][3] = 0.0f;
    }

    const char    * K_head = K_ptr + seq * nb13 + kv_head * nb12;
    const char    * V_head = V_ptr + seq * nb23 + kv_head * nb22;
    const half    * M_seq  = mask_ptr ? (mask_ptr + (int64_t) (seq % ne33) * s33) : nullptr;
    const int32_t * rows   = use_kv_rows ? (kv_rows_ptr + (int64_t) seq * n_kv) : nullptr;
    half * sV_w = &smem.v[warp][0][0];

    const int ntiles_kv   = n_kv / FATTN_GQA_TILE_KV;
    const int global_warp = split * FATTN_GQA_NWARPS + warp;
    const int tile_start  = global_warp * tiles_per_warp;
    const int tile_end    = min(ntiles_kv, tile_start + tiles_per_warp);

    for (int tile = tile_start; tile < tile_end; ++tile) {
        const int k0 = tile * FATTN_GQA_TILE_KV;

        float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
        if (M_seq != nullptr) {
            m0 = __half2float(M_seq[k0 + 2 * t + 0]);
            m1 = __half2float(M_seq[k0 + 2 * t + 1]);
            m2 = __half2float(M_seq[k0 + 2 * t + 8]);
            m3 = __half2float(M_seq[k0 + 2 * t + 9]);
            // Skip completely masked padding tiles without reading K or V
            const bool any_unmasked = __any_sync(0xffffffff,
                (m0 > -FLT_MAX * 0.25f) || (m1 > -FLT_MAX * 0.25f) ||
                (m2 > -FLT_MAX * 0.25f) || (m3 > -FLT_MAX * 0.25f));
            if (!any_unmasked) {
                continue;
            }
        }

        float S[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

        // Q * K^T via 8x m16n8k32 INT8 MMA (zero shared mem for K)
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int k_log  = k0 + kh * 8 + g;
            const int phys_k = use_kv_rows ? max(rows[k_log], 0) : k_log;
            const block_q8_0 * k_row = (const block_q8_0 *) (K_head + (int64_t) phys_k * nb11);
#pragma unroll
            for (int ib = 0; ib < 4; ++ib) {
                int32_t b0, b1;
                ggml_cuda_memcpy_1<4, 2>(&b0, k_row[ib].qs + 4 * t);
                ggml_cuda_memcpy_1<4, 2>(&b1, k_row[ib].qs + 4 * t + 16);
                const float kd  = __half2float(k_row[ib].d);
                const float kd0 = __shfl_sync(0xffffffff, kd, (2 * t + 0) * 4);
                const float kd1 = __shfl_sync(0xffffffff, kd, (2 * t + 1) * 4);

                int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                mma_m16n8k32_s8(c0, c1, c2, c3, q_a[ib][0], q_a[ib][1], q_a[ib][2], q_a[ib][3], b0, b1);

                S[kh * 4 + 0] = fmaf((float) c0, q_d[ib][0] * kd0, S[kh * 4 + 0]);
                S[kh * 4 + 1] = fmaf((float) c1, q_d[ib][0] * kd1, S[kh * 4 + 1]);
                S[kh * 4 + 2] = fmaf((float) c2, q_d[ib][1] * kd0, S[kh * 4 + 2]);
                S[kh * 4 + 3] = fmaf((float) c3, q_d[ib][1] * kd1, S[kh * 4 + 3]);
            }
        }

        if (M_seq != nullptr) {
            S[0] += m0; S[1] += m1; S[2] += m0; S[3] += m1;
            S[4] += m2; S[5] += m3; S[6] += m2; S[7] += m3;
        }

        // Dequantize 16 V rows into warp-private shared memory
#pragma unroll
        for (int r = 0; r < FATTN_GQA_TILE_KV; ++r) {
            const int phys_v = use_kv_rows ? max(rows[k0 + r], 0) : (k0 + r);
            fattn_gqa_dequant_v_row(V_head, nb21, phys_v, sV_w + r * FATTN_GQA_SV_STRIDE);
        }
        __syncwarp();

        // Online softmax + P * V via 16x m16n8k16 FP16->FP32 MMA
        fattn_gqa_softmax_and_pv(S, m_cur, l_cur, O, sV_w, lane);
        __syncwarp();
    }

    // Combine the 4 warps within the block
    if (t == 0) {
        sM[warp][g]     = m_cur[0];
        sM[warp][g + 8] = m_cur[1];
        sL[warp][g]     = l_cur[0];
        sL[warp][g + 8] = l_cur[1];
    }
    __syncthreads();

    // Compute per-head block max and warp scale factors
    float w_scale[2];
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
        const int h = g + hr * 8;
        const float mb = fmaxf(fmaxf(sM[0][h], sM[1][h]), fmaxf(sM[2][h], sM[3][h]));
        w_scale[hr] = (m_cur[hr] > -FLT_MAX * 0.25f && mb > -FLT_MAX * 0.25f) ? expf(m_cur[hr] - mb) : 0.0f;
    }

    const int tid = warp * 32 + lane;

    // Two 64-dim passes reusing smem.o[4][16][64] (16KB)
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int d_base = pass * 8;
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const int d0 = dt * 8 + 2 * t;
            smem.o[warp][g    ][d0 + 0] = O[d_base + dt][0] * w_scale[0];
            smem.o[warp][g    ][d0 + 1] = O[d_base + dt][1] * w_scale[0];
            smem.o[warp][g + 8][d0 + 0] = O[d_base + dt][2] * w_scale[1];
            smem.o[warp][g + 8][d0 + 1] = O[d_base + dt][3] * w_scale[1];
        }
        __syncthreads();

        // 128 threads write 16 heads x 64 dims (8 elements/thread = 1 head-half per warp-half)
        for (int idx = tid; idx < 16 * 64; idx += FATTN_GQA_NWARPS * 32) {
            const int h_rel = idx >> 6;
            const int d_off = idx & 63;
            const int head  = kv_head * 16 + h_rel;

            float val = smem.o[0][h_rel][d_off] + smem.o[1][h_rel][d_off]
                      + smem.o[2][h_rel][d_off] + smem.o[3][h_rel][d_off];

            const int64_t row_idx = (int64_t) seq * n_head + head;
            if (n_splits == 1) {
                const float mb = fmaxf(fmaxf(sM[0][h_rel], sM[1][h_rel]), fmaxf(sM[2][h_rel], sM[3][h_rel]));
                float l_tot = 0.0f;
                if (mb > -FLT_MAX * 0.25f) {
#pragma unroll
                    for (int w = 0; w < FATTN_GQA_NWARPS; ++w) {
                        if (sM[w][h_rel] > -FLT_MAX * 0.25f) {
                            l_tot += sL[w][h_rel] * expf(sM[w][h_rel] - mb);
                        }
                    }
                }
                val = (l_tot > 0.0f) ? (val / l_tot) : 0.0f;
                dst_ptr[row_idx * FATTN_GQA_D + pass * 64 + d_off] = val;
            } else {
                dst_ptr[(row_idx * n_splits + split) * FATTN_GQA_D + pass * 64 + d_off] = val;
            }
        }
        if (pass == 0) {
            __syncthreads();
        }
    }

    if (n_splits > 1 && tid < 16) {
        const int h_rel = tid;
        const int head  = kv_head * 16 + h_rel;
        const float mb = fmaxf(fmaxf(sM[0][h_rel], sM[1][h_rel]), fmaxf(sM[2][h_rel], sM[3][h_rel]));
        float l_tot = 0.0f;
        if (mb > -FLT_MAX * 0.25f) {
#pragma unroll
            for (int w = 0; w < FATTN_GQA_NWARPS; ++w) {
                if (sM[w][h_rel] > -FLT_MAX * 0.25f) {
                    l_tot += sL[w][h_rel] * expf(sM[w][h_rel] - mb);
                }
            }
        }
        const int64_t row_idx = (int64_t) seq * n_head + head;
        dst_meta_ptr[row_idx * n_splits + split] = make_float2(mb, l_tot);
    }
}

// Mode 2: multi-token small-batch verify (2 <= n_tokens <= 4).
// 4 warps = up to 4 query tokens x 16 GQA Q-heads = 64 query vectors sharing ONE K/V load!
template <bool use_kv_rows>
__launch_bounds__(FATTN_GQA_NWARPS * 32, 4)
static __global__ void flash_attn_gqa_q8_tc_n4_kernel(
        const float   * __restrict__ Q_ptr,
        const char    * __restrict__ K_ptr,
        const char    * __restrict__ V_ptr,
        const half    * __restrict__ mask_ptr,
        const int32_t * __restrict__ kv_rows_ptr,
        float         * __restrict__ dst_ptr,
        float2        * __restrict__ dst_meta_ptr,
        const float                  scale,
        const int                    n_tokens,
        const int                    n_head,
        const int                    n_head_kv,
        const int                    n_kv,
        const int                    tiles_per_split,
        const int64_t                s01,
        const int64_t                s02,
        const int64_t                s03,
        const int64_t                nb11,
        const int64_t                nb12,
        const int64_t                nb13,
        const int64_t                nb21,
        const int64_t                nb22,
        const int64_t                nb23,
        const int                    ne33,
        const int64_t                s31,
        const int64_t                s33) {
    const int lane     = threadIdx.x;
    const int warp     = threadIdx.y; // token index 0..3
    const int tid      = warp * 32 + lane;
    const int g        = lane >> 2;
    const int t        = lane & 3;

    const int split    = blockIdx.y;
    const int n_splits = gridDim.y;
    const int seq      = blockIdx.z / n_head_kv;
    const int kv_head  = blockIdx.z - seq * n_head_kv;

    // Shared memory: 1 shared K tile (2.3KB) + 1 shared V tile (4.35KB) + mask (256B)
    __shared__ int32_t sK_qs[FATTN_GQA_TILE_KV][33];
    __shared__ float   sK_d[FATTN_GQA_TILE_KV][4];
    __shared__ half    sV[FATTN_GQA_TILE_KV][FATTN_GQA_SV_STRIDE];
    __shared__ float   sMask[4][FATTN_GQA_TILE_KV];

    // Prologue: quantize each active token's 16 Q-heads via sK_qs/sK_d temporarily
    int32_t q_a[4][4];
    float   q_d[4][2];
    const bool active_tok = (warp < n_tokens);

    for (int tok = 0; tok < n_tokens; ++tok) {
        // All 4 warps cooperate to quantize token `tok`'s 16 Q-heads into sK_qs[16][32]
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int h_rel = warp * 4 + m;
            const int head  = kv_head * 16 + h_rel;
            int32_t qi;
            float   qd;
            fattn_gqa_quantize_q_lane(Q_ptr + seq * s03 + head * s02 + tok * s01, scale, qi, qd);
            sK_qs[h_rel][lane] = qi;
            if ((lane & 7) == 0) {
                sK_d[h_rel][lane >> 3] = qd;
            }
        }
        __syncthreads();
        if (warp == tok) {
#pragma unroll
            for (int ib = 0; ib < 4; ++ib) {
                q_a[ib][0] = sK_qs[g    ][ib * 8 + t];
                q_a[ib][1] = sK_qs[g + 8][ib * 8 + t];
                q_a[ib][2] = sK_qs[g    ][ib * 8 + t + 4];
                q_a[ib][3] = sK_qs[g + 8][ib * 8 + t + 4];
                q_d[ib][0] = sK_d[g    ][ib];
                q_d[ib][1] = sK_d[g + 8][ib];
            }
        }
        __syncthreads();
    }

    float m_cur[2] = { -FLT_MAX * 0.5f, -FLT_MAX * 0.5f };
    float l_cur[2] = { 0.0f, 0.0f };
    float O[16][4];
#pragma unroll
    for (int d = 0; d < 16; ++d) {
        O[d][0] = O[d][1] = O[d][2] = O[d][3] = 0.0f;
    }

    const char    * K_head = K_ptr + seq * nb13 + kv_head * nb12;
    const char    * V_head = V_ptr + seq * nb23 + kv_head * nb22;
    const half    * M_seq  = mask_ptr ? (mask_ptr + (int64_t) (seq % ne33) * s33) : nullptr;
    const int32_t * rows   = use_kv_rows ? (kv_rows_ptr + (int64_t) seq * n_kv) : nullptr;

    const int ntiles_kv  = n_kv / FATTN_GQA_TILE_KV;
    const int tile_start = split * tiles_per_split;
    const int tile_end   = min(ntiles_kv, tile_start + tiles_per_split);

    const int k_ib  = lane >> 3;
    const int k_iqs = lane & 7;

    for (int tile = tile_start; tile < tile_end; ++tile) {
        const int k0 = tile * FATTN_GQA_TILE_KV;

        // Cooperative load of 16 K rows, 16 V rows, and 4x16 mask (4 rows per warp)
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int r    = warp * 4 + m;
            const int phys = use_kv_rows ? max(rows[k0 + r], 0) : (k0 + r);
            const block_q8_0 * k_blk = (const block_q8_0 *) (K_head + (int64_t) phys * nb11) + k_ib;
            int32_t kv;
            ggml_cuda_memcpy_1<4, 2>(&kv, k_blk->qs + 4 * k_iqs);
            sK_qs[r][lane] = kv;
            if (k_iqs == 0) {
                sK_d[r][k_ib] = __half2float(k_blk->d);
            }
            fattn_gqa_dequant_v_row(V_head, nb21, phys, &sV[r][0]);
        }
        if (M_seq != nullptr && tid < 4 * FATTN_GQA_TILE_KV) {
            const int c = tid >> 4;
            const int k = tid & 15;
            sMask[c][k] = (c < n_tokens) ? __half2float(M_seq[c * s31 + k0 + k]) : -INFINITY;
        }
        __syncthreads();

        if (active_tok) {
            float S[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int kr = kh * 8 + g;
#pragma unroll
                for (int ib = 0; ib < 4; ++ib) {
                    const int32_t b0  = sK_qs[kr][ib * 8 + t];
                    const int32_t b1  = sK_qs[kr][ib * 8 + t + 4];
                    const float   kd0 = sK_d[kh * 8 + 2 * t + 0][ib];
                    const float   kd1 = sK_d[kh * 8 + 2 * t + 1][ib];

                    int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                    mma_m16n8k32_s8(c0, c1, c2, c3, q_a[ib][0], q_a[ib][1], q_a[ib][2], q_a[ib][3], b0, b1);

                    S[kh * 4 + 0] = fmaf((float) c0, q_d[ib][0] * kd0, S[kh * 4 + 0]);
                    S[kh * 4 + 1] = fmaf((float) c1, q_d[ib][0] * kd1, S[kh * 4 + 1]);
                    S[kh * 4 + 2] = fmaf((float) c2, q_d[ib][1] * kd0, S[kh * 4 + 2]);
                    S[kh * 4 + 3] = fmaf((float) c3, q_d[ib][1] * kd1, S[kh * 4 + 3]);
                }
            }

            if (M_seq != nullptr) {
                const float m0 = sMask[warp][2 * t + 0];
                const float m1 = sMask[warp][2 * t + 1];
                const float m2 = sMask[warp][2 * t + 8];
                const float m3 = sMask[warp][2 * t + 9];
                S[0] += m0; S[1] += m1; S[2] += m0; S[3] += m1;
                S[4] += m2; S[5] += m3; S[6] += m2; S[7] += m3;
            }

            fattn_gqa_softmax_and_pv(S, m_cur, l_cur, O, &sV[0][0], lane);
        }
        __syncthreads();
    }

    if (!active_tok) {
        return;
    }

    // Write this token's 16 heads directly to dst / dst_tmp
    const int head0 = kv_head * 16 + g;
    const int head1 = kv_head * 16 + g + 8;
    const int64_t row0 = ((int64_t) seq * n_tokens + warp) * n_head + head0;
    const int64_t row1 = ((int64_t) seq * n_tokens + warp) * n_head + head1;

    if (n_splits == 1) {
        const float inv0 = (l_cur[0] > 0.0f) ? (1.0f / l_cur[0]) : 0.0f;
        const float inv1 = (l_cur[1] > 0.0f) ? (1.0f / l_cur[1]) : 0.0f;
#pragma unroll
        for (int d = 0; d < 16; ++d) {
            const int col = d * 8 + 2 * t;
            dst_ptr[row0 * FATTN_GQA_D + col + 0] = O[d][0] * inv0;
            dst_ptr[row0 * FATTN_GQA_D + col + 1] = O[d][1] * inv0;
            dst_ptr[row1 * FATTN_GQA_D + col + 0] = O[d][2] * inv1;
            dst_ptr[row1 * FATTN_GQA_D + col + 1] = O[d][3] * inv1;
        }
    } else {
#pragma unroll
        for (int d = 0; d < 16; ++d) {
            const int col = d * 8 + 2 * t;
            dst_ptr[(row0 * n_splits + split) * FATTN_GQA_D + col + 0] = O[d][0];
            dst_ptr[(row0 * n_splits + split) * FATTN_GQA_D + col + 1] = O[d][1];
            dst_ptr[(row1 * n_splits + split) * FATTN_GQA_D + col + 0] = O[d][2];
            dst_ptr[(row1 * n_splits + split) * FATTN_GQA_D + col + 1] = O[d][3];
        }
        if (t == 0) {
            dst_meta_ptr[row0 * n_splits + split] = make_float2(m_cur[0], l_cur[0]);
            dst_meta_ptr[row1 * n_splits + split] = make_float2(m_cur[1], l_cur[1]);
        }
    }
}

bool ggml_cuda_should_use_fattn_gqa_q8(const ggml_tensor * dst) {
    static const bool fa_enabled = env_flag_enabled("GGML_CUDA_MINICPM5_FA");
    if (!ggml_cuda_minicpm5_fused_enabled() || !fa_enabled) {
        return false;
    }

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }

    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * sinks   = dst->src[4];
    const ggml_tensor * kv_rows = dst->src[5];

    if (Q->type != GGML_TYPE_F32 || K->type != GGML_TYPE_Q8_0 || V->type != GGML_TYPE_Q8_0) {
        return false;
    }
    if (Q->nb[0] != sizeof(float)) {
        return false;
    }
    if (Q->ne[0] != FATTN_GQA_D || K->ne[0] != FATTN_GQA_D || V->ne[0] != FATTN_GQA_D) {
        return false;
    }
    if (Q->ne[1] < 1 || Q->ne[1] > 4) {
        return false;
    }
    if (K->ne[2] <= 0 || Q->ne[2] != K->ne[2] * 16 || V->ne[2] != K->ne[2]) {
        return false;
    }
    const int64_t n_kv_cols = kv_rows ? kv_rows->ne[0] : K->ne[1];
    if (n_kv_cols < FATTN_GQA_TILE_KV || n_kv_cols % FATTN_GQA_TILE_KV != 0 || V->ne[1] != K->ne[1]) {
        return false;
    }
    if (kv_rows != nullptr && (kv_rows->type != GGML_TYPE_I32 || !ggml_is_contiguous(kv_rows))) {
        return false;
    }
    // For multi-token verify (n_tokens=2..4) at short context (<2048 KV), stock MMA_F16 is faster
    // because F16 KV dequant is tiny and MMA_F16 saturates more SMs; at >=2048 KV our in-place
    // Q8_0 GQA-16 kernel avoids full-cache F16 dequant and wins strongly.
    if (Q->ne[1] > 1 && n_kv_cols < 2048) {
        return false;
    }
    if (sinks != nullptr || ggml_flash_attn_ext_bias_is_indexed(dst)) {
        return false;
    }
    if (mask != nullptr && (mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || mask->ne[0] < n_kv_cols || mask->ne[1] < Q->ne[1])) {
        return false;
    }

    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    return true;
}

void ggml_cuda_flash_attn_ext_gqa_q8(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    float scale = 1.0f;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));

    const int n_tokens  = (int) Q->ne[1];
    const int n_head    = (int) Q->ne[2];
    const int n_seq     = (int) Q->ne[3];
    const int n_kv      = (int) (kv_rows ? kv_rows->ne[0] : K->ne[1]);
    const int n_head_kv = (int) K->ne[2];
    const int ntiles_kv = n_kv / FATTN_GQA_TILE_KV;

    const int dev = ggml_cuda_get_device();
    const int nsm = ggml_cuda_info().devices[dev].nsm;

    const int n_base_blocks = n_head_kv * n_seq;

    int n_splits = 1;
    int tiles_per_unit = ntiles_kv;
    if (n_tokens == 1) {
        // 4 warps per block split KV tiles; target 3 blocks/SM (max 56 splits) when n_kv is large
        const int max_splits = std::max(1, ntiles_kv / FATTN_GQA_NWARPS);
        if (ntiles_kv <= 32) {
            n_splits = 1; // <= 512 KV tokens: single block per KV head, zero combine launch!
        } else {
            const int target_blocks = 3 * nsm;
            n_splits = (target_blocks + n_base_blocks - 1) / n_base_blocks;
            n_splits = std::max(1, std::min({ max_splits, 56, n_splits }));
        }
        const int total_warps = n_splits * FATTN_GQA_NWARPS;
        tiles_per_unit = (ntiles_kv + total_warps - 1) / total_warps;
        // Trim trailing empty blocks
        n_splits = (ntiles_kv + tiles_per_unit * FATTN_GQA_NWARPS - 1) / (tiles_per_unit * FATTN_GQA_NWARPS);
    } else {
        if (ntiles_kv <= 16) {
            n_splits = 1;
        } else {
            const int target_blocks = 4 * nsm;
            n_splits = (target_blocks + n_base_blocks - 1) / n_base_blocks;
            n_splits = std::max(1, std::min({ ntiles_kv, 64, n_splits }));
        }
        tiles_per_unit = (ntiles_kv + n_splits - 1) / n_splits;
        n_splits = (ntiles_kv + tiles_per_unit - 1) / tiles_per_unit;
    }

    ggml_cuda_pool & pool = ctx.pool();
    ggml_cuda_pool_alloc<float>  dst_tmp(pool);
    ggml_cuda_pool_alloc<float2> dst_tmp_meta(pool);

    float  * dst_out  = (float *) dst->data;
    float2 * meta_out = nullptr;
    if (n_splits > 1) {
        dst_tmp.alloc((size_t) n_splits * ggml_nelements(dst));
        dst_tmp_meta.alloc((size_t) n_splits * ggml_nrows(dst));
        dst_out  = dst_tmp.ptr;
        meta_out = dst_tmp_meta.ptr;
    }

    const int64_t s01  = Q->nb[1] / sizeof(float);
    const int64_t s02  = Q->nb[2] / sizeof(float);
    const int64_t s03  = Q->nb[3] / sizeof(float);
    const int64_t s31  = mask ? (mask->nb[1] / sizeof(half)) : 0;
    const int64_t s33  = mask ? (mask->nb[3] / sizeof(half)) : 0;
    const int     ne33 = mask ? (int) mask->ne[3] : 1;

    const dim3 grid(1, n_splits, n_head_kv * n_seq);
    const dim3 block(32, FATTN_GQA_NWARPS, 1);
    cudaStream_t stream = ctx.stream();

    const int64_t nb13 = kv_rows ? 0 : K->nb[3];
    const int64_t nb23 = kv_rows ? 0 : V->nb[3];
    const int32_t * rows_d = kv_rows ? (const int32_t *) kv_rows->data : nullptr;

    if (n_tokens == 1) {
        auto kernel = kv_rows ? flash_attn_gqa_q8_tc_n1_kernel<true> : flash_attn_gqa_q8_tc_n1_kernel<false>;
        kernel<<<grid, block, 0, stream>>>(
            (const float *) Q->data, (const char *) K->data, (const char *) V->data,
            mask ? (const half *) mask->data : nullptr, rows_d,
            dst_out, meta_out, scale,
            n_head, n_head_kv, n_kv, tiles_per_unit,
            s02, s03,
            K->nb[1], K->nb[2], nb13,
            V->nb[1], V->nb[2], nb23,
            ne33, s33);
    } else {
        auto kernel = kv_rows ? flash_attn_gqa_q8_tc_n4_kernel<true> : flash_attn_gqa_q8_tc_n4_kernel<false>;
        kernel<<<grid, block, 0, stream>>>(
            (const float *) Q->data, (const char *) K->data, (const char *) V->data,
            mask ? (const half *) mask->data : nullptr, rows_d,
            dst_out, meta_out, scale,
            n_tokens, n_head, n_head_kv, n_kv, tiles_per_unit,
            s01, s02, s03,
            K->nb[1], K->nb[2], nb13,
            V->nb[1], V->nb[2], nb23,
            ne33, s31, s33);
    }
    CUDA_CHECK(cudaGetLastError());

    if (n_splits > 1) {
        const dim3 block_combine(FATTN_GQA_D, 1, 1);
        const dim3 grid_combine(n_tokens, n_head, n_seq);
        const size_t smem_combine = (size_t) n_splits * sizeof(float2);
        flash_attn_combine_results<FATTN_GQA_D><<<grid_combine, block_combine, smem_combine, stream>>>(
            dst_tmp.ptr, dst_tmp_meta.ptr, (float *) dst->data, n_splits);
        CUDA_CHECK(cudaGetLastError());
    }
}

// ============================================================================
// 2. Fused MoE Down + Weighted Reduction + Shared Expert Down + Residual Add
// ============================================================================
// 2 rows per warp x 4 warps/block = 8 output rows per block (256 blocks for N=2048).
// Doubles memory-level parallelism on Q4_K / Q6_K weights and halves shared-memory
// prologue traffic for the 17*16 block_q8_1 activations.

static constexpr int MOE_DOWN_MAX_EXPERTS  = 16;
static constexpr int MOE_DOWN_K_FIXED      = 512;
static constexpr int MOE_DOWN_Q8_BLOCKS    = MOE_DOWN_K_FIXED / QK8_1; // 16
static constexpr int MOE_DOWN_NWARPS       = 8;
static constexpr int MOE_DOWN_ROWS_PER_BLK = MOE_DOWN_NWARPS; // 8 (1 row/warp -> halves s_act prologue traffic)

// 4 blocks per activation row (68 blocks for 17 slots -> saturates all 28 SMs)
__launch_bounds__(128, 4)
static __global__ void quantize_moe_down_q8_1_kernel(
        const float * __restrict__ routed_act,
        const float * __restrict__ shexp_act,
        block_q8_1  * __restrict__ out_q8_1,
        const int                  K,
        const int                  n_expert_used,
        const int                  n_slots) {
    const int blk_idx  = blockIdx.x;
    const int slot     = blk_idx >> 2;  // 0 .. n_slots - 1
    const int chunk    = blk_idx & 3;   // 0 .. 3 (4 blocks of 32 per chunk = 128 floats)
    const int tok      = blockIdx.y;
    const int lane     = threadIdx.x;
    const int warp     = threadIdx.y;   // 0 .. 3
    const int n_blocks = K / QK8_1;
    const int ib       = chunk * 4 + warp;

    if (ib >= n_blocks) {
        return;
    }

    const float * src_row = (slot < n_expert_used)
        ? (routed_act + ((int64_t) tok * n_expert_used + slot) * K)
        : (shexp_act  + (int64_t) tok * K);

    block_q8_1 * dst_row = out_q8_1 + ((int64_t) tok * n_slots + slot) * n_blocks;

    const float xi = src_row[ib * QK8_1 + lane];
    float amax = warp_reduce_max<QK8_1>(fabsf(xi));

    const float  d = amax / 127.0f;
    const int8_t q = (amax == 0.0f) ? 0 : (int8_t) roundf(xi / d);
    const int  sum = warp_reduce_sum<QK8_1, true>((int) q);

    dst_row[ib].qs[lane] = q;
    if (lane == 0) {
        dst_row[ib].ds = make_half2(d, d * sum);
    }
}

template <ggml_type type>
__launch_bounds__(MOE_DOWN_NWARPS * 32, 2)
static __global__ void moe_down_fused_k512_kernel(
        const void  * __restrict__ down_exps,
        const void  * __restrict__ down_shexp,
        const block_q8_1 * __restrict__ act_q8_1,
        const int32_t * __restrict__ ids,
        const float * __restrict__ weights,
        const float * __restrict__ residual,
        float       * __restrict__ dst,
        const int                  N,
        const int                  n_expert_used,
        const int                  n_slots,
        const int                  stride_row_x,
        const int                  stride_channel_x,
        const int                  ids_stride) {
    static_assert(type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K, "unsupported quant type");
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = (type == GGML_TYPE_Q4_K) ? VDR_Q4_K_Q8_1_MMVQ : VDR_Q6_K_Q8_1_MMVQ;
    static_assert(qi / vdr == 16 && MOE_DOWN_K_FIXED / qk == 2, "1 warp must exactly cover K=512");

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * 32 + lane;
    const int tok  = blockIdx.y;
    const int row  = blockIdx.x * MOE_DOWN_ROWS_PER_BLK + warp;

    __shared__ block_q8_1 s_act[(MOE_DOWN_MAX_EXPERTS + 1) * MOE_DOWN_Q8_BLOCKS];
    __shared__ int32_t    s_ids[MOE_DOWN_MAX_EXPERTS];
    __shared__ float      s_weights[MOE_DOWN_MAX_EXPERTS];

    const uint32_t * src_u32 = (const uint32_t *) (act_q8_1 + (int64_t) tok * n_slots * MOE_DOWN_Q8_BLOCKS);
    uint32_t       * dst_u32 = (uint32_t *) s_act;
    const int total_u32 = (n_slots * MOE_DOWN_Q8_BLOCKS * (int) sizeof(block_q8_1)) / 4;
    for (int i = tid; i < total_u32; i += MOE_DOWN_NWARPS * 32) {
        dst_u32[i] = src_u32[i];
    }
    if (tid < n_expert_used) {
        s_ids[tid]     = ids[(int64_t) tok * ids_stride + tid];
        s_weights[tid] = weights[(int64_t) tok * n_expert_used + tid];
    }
    __syncthreads();

    if (row >= N) {
        return;
    }

    const int kbx = lane >> 4;
    const int kby = kbx * (qk / QK8_1);
    const int kqs = vdr * (lane & 15);

    float acc = 0.0f;

    for (int e = 0; e < n_expert_used; ++e) {
        const int   exp_id  = s_ids[e];
        const float w       = s_weights[e];
        const int   kbx_off = exp_id * stride_channel_x + row * stride_row_x + kbx;
        const block_q8_1 * y_blk = &s_act[e * MOE_DOWN_Q8_BLOCKS + kby];

        if constexpr (type == GGML_TYPE_Q4_K) {
            acc = fmaf(w, vec_dot_q4_K_q8_1(down_exps, y_blk, kbx_off, kqs), acc);
        } else {
            acc = fmaf(w, vec_dot_q6_K_q8_1(down_exps, y_blk, kbx_off, kqs), acc);
        }
    }

    if (down_shexp != nullptr) {
        const int kbx_off = row * stride_row_x + kbx;
        const block_q8_1 * y_blk = &s_act[n_expert_used * MOE_DOWN_Q8_BLOCKS + kby];

        if constexpr (type == GGML_TYPE_Q4_K) {
            acc += vec_dot_q4_K_q8_1(down_shexp, y_blk, kbx_off, kqs);
        } else {
            acc += vec_dot_q6_K_q8_1(down_shexp, y_blk, kbx_off, kqs);
        }
    }

    acc = warp_reduce_sum<32>(acc);

    if (lane == 0) {
        if (residual != nullptr) {
            acc += residual[(int64_t) tok * N + row];
        }
        dst[(int64_t) tok * N + row] = acc;
    }
}

bool ggml_cuda_should_use_moe_down_fused(
        const ggml_tensor * down_exps,
        const ggml_tensor * routed_act,
        const ggml_tensor * ids,
        const ggml_tensor * weights,
        const ggml_tensor * down_shexp,
        const ggml_tensor * shexp_act,
        const ggml_tensor * residual,
        const ggml_tensor * dst) {
    static const bool down_enabled = env_flag_enabled("GGML_CUDA_MINICPM5_DOWN");
    if (!ggml_cuda_minicpm5_fused_enabled() || !down_enabled) {
        return false;
    }
    if (!down_exps || !routed_act || !ids || !weights || !dst) {
        return false;
    }
    if (down_exps->type != GGML_TYPE_Q4_K && down_exps->type != GGML_TYPE_Q6_K) {
        return false;
    }
    if (routed_act->type != GGML_TYPE_F32 || weights->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (down_exps->ne[0] != MOE_DOWN_K_FIXED || down_exps->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(down_exps) || !ggml_is_contiguous(routed_act) || !ggml_is_contiguous(weights) || !ggml_is_contiguous(dst)) {
        return false;
    }

    const int64_t n_expert_used = routed_act->ne[1];
    const int64_t n_tokens      = routed_act->ne[2];
    if (routed_act->ne[0] != MOE_DOWN_K_FIXED || routed_act->ne[3] != 1) {
        return false;
    }
    if (n_expert_used < 1 || n_expert_used > MOE_DOWN_MAX_EXPERTS) {
        return false;
    }
    if (n_tokens < 1 || n_tokens > 8) {
        return false;
    }
    if (ids->ne[0] != n_expert_used || ids->ne[1] != n_tokens || ids->ne[2] != 1 || ids->ne[3] != 1) {
        return false;
    }
    if (weights->ne[0] != 1 || weights->ne[1] != n_expert_used || weights->ne[2] != n_tokens || weights->ne[3] != 1) {
        return false;
    }
    if (dst->ne[0] != down_exps->ne[1] || dst->ne[1] != n_tokens || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }

    if (down_shexp != nullptr) {
        if (shexp_act == nullptr || down_shexp->type != down_exps->type || shexp_act->type != GGML_TYPE_F32) {
            return false;
        }
        if (down_shexp->ne[0] != down_exps->ne[0] || down_shexp->ne[1] != down_exps->ne[1] ||
                down_shexp->ne[2] != 1 || down_shexp->ne[3] != 1) {
            return false;
        }
        if (shexp_act->ne[0] != MOE_DOWN_K_FIXED || shexp_act->ne[1] != n_tokens ||
                shexp_act->ne[2] != 1 || shexp_act->ne[3] != 1) {
            return false;
        }
        if (!ggml_is_contiguous(down_shexp) || !ggml_is_contiguous(shexp_act)) {
            return false;
        }
    }

    if (residual != nullptr) {
        if (residual->type != GGML_TYPE_F32 || !ggml_is_contiguous(residual) ||
                residual->ne[0] != dst->ne[0] || residual->ne[1] != dst->ne[1] ||
                residual->ne[2] != 1 || residual->ne[3] != 1) {
            return false;
        }
    }

    return true;
}

void ggml_cuda_op_moe_down_fused(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor *         down_exps,
        const ggml_tensor *         routed_act,
        const ggml_tensor *         ids,
        const ggml_tensor *         weights,
        const ggml_tensor *         down_shexp,
        const ggml_tensor *         shexp_act,
        const ggml_tensor *         residual,
        ggml_tensor *               dst) {
    const int K             = (int) down_exps->ne[0];
    const int N             = (int) down_exps->ne[1];
    const int n_expert_used = (int) routed_act->ne[1];
    const int n_tokens      = (int) routed_act->ne[2];
    const int n_slots       = n_expert_used + (down_shexp != nullptr ? 1 : 0);

    const size_t ts               = ggml_type_size(down_exps->type);
    const int    stride_row_x     = (int) (down_exps->nb[1] / ts);
    const int    stride_channel_x = (int) (down_exps->nb[2] / ts);
    const int    ids_stride       = (int) (ids->nb[1] / sizeof(int32_t));

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<block_q8_1> act_q8_1(ctx.pool(), (size_t) n_tokens * n_slots * (K / QK8_1));

    {
        const dim3 grid_q(n_slots * 4, n_tokens, 1);
        const dim3 block_q(32, 4, 1);
        quantize_moe_down_q8_1_kernel<<<grid_q, block_q, 0, stream>>>(
            (const float *) routed_act->data,
            shexp_act ? (const float *) shexp_act->data : nullptr,
            act_q8_1.ptr, K, n_expert_used, n_slots);
        CUDA_CHECK(cudaGetLastError());
    }

    {
        const dim3 grid((N + MOE_DOWN_ROWS_PER_BLK - 1) / MOE_DOWN_ROWS_PER_BLK, n_tokens, 1);
        const dim3 block(32, MOE_DOWN_NWARPS, 1);
        if (down_exps->type == GGML_TYPE_Q4_K) {
            moe_down_fused_k512_kernel<GGML_TYPE_Q4_K><<<grid, block, 0, stream>>>(
                down_exps->data,
                down_shexp ? down_shexp->data : nullptr,
                act_q8_1.ptr,
                (const int32_t *) ids->data,
                (const float *) weights->data,
                residual ? (const float *) residual->data : nullptr,
                (float *) dst->data,
                N, n_expert_used, n_slots, stride_row_x, stride_channel_x, ids_stride);
        } else {
            moe_down_fused_k512_kernel<GGML_TYPE_Q6_K><<<grid, block, 0, stream>>>(
                down_exps->data,
                down_shexp ? down_shexp->data : nullptr,
                act_q8_1.ptr,
                (const int32_t *) ids->data,
                (const float *) weights->data,
                residual ? (const float *) residual->data : nullptr,
                (float *) dst->data,
                N, n_expert_used, n_slots, stride_row_x, stride_channel_x, ids_stride);
        }
        CUDA_CHECK(cudaGetLastError());
    }
}

// ============================================================================
// 3. Fused RMSNorm + Q8_1 Quantize + 4-Way Q/K/V/Gate Projection
// ============================================================================
// Replaces: rms_norm_f32 + 4x quantize_q8_1 + 4x mul_mat_vec_q (9 launches/layer)
// With:     rms_norm_quantize_q8_1 + multi_mmvq_4 (2 launches/layer)

static constexpr int FUSED_MMVQ_MAX_K         = 4096;
static constexpr int FUSED_MMVQ_MAX_Q8_BLOCKS = FUSED_MMVQ_MAX_K / QK8_1; // 128
static constexpr int FUSED_MMVQ_NWARPS        = 4;

// Fast single-pass 512-thread (16-warp) RMSNorm + Q8_1 quantization.
// For K=2048 (64 Q8_1 blocks): each warp handles 4 Q8_1 blocks and caches x in registers.
__launch_bounds__(512, 2)
static __global__ void rms_norm_quantize_q8_1_kernel(
        const float * __restrict__ inp,
        const float * __restrict__ norm_w,
        block_q8_1  * __restrict__ out_q8_1,
        const int                  K,
        const float                eps) {
    const int tok      = blockIdx.x;
    const int lane     = threadIdx.x; // 0..31
    const int warp     = threadIdx.y; // 0..15
    const int n_blocks = K / QK8_1;

    const float * x_row = inp + (int64_t) tok * K;

    // Cache up to 8 blocks/warp (covers K <= 4096) in registers to read inp only once
    float x_reg[8];
    float sum_sq = 0.0f;
    int   n_iter = 0;
    for (int ib = warp; ib < n_blocks; ib += 16) {
        const float v = x_row[ib * QK8_1 + lane];
        x_reg[n_iter++] = v;
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = warp_reduce_sum<32>(sum_sq);

    __shared__ float s_sum[16];
    if (lane == 0) {
        s_sum[warp] = sum_sq;
    }
    __syncthreads();

    float total_sq = (lane < 16) ? s_sum[lane] : 0.0f;
    total_sq = warp_reduce_sum<32>(total_sq);
    const float inv_rms = rsqrtf(total_sq / (float) K + eps);

    block_q8_1 * dst_row = out_q8_1 + (int64_t) tok * n_blocks;
    int iter = 0;
    for (int ib = warp; ib < n_blocks; ib += 16) {
        const int   idx  = ib * QK8_1 + lane;
        const float xi   = x_reg[iter++] * inv_rms * norm_w[idx];
        const float amax = warp_reduce_max<QK8_1>(fabsf(xi));

        const float  d = amax / 127.0f;
        const int8_t q = (amax == 0.0f) ? 0 : (int8_t) roundf(xi / d);
        const int  sum = warp_reduce_sum<QK8_1, true>((int) q);

        dst_row[ib].qs[lane] = q;
        if (lane == 0) {
            dst_row[ib].ds = make_half2(d, d * sum);
        }
    }
}

struct multi_mmvq_4_args {
    const void * w[4];
    float      * dst[4];
    int          N[4];
    int          type[4]; // GGML_TYPE_Q4_K or GGML_TYPE_Q6_K
    int          stride_row[4];
    int          row_off[5]; // prefix sums of N[0..3]
};

__launch_bounds__(FUSED_MMVQ_NWARPS * 32, 4)
static __global__ void multi_mmvq_4_kernel(
        const multi_mmvq_4_args    args,
        const block_q8_1 * __restrict__ y_q8_1,
        const int                  K) {
    const int lane     = threadIdx.x;
    const int warp     = threadIdx.y;
    const int tid      = warp * 32 + lane;
    const int tok      = blockIdx.y;
    const int row_glob = blockIdx.x * FUSED_MMVQ_NWARPS + warp;
    const int n_blocks = K / QK8_1;

    __shared__ block_q8_1 s_y[FUSED_MMVQ_MAX_Q8_BLOCKS];
    const uint32_t * src_u32 = (const uint32_t *) (y_q8_1 + (int64_t) tok * n_blocks);
    uint32_t       * dst_u32 = (uint32_t *) s_y;
    const int total_u32 = (n_blocks * (int) sizeof(block_q8_1)) / 4;
    for (int i = tid; i < total_u32; i += FUSED_MMVQ_NWARPS * 32) {
        dst_u32[i] = src_u32[i];
    }
    __syncthreads();

    if (row_glob >= args.row_off[4]) {
        return;
    }

    int m = 0;
    if (row_glob >= args.row_off[2]) {
        m = (row_glob >= args.row_off[3]) ? 3 : 2;
    } else {
        m = (row_glob >= args.row_off[1]) ? 1 : 0;
    }

    const int    local_row  = row_glob - args.row_off[m];
    const void * wm         = args.w[m];
    const int    stride_row = args.stride_row[m];
    const int    blocks_row = K / QK_K;
    const int    kqs        = 2 * (lane & 15);

    float acc = 0.0f;
    if (args.type[m] == GGML_TYPE_Q4_K) {
        for (int kbx = lane >> 4; kbx < blocks_row; kbx += 2) {
            acc += vec_dot_q4_K_q8_1(wm, &s_y[kbx * (QK_K / QK8_1)], local_row * stride_row + kbx, kqs);
        }
    } else {
        for (int kbx = lane >> 4; kbx < blocks_row; kbx += 2) {
            acc += vec_dot_q6_K_q8_1(wm, &s_y[kbx * (QK_K / QK8_1)], local_row * stride_row + kbx, kqs);
        }
    }

    acc = warp_reduce_sum<32>(acc);
    if (lane == 0) {
        args.dst[m][(int64_t) tok * args.N[m] + local_row] = acc;
    }
}

bool ggml_cuda_should_use_rms_norm_qkv_gate_fused(
        const ggml_tensor * inp,
        const ggml_tensor * norm_w,
        const ggml_tensor * const w[4],
        const ggml_tensor * const dst[4]) {
    static const bool qkv_enabled = env_flag_enabled("GGML_CUDA_MINICPM5_QKV");
    if (!ggml_cuda_minicpm5_fused_enabled() || !qkv_enabled) {
        return false;
    }
    if (!inp || !norm_w || inp->type != GGML_TYPE_F32 || norm_w->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(inp) || !ggml_is_contiguous(norm_w)) {
        return false;
    }
    const int64_t K        = inp->ne[0];
    const int64_t n_tokens = inp->ne[1];
    if (inp->ne[2] != 1 || inp->ne[3] != 1 || norm_w->ne[0] != K || norm_w->ne[1] != 1 || norm_w->ne[2] != 1 || norm_w->ne[3] != 1) {
        return false;
    }
    if (K < 256 || K > FUSED_MMVQ_MAX_K || K % 256 != 0) {
        return false;
    }
    // For n_tokens >= 2, stock mul_mat_q_few uses int8 Tensor Cores sharing weights across tokens
    if (n_tokens != 1) {
        return false;
    }
    for (int m = 0; m < 4; ++m) {
        if (!w[m] || !dst[m]) {
            return false;
        }
        if (w[m]->type != GGML_TYPE_Q4_K && w[m]->type != GGML_TYPE_Q6_K) {
            return false;
        }
        if (dst[m]->type != GGML_TYPE_F32 || !ggml_is_contiguous(w[m]) || !ggml_is_contiguous(dst[m])) {
            return false;
        }
        if (w[m]->ne[0] != K || w[m]->ne[2] != 1 || w[m]->ne[3] != 1) {
            return false;
        }
        if (dst[m]->ne[0] != w[m]->ne[1] || dst[m]->ne[1] != n_tokens || dst[m]->ne[2] != 1 || dst[m]->ne[3] != 1) {
            return false;
        }
    }
    return true;
}

void ggml_cuda_op_rms_norm_qkv_gate_fused(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor *         inp,
        const ggml_tensor *         norm_w,
        float                       eps,
        const ggml_tensor * const   w[4],
        ggml_tensor * const         dst[4]) {
    const int K        = (int) inp->ne[0];
    const int n_tokens = (int) inp->ne[1];
    const int n_blocks = K / QK8_1;

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<block_q8_1> y_q8_1(ctx.pool(), (size_t) n_tokens * n_blocks);

    {
        const dim3 grid_n(n_tokens, 1, 1);
        const dim3 block_n(32, 16, 1);
        rms_norm_quantize_q8_1_kernel<<<grid_n, block_n, 0, stream>>>(
            (const float *) inp->data, (const float *) norm_w->data, y_q8_1.ptr, K, eps);
        CUDA_CHECK(cudaGetLastError());
    }

    multi_mmvq_4_args args{};
    args.row_off[0] = 0;
    for (int m = 0; m < 4; ++m) {
        args.w[m]          = w[m]->data;
        args.dst[m]        = (float *) dst[m]->data;
        args.N[m]          = (int) w[m]->ne[1];
        args.type[m]       = (int) w[m]->type;
        args.stride_row[m] = (int) (w[m]->nb[1] / ggml_type_size(w[m]->type));
        args.row_off[m + 1] = args.row_off[m] + args.N[m];
    }

    const int total_rows = args.row_off[4];
    const dim3 grid((total_rows + FUSED_MMVQ_NWARPS - 1) / FUSED_MMVQ_NWARPS, n_tokens, 1);
    const dim3 block(32, FUSED_MMVQ_NWARPS, 1);
    multi_mmvq_4_kernel<<<grid, block, 0, stream>>>(args, y_q8_1.ptr, K);
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// 4. Fused Sigmoid(gate) * x -> Q8_1 + Q4_K Output Projection (+ Residual Add)
// ============================================================================
// Replaces: unary_gated_sigmoid + quantize_q8_1 + mul_mat_vec_q (3 launches/layer)
// With:     sigmoid_mul_quantize_q8_1 + mmvq_q4k_bias (2 launches, zero F32 roundtrip)

__launch_bounds__(128, 4)
static __global__ void sigmoid_mul_quantize_q8_1_kernel(
        const float * __restrict__ x,
        const float * __restrict__ gate,
        block_q8_1  * __restrict__ out_q8_1,
        const int                  K) {
    const int tok      = blockIdx.y;
    const int lane     = threadIdx.x;
    const int warp     = threadIdx.y;
    const int ib       = blockIdx.x * 4 + warp;
    const int n_blocks = K / QK8_1;
    if (ib >= n_blocks) {
        return;
    }

    const int64_t idx = (int64_t) tok * K + ib * QK8_1 + lane;
    const float   g   = gate[idx];
    const float   sig = 1.0f / (1.0f + expf(-g));
    const float   xi  = x[idx] * sig;

    const float amax = warp_reduce_max<QK8_1>(fabsf(xi));
    const float  d   = amax / 127.0f;
    const int8_t q   = (amax == 0.0f) ? 0 : (int8_t) roundf(xi / d);
    const int    sum = warp_reduce_sum<QK8_1, true>((int) q);

    block_q8_1 * dst_blk = out_q8_1 + (int64_t) tok * n_blocks + ib;
    dst_blk->qs[lane] = q;
    if (lane == 0) {
        dst_blk->ds = make_half2(d, d * sum);
    }
}

__launch_bounds__(FUSED_MMVQ_NWARPS * 32, 4)
static __global__ void mmvq_q4k_bias_kernel(
        const void       * __restrict__ w,
        const block_q8_1 * __restrict__ y_q8_1,
        const float      * __restrict__ residual,
        float            * __restrict__ dst,
        const int                       K,
        const int                       N,
        const int                       stride_row) {
    const int lane     = threadIdx.x;
    const int warp     = threadIdx.y;
    const int tid      = warp * 32 + lane;
    const int tok      = blockIdx.y;
    const int row      = blockIdx.x * FUSED_MMVQ_NWARPS + warp;
    const int n_blocks = K / QK8_1;

    __shared__ block_q8_1 s_y[FUSED_MMVQ_MAX_Q8_BLOCKS];
    const uint32_t * src_u32 = (const uint32_t *) (y_q8_1 + (int64_t) tok * n_blocks);
    uint32_t       * dst_u32 = (uint32_t *) s_y;
    const int total_u32 = (n_blocks * (int) sizeof(block_q8_1)) / 4;
    for (int i = tid; i < total_u32; i += FUSED_MMVQ_NWARPS * 32) {
        dst_u32[i] = src_u32[i];
    }
    __syncthreads();

    if (row >= N) {
        return;
    }

    const int blocks_row = K / QK_K;
    const int kqs        = 2 * (lane & 15);
    float acc = 0.0f;
    for (int kbx = lane >> 4; kbx < blocks_row; kbx += 2) {
        acc += vec_dot_q4_K_q8_1(w, &s_y[kbx * (QK_K / QK8_1)], row * stride_row + kbx, kqs);
    }
    acc = warp_reduce_sum<32>(acc);

    if (lane == 0) {
        if (residual != nullptr) {
            acc += residual[(int64_t) tok * N + row];
        }
        dst[(int64_t) tok * N + row] = acc;
    }
}

bool ggml_cuda_should_use_sigmoid_mul_mmvq_fused(
        const ggml_tensor * x,
        const ggml_tensor * gate,
        const ggml_tensor * w,
        const ggml_tensor * residual,
        const ggml_tensor * dst) {
    static const bool wo_enabled = env_flag_enabled("GGML_CUDA_MINICPM5_WO");
    if (!ggml_cuda_minicpm5_fused_enabled() || !wo_enabled) {
        return false;
    }
    if (!x || !gate || !w || !dst) {
        return false;
    }
    if (w->type != GGML_TYPE_Q4_K || x->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(x) || !ggml_is_contiguous(gate) || !ggml_is_contiguous(w) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const int64_t K        = w->ne[0];
    const int64_t N        = w->ne[1];
    const int64_t n_tokens = x->ne[1];
    if (K < 256 || K > FUSED_MMVQ_MAX_K || K % 256 != 0) {
        return false;
    }
    // For n_tokens >= 2, stock mul_mat_q_few uses int8 Tensor Cores sharing weights across tokens
    if (n_tokens != 1) {
        return false;
    }
    if (x->ne[0] != K || x->ne[2] != 1 || x->ne[3] != 1) {
        return false;
    }
    if (!ggml_are_same_shape(x, gate)) {
        return false;
    }
    if (w->ne[2] != 1 || w->ne[3] != 1 || dst->ne[0] != N || dst->ne[1] != n_tokens || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (residual != nullptr) {
        if (residual->type != GGML_TYPE_F32 || !ggml_is_contiguous(residual) || !ggml_are_same_shape(residual, dst)) {
            return false;
        }
    }
    return true;
}

void ggml_cuda_op_sigmoid_mul_mmvq_fused(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor *         x,
        const ggml_tensor *         gate,
        const ggml_tensor *         w,
        const ggml_tensor *         residual,
        ggml_tensor *               dst) {
    const int K          = (int) w->ne[0];
    const int N          = (int) w->ne[1];
    const int n_tokens   = (int) x->ne[1];
    const int n_blocks   = K / QK8_1;
    const int stride_row = (int) (w->nb[1] / ggml_type_size(w->type));

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<block_q8_1> y_q8_1(ctx.pool(), (size_t) n_tokens * n_blocks);

    {
        const dim3 grid_q((n_blocks + 3) / 4, n_tokens, 1);
        const dim3 block_q(32, 4, 1);
        sigmoid_mul_quantize_q8_1_kernel<<<grid_q, block_q, 0, stream>>>(
            (const float *) x->data, (const float *) gate->data, y_q8_1.ptr, K);
        CUDA_CHECK(cudaGetLastError());
    }

    {
        const dim3 grid((N + FUSED_MMVQ_NWARPS - 1) / FUSED_MMVQ_NWARPS, n_tokens, 1);
        const dim3 block(32, FUSED_MMVQ_NWARPS, 1);
        mmvq_q4k_bias_kernel<<<grid, block, 0, stream>>>(
            w->data, y_q8_1.ptr,
            residual ? (const float *) residual->data : nullptr,
            (float *) dst->data, K, N, stride_row);
        CUDA_CHECK(cudaGetLastError());
    }
}

// ============================================================================
// 5. Fused MoE Routed + Shared Gate/Up + SwiGLU (Q4_K, n_tokens == 1)
// ============================================================================
// 8 warps/block (1 warp per output row, ZERO post-prologue __syncthreads).
// Caches y_q8_1 once per 8 rows in shared memory (8x less L2 read traffic than
// stock mul_mat_vec_q's 1-row/block layout).

static constexpr int MOE_GU_NWARPS = 8;

__launch_bounds__(256, 4)
static __global__ void quantize_vec_q8_1_kernel(
        const float * __restrict__ x,
        block_q8_1  * __restrict__ out_q8_1,
        const int                  K) {
    const int lane     = threadIdx.x;
    const int warp     = threadIdx.y;
    const int ib       = blockIdx.x * 8 + warp;
    const int n_blocks = K / QK8_1;
    if (ib >= n_blocks) {
        return;
    }

    const float  xi   = x[ib * QK8_1 + lane];
    const float  amax = warp_reduce_max<QK8_1>(fabsf(xi));
    const float  d    = amax / 127.0f;
    const int8_t q    = (amax == 0.0f) ? 0 : (int8_t) roundf(xi / d);
    const int    sum  = warp_reduce_sum<QK8_1, true>((int) q);

    out_q8_1[ib].qs[lane] = q;
    if (lane == 0) {
        out_q8_1[ib].ds = make_half2(d, d * sum);
    }
}

__launch_bounds__(MOE_GU_NWARPS * 32, 2)
static __global__ void moe_gate_up_fused_q4k_n1_kernel(
        const void       * __restrict__ up_exps,
        const void       * __restrict__ gate_exps,
        const void       * __restrict__ shared_up,
        const void       * __restrict__ shared_gate,
        const block_q8_1 * __restrict__ y_q8_1,
        const int32_t    * __restrict__ ids,
        float            * __restrict__ routed_dst,
        float            * __restrict__ shared_dst,
        const int                       K,
        const int                       N,
        const int                       n_expert_used,
        const int                       stride_row_x,
        const int                       stride_channel_x) {
    const int lane     = threadIdx.x;
    const int warp     = threadIdx.y;
    const int tid      = warp * 32 + lane;
    const int row      = blockIdx.x * MOE_GU_NWARPS + warp;
    const int slot     = blockIdx.y; // 0..n_expert_used-1: routed, n_expert_used: shared
    const int n_blocks = K / QK8_1;

    __shared__ block_q8_1 s_y[FUSED_MMVQ_MAX_Q8_BLOCKS];
    const uint32_t * src_u32 = (const uint32_t *) y_q8_1;
    uint32_t       * dst_u32 = (uint32_t *) s_y;
    const int total_u32 = (n_blocks * (int) sizeof(block_q8_1)) / 4;
    for (int i = tid; i < total_u32; i += MOE_GU_NWARPS * 32) {
        dst_u32[i] = src_u32[i];
    }
    __syncthreads();

    if (row >= N) {
        return;
    }

    const bool   is_shared = (slot == n_expert_used);
    const void * vup       = is_shared ? shared_up : up_exps;
    const void * vgate     = is_shared ? shared_gate : gate_exps;
    const int    exp_id    = is_shared ? 0 : ids[slot];
    const int    kbx_base  = exp_id * stride_channel_x + row * stride_row_x;
    const int    blocks_row = K / QK_K;
    const int    kqs       = 2 * (lane & 15);

    float acc_up   = 0.0f;
    float acc_gate = 0.0f;
    for (int kbx = lane >> 4; kbx < blocks_row; kbx += 2) {
        const block_q8_1 * y_blk = &s_y[kbx * (QK_K / QK8_1)];
        acc_up   += vec_dot_q4_K_q8_1(vup,   y_blk, kbx_base + kbx, kqs);
        acc_gate += vec_dot_q4_K_q8_1(vgate, y_blk, kbx_base + kbx, kqs);
    }

    acc_up   = warp_reduce_sum<32>(acc_up);
    acc_gate = warp_reduce_sum<32>(acc_gate);

    if (lane == 0) {
        const float silu_g = acc_gate / (1.0f + expf(-acc_gate));
        const float res    = acc_up * silu_g;
        if (is_shared) {
            shared_dst[row] = res;
        } else {
            routed_dst[(int64_t) slot * N + row] = res;
        }
    }
}

bool ggml_cuda_should_use_moe_gate_up_fused(
        const ggml_tensor * up_exps,
        const ggml_tensor * gate_exps,
        const ggml_tensor * inp,
        const ggml_tensor * ids,
        const ggml_tensor * shared_up,
        const ggml_tensor * shared_gate,
        const ggml_tensor * routed_dst,
        const ggml_tensor * shared_dst,
        ggml_glu_op         glu_op) {
    static const bool gu_enabled = env_flag_enabled("GGML_CUDA_MINICPM5_GATEUP");
    if (!ggml_cuda_minicpm5_fused_enabled() || !gu_enabled) {
        return false;
    }
    if (glu_op != GGML_GLU_OP_SWIGLU) {
        return false;
    }
    if (!up_exps || !gate_exps || !inp || !ids || !shared_up || !shared_gate || !routed_dst || !shared_dst) {
        return false;
    }
    if (up_exps->type != GGML_TYPE_Q4_K || gate_exps->type != GGML_TYPE_Q4_K ||
            shared_up->type != GGML_TYPE_Q4_K || shared_gate->type != GGML_TYPE_Q4_K) {
        return false;
    }
    if (inp->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
            routed_dst->type != GGML_TYPE_F32 || shared_dst->type != GGML_TYPE_F32) {
        return false;
    }
    // Single-token decode only (inp shape is [K, 1, n_tokens])
    if (inp->ne[1] != 1 || inp->ne[2] != 1 || inp->ne[3] != 1) {
        return false;
    }
    const int64_t K = up_exps->ne[0];
    if (K < 256 || K > FUSED_MMVQ_MAX_K || K % 256 != 0) {
        return false;
    }
    if (!ggml_is_contiguous(up_exps) || !ggml_is_contiguous(gate_exps) ||
            !ggml_is_contiguous(shared_up) || !ggml_is_contiguous(shared_gate) ||
            !ggml_is_contiguous(inp) || !ggml_is_contiguous(routed_dst) || !ggml_is_contiguous(shared_dst)) {
        return false;
    }
    return true;
}

void ggml_cuda_op_moe_gate_up_fused(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor *         up_exps,
        const ggml_tensor *         gate_exps,
        const ggml_tensor *         inp,
        const ggml_tensor *         ids,
        const ggml_tensor *         shared_up,
        const ggml_tensor *         shared_gate,
        ggml_tensor *               routed_dst,
        ggml_tensor *               shared_dst) {
    const int K                = (int) up_exps->ne[0];
    const int N                = (int) up_exps->ne[1];
    const int n_expert_used    = (int) routed_dst->ne[1];
    const int n_blocks         = K / QK8_1;
    const size_t ts            = ggml_type_size(up_exps->type);
    const int stride_row_x     = (int) (up_exps->nb[1] / ts);
    const int stride_channel_x = (int) (up_exps->nb[2] / ts);

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<block_q8_1> y_q8_1(ctx.pool(), (size_t) n_blocks);

    {
        const dim3 grid_q((n_blocks + 7) / 8, 1, 1);
        const dim3 block_q(32, 8, 1);
        quantize_vec_q8_1_kernel<<<grid_q, block_q, 0, stream>>>((const float *) inp->data, y_q8_1.ptr, K);
        CUDA_CHECK(cudaGetLastError());
    }

    {
        const dim3 grid((N + MOE_GU_NWARPS - 1) / MOE_GU_NWARPS, n_expert_used + 1, 1);
        const dim3 block(32, MOE_GU_NWARPS, 1);
        moe_gate_up_fused_q4k_n1_kernel<<<grid, block, 0, stream>>>(
            up_exps->data, gate_exps->data, shared_up->data, shared_gate->data,
            y_q8_1.ptr, (const int32_t *) ids->data,
            (float *) routed_dst->data, (float *) shared_dst->data,
            K, N, n_expert_used, stride_row_x, stride_channel_x);
        CUDA_CHECK(cudaGetLastError());
    }
}
