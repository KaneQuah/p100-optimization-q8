// Mat-vec products with quantized weights for the Tesla P100 (sm_60: no dp4a, slow unaligned loads), see mmvq-pascal.cuh.
#include "mmvq-pascal.cuh"

#ifdef GGML_CUDA_MMVQ_PASCAL

#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "mmvq.cuh"
#include "quantize-types.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <algorithm>
#include <cstdint>
#include <type_traits>

typedef float (*vec_dot_q_cuda_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return vec_dot_q1_0_q8_1;
        case GGML_TYPE_Q2_0:    return vec_dot_q2_0_q8_1;
        case GGML_TYPE_Q4_0:    return vec_dot_q4_0_q8_1;
        case GGML_TYPE_Q4_1:    return vec_dot_q4_1_q8_1;
        case GGML_TYPE_Q5_0:    return vec_dot_q5_0_q8_1;
        case GGML_TYPE_Q5_1:    return vec_dot_q5_1_q8_1;
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1;
        case GGML_TYPE_MXFP4:   return vec_dot_mxfp4_q8_1;
        case GGML_TYPE_NVFP4:   return vec_dot_nvfp4_q8_1;
        case GGML_TYPE_Q2_K:    return vec_dot_q2_K_q8_1;
        case GGML_TYPE_Q3_K:    return vec_dot_q3_K_q8_1;
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K:    return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K:    return vec_dot_q6_K_q8_1;
        case GGML_TYPE_IQ2_XXS: return vec_dot_iq2_xxs_q8_1;
        case GGML_TYPE_IQ2_XS:  return vec_dot_iq2_xs_q8_1;
        case GGML_TYPE_IQ2_S:   return vec_dot_iq2_s_q8_1;
        case GGML_TYPE_IQ3_XXS: return vec_dot_iq3_xxs_q8_1;
        case GGML_TYPE_IQ1_S:   return vec_dot_iq1_s_q8_1;
        case GGML_TYPE_IQ1_M:   return vec_dot_iq1_m_q8_1;
        case GGML_TYPE_IQ4_NL:  return vec_dot_iq4_nl_q8_1;
        case GGML_TYPE_IQ4_XS:  return vec_dot_iq4_xs_q8_1;
        case GGML_TYPE_IQ3_S:   return vec_dot_iq3_s_q8_1;
        default:                return nullptr;
    }
}

static constexpr __host__ __device__ int get_vdr_mmvq(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return VDR_Q1_0_Q8_1_MMVQ;
        case GGML_TYPE_Q2_0:    return VDR_Q2_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_0:    return VDR_Q4_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_1:    return VDR_Q4_1_Q8_1_MMVQ;
        case GGML_TYPE_Q5_0:    return VDR_Q5_0_Q8_1_MMVQ;
        case GGML_TYPE_Q5_1:    return VDR_Q5_1_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0:    return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_MXFP4:   return VDR_MXFP4_Q8_1_MMVQ;
        case GGML_TYPE_NVFP4:   return VDR_NVFP4_Q8_1_MMVQ;
        case GGML_TYPE_Q2_K:    return VDR_Q2_K_Q8_1_MMVQ;
        case GGML_TYPE_Q3_K:    return VDR_Q3_K_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:    return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:    return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:    return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XXS: return VDR_IQ2_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XS:  return VDR_IQ2_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_S:   return VDR_IQ2_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_XXS: return VDR_IQ3_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_S:   return VDR_IQ3_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_NL:  return VDR_IQ4_NL_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS:  return VDR_IQ4_XS_Q8_1_MMVQ;
        default:                return 1;
    }
}

// Byte size of one quantization block, needed to turn the per-row block index that
// vec_dot would otherwise re-multiply on every call into a plain pointer.
static constexpr __host__ __device__ int get_block_byte_size(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return sizeof(block_q1_0);
        case GGML_TYPE_Q2_0:    return sizeof(block_q2_0);
        case GGML_TYPE_Q4_0:    return sizeof(block_q4_0);
        case GGML_TYPE_Q4_1:    return sizeof(block_q4_1);
        case GGML_TYPE_Q5_0:    return sizeof(block_q5_0);
        case GGML_TYPE_Q5_1:    return sizeof(block_q5_1);
        case GGML_TYPE_Q8_0:    return sizeof(block_q8_0);
        case GGML_TYPE_MXFP4:   return sizeof(block_mxfp4);
        case GGML_TYPE_NVFP4:   return sizeof(block_nvfp4);
        case GGML_TYPE_Q2_K:    return sizeof(block_q2_K);
        case GGML_TYPE_Q3_K:    return sizeof(block_q3_K);
        case GGML_TYPE_Q4_K:    return sizeof(block_q4_K);
        case GGML_TYPE_Q5_K:    return sizeof(block_q5_K);
        case GGML_TYPE_Q6_K:    return sizeof(block_q6_K);
        case GGML_TYPE_IQ2_XXS: return sizeof(block_iq2_xxs);
        case GGML_TYPE_IQ2_XS:  return sizeof(block_iq2_xs);
        case GGML_TYPE_IQ2_S:   return sizeof(block_iq2_s);
        case GGML_TYPE_IQ3_XXS: return sizeof(block_iq3_xxs);
        case GGML_TYPE_IQ1_S:   return sizeof(block_iq1_s);
        case GGML_TYPE_IQ1_M:   return sizeof(block_iq1_m);
        case GGML_TYPE_IQ4_NL:  return sizeof(block_iq4_nl);
        case GGML_TYPE_IQ4_XS:  return sizeof(block_iq4_xs);
        case GGML_TYPE_IQ3_S:   return sizeof(block_iq3_s);
        default:                return 0;
    }
}

// Launch geometry, measured on 2x Tesla P100.
// warps per block for the multi-column (speculative decoding / small batch) path
#define P100_MMVQ_NWARPS_N 4
// output rows per block on the multi-column path: the activation is re-read by every block,
// so its total traffic scales as 1/rows
#define P100_MMVQ_ROWS_N   16
// Q4_K gets its own geometry: the values above were tuned against a Q6_K model and cost Q4_K
// ~2% (OPTLOG attempt 5). Defaults equal the shared ones; override with -D to sweep.
#ifndef P100_Q4K_NWARPS_1
#define P100_Q4K_NWARPS_1  2
#endif
#ifndef P100_Q4K_ROWS_1
#define P100_Q4K_ROWS_1    4
#endif
#ifndef P100_Q4K_NWARPS_N
#define P100_Q4K_NWARPS_N  P100_MMVQ_NWARPS_N
#endif
#ifndef P100_Q4K_ROWS_N
#define P100_Q4K_ROWS_N    P100_MMVQ_ROWS_N
#endif
// ncols_dst == 5 separately -- the full MTP verify batch at --spec-draft-n-max 4 -- where the
// shared 4x16 geometry falls off a step (m4096 k14336: n=4 193 us, n=5 270). 2x8 takes n=5 to
// 248 but loses at n=3 (171 vs 162), n=4 (209 vs 193) and n=8 (419 vs 386), so it is n=5 only.
// n=1 at 2x4 rather than the shared 2x2: 89.2 -> 80.2 us (2x8 96.6, 1x8 104.0, 4x4 83.4).
#ifndef P100_Q4K_NWARPS_N_LO
#define P100_Q4K_NWARPS_N_LO 2
#endif
#ifndef P100_Q4K_ROWS_N_LO
#define P100_Q4K_ROWS_N_LO   8
#endif
// whether the multi-column path also stages the activation (it costs shared memory that rows want)
// Q8_0 multi-column (with vdr 8): 4x8 rows beats the shared 4x16 by ~3-10%; n=1 keeps the shared 2x2
#ifndef P100_Q80_NWARPS_N
#define P100_Q80_NWARPS_N  4
#endif
#ifndef P100_Q80_ROWS_N
#define P100_Q80_ROWS_N    8
#endif
// IQ types at n=1: 2 warps x 4 rows is 4-12% faster than the shared 2x2 on big matrices; matrices of ~1.5k rows lose up to 15% (about 2 us)
#ifndef P100_IQ_ROWS_1
#define P100_IQ_ROWS_1     4
#endif

static constexpr __host__ __device__ int p100_rows_1(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_K:    return P100_Q4K_ROWS_1;
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:  return P100_IQ_ROWS_1;
        default:                return 2;
    }
}

static constexpr __host__ __device__ int p100_nwarps(const ggml_type type, const int ncols_dst) {
    const bool q4k = type == GGML_TYPE_Q4_K;
    if (ncols_dst == 1) {
        return q4k ? P100_Q4K_NWARPS_1 : 2;
    }
    return q4k ? (ncols_dst == 5 ? P100_Q4K_NWARPS_N_LO : P100_Q4K_NWARPS_N) : type == GGML_TYPE_Q8_0 ? P100_Q80_NWARPS_N : P100_MMVQ_NWARPS_N;
}

// small_rows: 1 row per block, so the warps split K instead of owning rows, and a 24-row matrix gets 24 blocks instead of 2
static constexpr __host__ __device__ int p100_rows_per_block(const ggml_type type, const int ncols_dst, const bool small_rows) {
    if (ncols_dst == 1) {
        return p100_rows_1(type);
    }
    return small_rows ? 1 : type == GGML_TYPE_Q4_K ? (ncols_dst == 5 ? P100_Q4K_ROWS_N_LO : P100_Q4K_ROWS_N) : type == GGML_TYPE_Q8_0 ? P100_Q80_ROWS_N : P100_MMVQ_ROWS_N;
}

// The index in src0 of the expert with this id, or -1 if it is skipped: a negative id (its rows are zero) or an expert of another device.
static __device__ __forceinline__ int32_t mmvq_expert_id(const ggml_cuda_mm_fusion_args_device & fusion, const int32_t id, bool & zero) {
    if (id < 0) {
        zero = true;
        return -1;
    }
    if (fusion.ids_n_local != 0) {
        const uint32_t local = id - fusion.ids_offset;
        if (local >= fusion.ids_n_local) {
            zero = fusion.ids_zero != 0;
            return -1;
        }
        return local;
    }
    return id;
}

template <ggml_type type, int ncols_dst, bool has_fusion, bool small_rows, bool multi, bool has_ids>
__launch_bounds__(p100_nwarps(type, ncols_dst)*WARP_SIZE, 1)
static __global__ void mul_mat_vec_q_p100(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, uint32_t nrows_x, const uint32_t stride_row_x, const uint32_t stride_col_y,
        uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int nwarps = p100_nwarps(type, ncols_dst);
    constexpr int rows_per_cuda_block = p100_rows_per_block(type, ncols_dst, small_rows);
    static_assert(!has_ids || ncols_dst == 1, "several tokens with ids take mul_mat_vec_q_moe_p100");
    // Give each warp its own output rows and let every warp walk the whole of K, instead of the
    // warps splitting K and sharing every row. The activation is re-read by every block of the
    // grid, so letting a block cover more rows divides that traffic -- and doing it this way keeps
    // the per-thread accumulator count, and so the register pressure, unchanged. It also removes
    // the cross-warp reduction at the end.
    constexpr bool split_rows = ncols_dst > 1 && !has_fusion && rows_per_cuda_block % nwarps == 0;
    constexpr int  rows_per_warp = split_rows ? rows_per_cuda_block/nwarps : rows_per_cuda_block;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const     int tid = warp_size*threadIdx.y + threadIdx.x;

    mmvq_stage_grid<type>(tid, nwarps*warp_size);

    // blocks past the first matrix belong to the extra matrices that share the activation
    int blk0 = 0;
    if constexpr (multi) {
#pragma unroll
        for (int m = 0; m < 3; ++m) {
            if (m < fusion.n_multi && blockIdx.x >= fusion.multi_blk0[m]) {
                vx       = fusion.multi_x[m];
                dst      = fusion.multi_dst[m];
                nrows_x  = fusion.multi_rows[m];
                blk0     = fusion.multi_blk0[m];
            }
        }
    }
    const     int row0 = rows_per_cuda_block*(blockIdx.x - blk0);
    const     int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = (float *) fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    uint32_t channel_x;
    uint32_t channel_y;
    uint32_t sample_dst;

    ggml_cuda_pdl_sync();
    sample_dst = blockIdx.z;
    if constexpr (has_ids) {
        bool zero = false;
        const int32_t id = shared_expert ? 0 : mmvq_expert_id(fusion, ids[channel_dst], zero);
        if (id < 0) {
            if (zero) {
                float * dst_zero = dst + sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;
                for (int i = tid; i < rows_per_cuda_block && uint32_t(row0 + i) < nrows_x; i += nwarps*warp_size) {
                    dst_zero[i] = 0.0f;
                }
            }
            return;
        }
        channel_x = id;
        channel_y = fastmodulo(channel_dst, nchannels_y);
    } else {
        channel_x = fastdiv(channel_dst, channel_ratio);
        channel_y = channel_dst;
    }

    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    [[maybe_unused]] const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op active_glu;
    float glu_limit = 0.0f;

    if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        glu_limit     = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            use_scale      = fusion.x_scale    != nullptr;
            use_gate_scale = fusion.gate_scale != nullptr && use_gate;
            x_scale        = (const float *) fusion.x_scale;
            gate_scale     = (const float *) fusion.gate_scale;
        }
    }


    [[maybe_unused]] float x_biases[ncols_dst]    = { 0.0f };
    [[maybe_unused]] float gate_biases[ncols_dst] = { 0.0f };
    [[maybe_unused]] float x_scales = 1.0f;
    [[maybe_unused]] float gate_scales = 1.0f;
    if constexpr (has_fusion) {
        // 1. Hide latency by prefetching bias, gates and scales here
        // 2. load only on threads that won't die after partial sum calculation
        const uint32_t channel_bias = has_ids ? channel_x : channel_dst;
        if (threadIdx.x < rows_per_cuda_block && threadIdx.y == 0 &&
            (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < stride_col_dst)) {
            if (use_bias) {
                x_bias = x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    x_biases[j] = x_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if (use_gate_bias) {
                gate_bias = gate_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    gate_biases[j] = gate_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if constexpr (type == GGML_TYPE_NVFP4) {
                if (use_scale) {
                    x_scales = x_scale[has_ids ? channel_x : 0];
                }
                if (use_gate_scale) {
                    gate_scales = gate_scale[has_ids ? channel_x : 0];
                }
            }
        }
    }

    // partial sum for each thread
    float tmp[ncols_dst][rows_per_warp] = {{0.0f}};
    float tmp_gate[ncols_dst][rows_per_warp] = {{0.0f}};

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
    const int warp_row0  = split_rows ? row0 + int(threadIdx.y)*rows_per_warp : row0;
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x + warp_row0*stride_row_x;

    // Cooperative staging of x through shared memory.
    //
    // This kernel is load-ISSUE bound on sm_60: measured throughput tracks the number of bytes
    // fetched per load *instruction*, not bandwidth (the card streams 605 GB/s but this kernel
    // reaches 236). Reading the quant fields straight from global costs ~7 load instructions per
    // block -- every ggml block size is 2 mod 4 (block_q6_K is 210 bytes) because each block
    // carries a 2-byte ggml_half, so get_int_b2 must issue two 16-bit loads for each quant word,
    // and the scales and block scale cost a load apiece. That is ~26 bytes per load instruction.
    //
    // Instead the warp pulls its whole contiguous run of blocks in with a few fully coalesced
    // 32-bit loads issued from the 4-byte-aligned base below the data, and the per-thread field
    // extraction then re-reads from shared memory, where the odd alignment is free. Crucially the
    // misalignment is *preserved* in shared memory rather than removed, which is what keeps the
    // global side aligned without having to repack or pad the weights.
    //
    // Modelled on sm_60 for q6_K this lifts the fetch from 259 GB/s to 491 GB/s.
    constexpr int blck_size       = get_block_byte_size(type);
    static_assert(blck_size > 0, "get_block_byte_size is missing an entry for this type");
    constexpr int blocks_per_warp = blocks_per_iter / nwarps; // == vdr*warp_size/qi
    // Stage in 16-byte units. The warp's run of blocks is contiguous, so the only thing that
    // stops a uint4 load is alignment -- and shared memory already tolerates an arbitrary byte
    // offset (see mis[] below), so the run can simply be fetched from the 16-byte-aligned
    // address below it and the offset carried into the extraction. One uint4 instruction moves
    // 512 bytes per warp against 128 for a 32-bit one, which cuts both the global load count
    // and the shared store count by 4x on a kernel bound by the number of memory instructions
    // it issues.
    constexpr int stage_u4     = (blocks_per_warp*blck_size + 15 + 15)/16; // + slack for misalignment
    constexpr int stage_rounds = (stage_u4 + warp_size - 1) / warp_size;

    __shared__ uint4 x_stage[nwarps][rows_per_warp][stage_u4];

    // Cooperative staging of the q8_1 activation.
    //
    // The activation reads are 32-bit and badly coalesced: within a warp consecutive lanes land
    // 16 bytes apart inside a 36-byte block_q8_1 and then jump to the next block, so one load
    // instruction fans out into many transactions. Every block of the grid reads the same
    // activation, so it is L2-resident and this costs request throughput rather than bandwidth --
    // replacing the activation with a constant makes the kernel 13.5% faster, while deleting the
    // whole dot product is worth under 1%. Pulling the warp's contiguous run of q8_1 blocks in
    // with coalesced uint4 loads and reading it back from shared memory removes the fan-out.
    constexpr int y_blocks_per_warp = blocks_per_warp * (qk/QK8_1);
    constexpr int y_stage_bytes     = y_blocks_per_warp * (int) sizeof(block_q8_1);
    // One column, staged per warp: each warp walks its own slice of K.
    constexpr bool stage_y_warp  = ncols_dst == 1 && y_stage_bytes <= 2048;
    // Several columns, staged once for the whole block: with split_rows every warp walks the same
    // K, so a single copy serves them all. The activation is 44% of this kernel and its main
    // register consumer (removing it takes REG 168 -> 71), and at this geometry occupancy is capped
    // by registers rather than shared memory, so the stage is effectively free.
    constexpr bool stage_y_block = split_rows && y_stage_bytes <= 2048;
    constexpr bool stage_y       = stage_y_warp || stage_y_block;
    constexpr int  y_slots       = stage_y_block ? ncols_dst : nwarps;
    constexpr int y_stage_u4     = stage_y ? (y_stage_bytes + 15 + 15)/16 : 1;
    constexpr int y_stage_rounds = (y_stage_u4 + nwarps*warp_size - 1) / (nwarps*warp_size);
    constexpr int y_stage_rounds_warp = (y_stage_u4 + warp_size - 1) / warp_size;

    [[maybe_unused]] __shared__ uint4 y_stage[y_slots][y_stage_u4];

    const int sub = threadIdx.x / (qi/vdr);  // which of the warp's blocks this thread reads
    const int kqs = vdr * (tid % (qi/vdr));  // x block quant index when casting the quants to int

    int mis[rows_per_warp];   // byte offset of the block run inside its staged copy
    int irows[rows_per_warp]; // clamped row index actually addressed, per staged row

    // The whole warp must iterate together for the staging barriers, so loop over the warp's
    // base block and bound the per-thread work with a guard rather than the loop condition.
    constexpr int kb_stride = split_rows ? blocks_per_warp : blocks_per_iter;
    for (int kbw = split_rows ? 0 : int(threadIdx.y)*blocks_per_warp; kbw < blocks_per_row_x; kbw += kb_stride) {
        const int nblk = min(blocks_per_warp, blocks_per_row_x - kbw);

        // previous iteration's readers must finish before we overwrite the stage
        if constexpr (stage_y_block) { __syncthreads(); } else { __syncwarp(); }
#pragma unroll
        for (int i = 0; i < rows_per_warp; ++i) {
            // Clamp the row used for addressing: a block covers rows_per_cuda_block rows whether or
            // not the tensor has that many left, and the results for the surplus rows are dropped at
            // write-back. Without this the staging reads off the end of the weights, which the
            // original two-row geometry got away with but eight rows would not.
            const int      arow   = min(warp_row0 + i, int(nrows_x) - 1);
            const int      irow   = arow - warp_row0;
            const char *   gsrc   = (const char *) vx + size_t(kbx_offset + irow*stride_row_x + kbw)*blck_size;
            const int      m      = (int) ((uintptr_t) gsrc & 15);
            const uint4 *  gsrc16 = (const uint4 *) ((uintptr_t) gsrc - m);
            const int      nu4    = (m + nblk*blck_size + 15) / 16;
            mis[i]   = m;
            irows[i] = arow;
            // Compile-time trip count and an explicit __ldg: with a runtime loop bound ptxas
            // emits predicated *generic* loads (LD.E) for the staging reads instead of LDG,
            // which throws away the whole point of staging.
#pragma unroll
            for (int r = 0; r < stage_rounds; ++r) {
                const int k = r*warp_size + threadIdx.x;
                if (k < nu4) {
                    x_stage[threadIdx.y][i][k] = __ldg(gsrc16 + k);
                }
            }
        }

        [[maybe_unused]] int ymis[y_slots] = { 0 }; // byte offset of each staged run inside its copy
        if constexpr (stage_y_warp) {
            const char *  ysrc   = (const char *) (y + kbw*(qk/QK8_1));
            ymis[0] = (int) ((uintptr_t) ysrc & 15);
            const uint4 * ysrc16 = (const uint4 *) ((uintptr_t) ysrc - ymis[0]);
            const int     nyu4   = (ymis[0] + nblk*(qk/QK8_1)*(int) sizeof(block_q8_1) + 15) / 16;
#pragma unroll
            for (int r = 0; r < y_stage_rounds_warp; ++r) {
                const int k = r*warp_size + threadIdx.x;
                if (k < nyu4) {
                    y_stage[threadIdx.y][k] = __ldg(ysrc16 + k);
                }
            }
            __syncwarp();
        } else if constexpr (stage_y_block) {
            // Every warp is on the same kbw here, so the whole block fetches one copy per column.
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const char *  ysrc   = (const char *) (y + j*stride_col_y + kbw*(qk/QK8_1));
                const int     m      = (int) ((uintptr_t) ysrc & 15);
                const uint4 * ysrc16 = (const uint4 *) ((uintptr_t) ysrc - m);
                const int     nyu4   = (m + nblk*(qk/QK8_1)*(int) sizeof(block_q8_1) + 15) / 16;
                ymis[j] = m;
#pragma unroll
                for (int r = 0; r < y_stage_rounds; ++r) {
                    const int k = r*nwarps*warp_size + tid;
                    if (k < nyu4) {
                        y_stage[j][k] = __ldg(ysrc16 + k);
                    }
                }
            }
            __syncthreads();
        } else {
            __syncwarp();
        }

        const int kbx = kbw + sub;
        if (kbx < blocks_per_row_x) {
            const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                for (int i = 0; i < rows_per_warp; ++i) {
                    const char * xs = (const char *) x_stage[threadIdx.y][i] + mis[i] + sub*blck_size;
                    if constexpr (stage_y) {
                        // Derived with char* arithmetic from the shared array itself: a uintptr_t
                        // round trip loses the shared window and ptxas silently emits generic loads.
                        const int    slot = stage_y_block ? j : int(threadIdx.y);
                        const char * ys = (const char *) y_stage[slot] + ymis[stage_y_block ? j : 0]
                                        + sub*(qk/QK8_1)*(int) sizeof(block_q8_1);
                        tmp[j][i] += vec_dot_q_cuda(xs, (const block_q8_1 *) ys, 0, kqs);
                    } else {
                        tmp[j][i] += vec_dot_q_cuda(
                            xs, &y[j*stride_col_y + kby], 0, kqs);
                    }
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[j][i] += vec_dot_q_cuda(
                                vgate, &y[j*stride_col_y + kby],
                                kbx_offset + (irows[i] - warp_row0)*stride_row_x + kbx, kqs);
                        }
                    }
                }
            }
        }
    }

    if constexpr (split_rows) {
        // Each warp owns its rows outright, so it reduces and writes them itself.
        float * dst_warp = dst + sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + warp_row0;
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_warp; ++i) {
                const float sum = warp_reduce_sum<warp_size>(tmp[j][i]);
                if (threadIdx.x == i && uint32_t(warp_row0 + i) < nrows_x) {
                    dst_warp[j*stride_col_dst + i] = sum;
                }
            }
        }
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu,
                         gate_bias, x_bias, x_scale, gate_scale, tmp_gate, x_scales, gate_scales);
        return;
    }

    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols_dst][rows_per_warp][warp_size];
    [[maybe_unused]] __shared__ float tmp_shared_gate[(has_fusion && (nwarps-1 > 0)) ? nwarps-1 : 1][ncols_dst][rows_per_warp][warp_size];

    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_warp; ++i) {
                tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_shared_gate[threadIdx.y-1][j][i][threadIdx.x] = tmp_gate[j][i];
                    }
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

    dst += sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;

    // sum up partial sums and write back result
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rows_per_warp; ++i) {
#pragma unroll
            for (int l = 0; l < nwarps-1; ++l) {
                tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] += tmp_shared_gate[l][j][i][threadIdx.x];
                    }
                }
            }

            tmp[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[j][i]) : warp_reduce_sum<warp_size>(tmp[j][i]);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[j][i]) : warp_reduce_sum<warp_size>(tmp_gate[j][i]);
                }
            }

            if (threadIdx.x == i && (rows_per_cuda_block == 1 || uint32_t(row0 + i) < nrows_x)) {
                float result = tmp[j][i];
                if constexpr (has_fusion) {
                    if constexpr (type == GGML_TYPE_NVFP4) {
                        result *= x_scales;
                    }
                    result += x_biases[j];
                    if (use_gate) {
                        float gate_value = tmp_gate[j][i];
                        if constexpr (type == GGML_TYPE_NVFP4) {
                            gate_value *= gate_scales;
                        }
                        gate_value += gate_biases[j];
                        switch (active_glu) {
                            case GGML_GLU_OP_SWIGLU:
                                result *= ggml_cuda_op_silu_single(gate_value);
                                break;
                            case GGML_GLU_OP_GEGLU:
                                result *= ggml_cuda_op_gelu_single(gate_value);
                                break;
                            case GGML_GLU_OP_SWIGLU_OAI:
                                result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                                break;
                            case GGML_GLU_OP_SWIGLU_CLAMP:
                                result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                                break;
                            default:
                                result = result * gate_value;
                                break;
                        }
                    }
                }
                dst[j*stride_col_dst + i] = result;
            }
        }
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu, glu_limit, gate_bias, x_bias, x_scale, gate_scale, tmp_gate);
    }
    if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale, x_scales, gate_scales);
    }
}

// Dedicated MoE multi-token kernel.
// Grid: (ceil(nrows_x / c_rows_per_block), nchannels_dst)
// Block: (warp_size, ncols_dst) - each warp handles one token independently.
// No shared memory reduction needed since each warp works alone.
template <ggml_type type, int c_rows_per_block, bool has_fusion>
__launch_bounds__(MMVQ_MAX_BATCH_SIZE*WARP_SIZE, 1)
static __global__ void mul_mat_vec_q_moe_p100(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = (float *) fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    // fuse gate, bias, scales, and glu_op into the up projection
    bool use_gate = false;
    const void  * vgate      = nullptr;
    const float * x_bias     = nullptr;
    const float * gate_bias  = nullptr;
    const float * x_scale    = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op   active_glu = GGML_GLU_OP_SWIGLU;
    float         glu_limit  = 0.0f;

    if constexpr (has_fusion) {
        use_gate   = fusion.gate != nullptr;
        vgate      = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias     = (const float *) fusion.x_bias;
        gate_bias  = (const float *) fusion.gate_bias;
        active_glu = fusion.glu_op;
        glu_limit  = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            x_scale    = (const float *) fusion.x_scale;
            gate_scale = (const float *) fusion.gate_scale;
        }
    }

    mmvq_stage_grid<type>(threadIdx.y*warp_size + threadIdx.x, blockDim.x*blockDim.y);

    const uint32_t token_idx   = threadIdx.y;
    const int      row0        = c_rows_per_block*blockIdx.x;
    const int      blocks_per_row_x = ncols_x / qk;
    constexpr int  blocks_per_iter  = vdr * warp_size / qi;

    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;

    if (token_idx >= ncols_dst) {
        return;
    }

    ggml_cuda_pdl_sync();
    bool zero = false;
    const int32_t id = shared_expert ? 0 : mmvq_expert_id(fusion, ids[channel_dst + token_idx * ids_stride], zero);
    if (id < 0) {
        if (zero && threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
            dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = 0.0f;
        }
        return;
    }
    const uint32_t channel_x = id;
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;
    const int kbx_offset  = channel_x*stride_channel_x + row0*stride_row_x;

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};
    float tmp_gate[c_rows_per_block] = {0.0f};

    for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[i] += vec_dot_q_cuda(vgate, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                }
            }
        }
    }

    ggml_cuda_pdl_lc();

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[i]) : warp_reduce_sum<warp_size>(tmp[i]);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[i]) : warp_reduce_sum<warp_size>(tmp_gate[i]);
            }
        }
    }

    // Write results
    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        float result = tmp[threadIdx.x];
        if constexpr (has_fusion) {
            const uint32_t bias_idx = channel_x*stride_channel_dst + row0 + threadIdx.x;

            if constexpr (type == GGML_TYPE_NVFP4) {
                if (x_scale) {
                    result *= x_scale[channel_x];
                }
            }
            if (x_bias) {
                result += x_bias[bias_idx];
            }
            if (use_gate) {
                float gate_value = tmp_gate[threadIdx.x];
                if constexpr (type == GGML_TYPE_NVFP4) {
                    if (gate_scale) {
                        gate_value *= gate_scale[channel_x];
                    }
                }
                if (gate_bias) {
                    gate_value += gate_bias[bias_idx];
                }
                switch (active_glu) {
                    case GGML_GLU_OP_SWIGLU:
                        result *= ggml_cuda_op_silu_single(gate_value);
                        break;
                    case GGML_GLU_OP_GEGLU:
                        result *= ggml_cuda_op_gelu_single(gate_value);
                        break;
                    case GGML_GLU_OP_SWIGLU_OAI:
                        result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                        break;
                    case GGML_GLU_OP_SWIGLU_CLAMP:
                        result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                        break;
                    default:
                        result = result * gate_value;
                        break;
                }
            }
        }
        dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = result;
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, tmp_gate, vgate, x_bias, gate_bias, active_glu, glu_limit, x_scale, gate_scale);
    } else if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(x_scale, gate_scale);
    }
}

// types for which the n = 1 kernel is also instantiated in its multi-matrix form
static constexpr bool p100_multi_type(const ggml_type type) {
    return type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K;
}

template <ggml_type type>
static void mul_mat_vec_q_p100_launch(const ggml_cuda_mmvq_pascal_args & a, cudaStream_t stream) {
    GGML_ASSERT(a.ncols_x % ggml_blck_size(type) == 0);
    GGML_ASSERT(a.ncols_dst >= 1 && a.ncols_dst <= MMVQ_MAX_BATCH_SIZE);

    const bool has_ids = a.ids != nullptr;

    const uint3 nchannels_y_fd   = has_ids ? init_fastdiv_values(a.nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = has_ids ? make_uint3(0, 0, 0)                : init_fastdiv_values(a.nchannels_dst / a.nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(a.nsamples_dst / a.nsamples_x);

    ggml_cuda_mm_fusion_args_device fusion = a.fusion;
    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
    const int  nchannels  = a.nchannels_dst + (fusion.shared_up != nullptr);

    if (has_ids && a.ncols_dst > 1) {
        constexpr int rows_per_block = 2; // 2 gives best perf based on tuning
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(
            dim3((a.nrows_x + rows_per_block - 1) / rows_per_block, nchannels), dim3(WARP_SIZE, a.ncols_dst), 0, stream);
        const auto launch = [&](auto kernel) {
            ggml_cuda_kernel_launch(kernel, launch_params,
                a.vx, a.vy, a.ids, fusion, a.dst, (uint32_t) a.ncols_x, nchannels_y_fd, (uint32_t) a.nrows_x,
                (uint32_t) a.stride_row_x, (uint32_t) a.stride_col_y, (uint32_t) a.stride_col_dst,
                (uint32_t) a.stride_channel_x, (uint32_t) a.stride_channel_y, (uint32_t) a.stride_channel_dst,
                (uint32_t) a.ncols_dst, (uint32_t) a.ids_stride);
        };
        if (has_fusion) {
            launch(mul_mat_vec_q_moe_p100<type, rows_per_block, true>);
        } else {
            launch(mul_mat_vec_q_moe_p100<type, rows_per_block, false>);
        }
        return;
    }
    GGML_ASSERT((a.ncols_dst == 1 || !has_fusion) && "fusion only supported for ncols_dst=1");

    // A small matrix (the GDN alpha/beta projections are 24 rows per GPU) would get 2 blocks at the 16-rows-per-block
    // multi-column geometry and leave the GPU idle while each walks the whole K alone.
    // Measured per matrix at 5 columns: 24 rows 35 -> 10.7 us; at 512 rows the default wins.
    // Only q6_K is instantiated that way, to keep the library (loaded into VRAM) from growing.
    static const bool small_rows_enabled = [] {
        const char * e = getenv("GGML_CUDA_MMVQ_SMALL_ROWS");
        return !e || atoi(e) != 0;
    }();
    const bool small_rows = type == GGML_TYPE_Q6_K && a.ncols_dst > 1 && small_rows_enabled && a.nrows_x <= 256;

    const int rpb = p100_rows_per_block(type, a.ncols_dst, small_rows);
    uint32_t nblocks = (a.nrows_x + rpb - 1) / rpb;
    for (int m = 0; m < fusion.n_multi; ++m) {
        fusion.multi_blk0[m] = nblocks;
        nblocks += (fusion.multi_rows[m] + rpb - 1) / rpb;
    }

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(
        dim3(nblocks, nchannels, a.nsamples_dst), dim3(WARP_SIZE, p100_nwarps(type, a.ncols_dst)), 0, stream);
    const auto launch = [&](auto kernel) {
        ggml_cuda_kernel_launch(kernel, launch_params,
            a.vx, a.vy, a.ids, fusion, a.dst, (uint32_t) a.ncols_x, nchannels_y_fd, (uint32_t) a.nrows_x,
            (uint32_t) a.stride_row_x, (uint32_t) a.stride_col_y, (uint32_t) a.stride_col_dst,
            channel_ratio_fd, (uint32_t) a.stride_channel_x, (uint32_t) a.stride_channel_y, (uint32_t) a.stride_channel_dst,
            sample_ratio_fd, (uint32_t) a.stride_sample_x, (uint32_t) a.stride_sample_y, (uint32_t) a.stride_sample_dst, (uint32_t) a.ids_stride);
    };

    const auto launch_n = [&](auto ncols_tag) {
        constexpr int n = decltype(ncols_tag)::value;
        if constexpr (type == GGML_TYPE_Q6_K) {
            if (small_rows) {
                launch(mul_mat_vec_q_p100<type, n, false, true, false, false>);
                return;
            }
        }
        launch(mul_mat_vec_q_p100<type, n, false, false, false, false>);
    };

    switch (a.ncols_dst) {
        case 1:
            if (fusion.n_multi > 0) {
                GGML_ASSERT(!has_ids && !has_fusion);
                if constexpr (p100_multi_type(type)) {
                    launch(mul_mat_vec_q_p100<type, 1, false, false, true, false>);
                } else {
                    GGML_ABORT("multi-matrix mat-vec not instantiated for this type");
                }
            } else if (has_ids) {
                if (has_fusion) {
                    launch(mul_mat_vec_q_p100<type, 1, true, false, false, true>);
                } else {
                    launch(mul_mat_vec_q_p100<type, 1, false, false, false, true>);
                }
            } else if (has_fusion) {
                launch(mul_mat_vec_q_p100<type, 1, true, false, false, false>);
            } else {
                launch(mul_mat_vec_q_p100<type, 1, false, false, false, false>);
            }
            break;
        case 2: launch_n(std::integral_constant<int, 2>{}); break;
        case 3: launch_n(std::integral_constant<int, 3>{}); break;
        case 4: launch_n(std::integral_constant<int, 4>{}); break;
        case 5: launch_n(std::integral_constant<int, 5>{}); break;
        case 6: launch_n(std::integral_constant<int, 6>{}); break;
        case 7: launch_n(std::integral_constant<int, 7>{}); break;
        case 8: launch_n(std::integral_constant<int, 8>{}); break;
        default: GGML_ABORT("fatal error");
    }
}

template <typename F>
static bool p100_switch_type(const ggml_type type, const F & f) {
    switch (type) {
        case GGML_TYPE_Q1_0:    f(std::integral_constant<ggml_type, GGML_TYPE_Q1_0>{}); return true;
        case GGML_TYPE_Q2_0:    f(std::integral_constant<ggml_type, GGML_TYPE_Q2_0>{}); return true;
        case GGML_TYPE_Q4_0:    f(std::integral_constant<ggml_type, GGML_TYPE_Q4_0>{}); return true;
        case GGML_TYPE_Q4_1:    f(std::integral_constant<ggml_type, GGML_TYPE_Q4_1>{}); return true;
        case GGML_TYPE_Q5_0:    f(std::integral_constant<ggml_type, GGML_TYPE_Q5_0>{}); return true;
        case GGML_TYPE_Q5_1:    f(std::integral_constant<ggml_type, GGML_TYPE_Q5_1>{}); return true;
        case GGML_TYPE_Q8_0:    f(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{}); return true;
        case GGML_TYPE_MXFP4:   f(std::integral_constant<ggml_type, GGML_TYPE_MXFP4>{}); return true;
        case GGML_TYPE_NVFP4:   f(std::integral_constant<ggml_type, GGML_TYPE_NVFP4>{}); return true;
        case GGML_TYPE_Q2_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q2_K>{}); return true;
        case GGML_TYPE_Q3_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q3_K>{}); return true;
        case GGML_TYPE_Q4_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{}); return true;
        case GGML_TYPE_Q5_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{}); return true;
        case GGML_TYPE_Q6_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{}); return true;
        case GGML_TYPE_IQ2_XXS: f(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XXS>{}); return true;
        case GGML_TYPE_IQ2_XS:  f(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XS>{}); return true;
        case GGML_TYPE_IQ2_S:   f(std::integral_constant<ggml_type, GGML_TYPE_IQ2_S>{}); return true;
        case GGML_TYPE_IQ3_XXS: f(std::integral_constant<ggml_type, GGML_TYPE_IQ3_XXS>{}); return true;
        case GGML_TYPE_IQ1_S:   f(std::integral_constant<ggml_type, GGML_TYPE_IQ1_S>{}); return true;
        case GGML_TYPE_IQ1_M:   f(std::integral_constant<ggml_type, GGML_TYPE_IQ1_M>{}); return true;
        case GGML_TYPE_IQ4_NL:  f(std::integral_constant<ggml_type, GGML_TYPE_IQ4_NL>{}); return true;
        case GGML_TYPE_IQ4_XS:  f(std::integral_constant<ggml_type, GGML_TYPE_IQ4_XS>{}); return true;
        case GGML_TYPE_IQ3_S:   f(std::integral_constant<ggml_type, GGML_TYPE_IQ3_S>{}); return true;
        default: return false; // the generic MMVQ kernels run
    }
}

bool ggml_cuda_mmvq_pascal(const ggml_type type, const ggml_cuda_mmvq_pascal_args & args, cudaStream_t stream) {
    return p100_switch_type(type, [&](auto type_tag) {
        mul_mat_vec_q_p100_launch<decltype(type_tag)::value>(args, stream);
    });
}

bool ggml_cuda_mmvq_pascal_multi_type(const ggml_type type) {
    return p100_multi_type(type);
}

#endif // GGML_CUDA_MMVQ_PASCAL
