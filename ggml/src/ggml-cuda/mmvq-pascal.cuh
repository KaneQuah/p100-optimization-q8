#pragma once

#include "mm.cuh"

// Builds for sm_60 only (Tesla P100) run their own MMVQ kernels for F32 results. The generic ones read the weights with several
// unaligned loads per block, these stage weights and activation through shared memory, with a launch geometry tuned on the P100.
// __CUDA_ARCH_LIST__ is visible to the host and the device pass, which must agree on the geometry.
#if defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ == 600
#define GGML_CUDA_MMVQ_PASCAL

// the arguments of mul_mat_vec_q_switch_type in mmvq.cu
struct ggml_cuda_mmvq_pascal_args {
    const void *    vx;
    const void *    vy;
    const int32_t * ids;
    ggml_cuda_mm_fusion_args_device fusion;
    float *         dst;
    int ncols_x, nrows_x, ncols_dst;
    int stride_row_x, stride_col_y, stride_col_dst;
    int nchannels_x, nchannels_y, nchannels_dst;
    int stride_channel_x, stride_channel_y, stride_channel_dst;
    int nsamples_x, nsamples_dst;
    int stride_sample_x, stride_sample_y, stride_sample_dst;
    int ids_stride;
};

// returns false, without a launch, for weight types that it has no kernel for
bool ggml_cuda_mmvq_pascal(ggml_type type, const ggml_cuda_mmvq_pascal_args & args, cudaStream_t stream);

// whether up to 4 single-token mat-vecs on one activation can run in one launch (n_multi in the fusion args)
bool ggml_cuda_mmvq_pascal_multi_type(ggml_type type);
#endif
