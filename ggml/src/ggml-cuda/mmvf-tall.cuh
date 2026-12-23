#pragma once

#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-float.cuh"
#include "common-math.cuh"

// Pascal only: F16/BF16 src0 with many rows and few columns (-sm tensor splits the 320-wide hyper-connection up
// projection into 80 x 10240 per card), times a few src1 columns. MMVF gives each such row a whole thread block.
bool ggml_cuda_should_use_mmvf_tall(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);

void ggml_cuda_mul_mat_vec_tall(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
