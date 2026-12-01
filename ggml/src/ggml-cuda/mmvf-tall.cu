#include "mmvf-tall.cuh"
#include "convert.cuh"

#define MMVF_TALL_MAX_K     512  // src0 row length; the src1 chunk of K x 8 floats lives in shared memory
#define MMVF_TALL_MIN_ROWS 2048
#define MMVF_TALL_MAX_BATCH  32

static __device__ __forceinline__ float2 mmvf_tall_pair(const half2 x)        { return __half22float2(x); }
static __device__ __forceinline__ float2 mmvf_tall_pair(const nv_bfloat162 x) { return ggml_cuda_cast<float2>(x); }

// one thread per dst row: it walks its src0 row in 16-byte loads and keeps NC dst columns in registers
template <typename T, typename T2, int NC>
static __global__ void mul_mat_vec_tall(
        const T * x, const float * y, float * dst, const int nrows, const int K, const int64_t s01,
        const int ncols, const int64_t s11, const int64_t s1) {
    ggml_cuda_pdl_sync();
    extern __shared__ float data_tall[];  // [K][NC]
    const int j0 = blockIdx.y * NC;
    for (int i = threadIdx.x; i < K * NC; i += blockDim.x) {
        const int j = j0 + i % NC;
        data_tall[i] = j < ncols ? y[j * s11 + i / NC] : 0.0f;
    }
    __syncthreads();

    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= nrows) {
        return;
    }
    const T * x_row = x + row * s01;
    float acc[NC] = { 0.0f };
    for (int k = 0; k < K; k += 8) {
        union { uint4 u; T2 h[4]; } v;
        v.u = *reinterpret_cast<const uint4 *>(x_row + k);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 w = mmvf_tall_pair(v.h[p]);
            const float * a = data_tall + (k + 2*p) * NC;
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                acc[j] += w.x * a[j] + w.y * a[NC + j];
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        if (j0 + j < ncols) {
            dst[(j0 + j) * s1 + row] = acc[j];
        }
    }
}

bool ggml_cuda_should_use_mmvf_tall(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) {
    static const bool enabled = getenv("GGML_CUDA_MMVF_TALL") == nullptr || atoi(getenv("GGML_CUDA_MMVF_TALL")) != 0;
    if (!enabled || cc < GGML_CUDA_CC_PASCAL || cc >= GGML_CUDA_CC_VOLTA) {
        return false;
    }
    if (src0->type != GGML_TYPE_BF16 && src0->type != GGML_TYPE_F16) {
        return false;
    }
    const int64_t K = src0->ne[0];
    return K <= MMVF_TALL_MAX_K && K % 8 == 0 && src0->ne[1] >= MMVF_TALL_MIN_ROWS && src1->ne[1] <= MMVF_TALL_MAX_BATCH &&
        src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        src0->nb[0] == ggml_type_size(src0->type) && src1->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float) &&
        src0->nb[1] % 16 == 0 && (uintptr_t) src0->data % 16 == 0;
}

template <typename T, typename T2>
static void mul_mat_vec_tall_launch(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, cudaStream_t stream) {
    const int K     = src0->ne[0];
    const int nrows = src0->ne[1];
    const int ncols = src1->ne[1];
    const int NC    = ncols == 1 ? 1 : 8;
    constexpr int block_size = 256;
    const dim3 block_nums((nrows + block_size - 1) / block_size, (ncols + NC - 1) / NC, 1);
    const ggml_cuda_kernel_launch_params params = { block_nums, dim3(block_size, 1, 1), size_t(K) * NC * sizeof(float), stream };
    ggml_cuda_kernel_launch(ncols == 1 ? mul_mat_vec_tall<T, T2, 1> : mul_mat_vec_tall<T, T2, 8>, params,
        (const T *) src0->data, (const float *) src1->data, (float *) dst->data, nrows, K,
        (int64_t) (src0->nb[1] / sizeof(T)), ncols, (int64_t) (src1->nb[1] / sizeof(float)), (int64_t) (dst->nb[1] / sizeof(float)));
}

void ggml_cuda_mul_mat_vec_tall(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    if (src0->type == GGML_TYPE_BF16) {
        mul_mat_vec_tall_launch<nv_bfloat16, nv_bfloat162>(src0, src1, dst, ctx.stream());
    } else {
        mul_mat_vec_tall_launch<half, half2>(src0, src1, dst, ctx.stream());
    }
}
