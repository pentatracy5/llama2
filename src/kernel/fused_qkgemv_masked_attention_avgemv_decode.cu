#include <kernel/fused_qkgemv_masked_attention_avgemv_decode.h>
#include <kernel/reduction.cuh>
#include <core/Tensor.cuh>
#include <common/types.h>
#include <common/macro.h>
#include <common/config.h>
#include <cmath>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

template <typename T>
__device__ __forceinline__ void merge_softmax_states(const float running_max_a,
                                                     const float running_max_b,
                                                     const float running_sum_a,
                                                     const float running_sum_b,
                                                     float &merged_running_max,
                                                     float &merged_running_sum,
                                                     T &weight_a,
                                                     T &weight_b)
{
    merged_running_max = max(running_max_a, running_max_b);
    const float w_a = running_sum_a * __expf(running_max_a - merged_running_max);
    const float w_b = running_sum_b * __expf(running_max_b - merged_running_max);
    merged_running_sum = w_a + w_b;
    weight_a = static_cast<T>(w_a / merged_running_sum);
    weight_b = static_cast<T>(1) - weight_a;
}

template <typename T>
__global__ void fused_qkgemv_masked_attention_avgemv_decode_kernel(const unsigned int batch_size,
                                                                   const unsigned int kv_head_num,
                                                                   const unsigned int q_heads_per_kv_head,
                                                                   const unsigned int kv_cache_len,
                                                                   const unsigned int head_dim,
                                                                   const unsigned char *__restrict__ is_done,
                                                                   const unsigned int *__restrict__ kv_lens,
                                                                   const T *__restrict__ q,
                                                                   const T *__restrict__ k,
                                                                   const T *__restrict__ v,
                                                                   T *__restrict__ qkv)
{
    using VECTYPE = typename Vec<T, CUDA_VEC_LS_BYTE_SIZE>;
    constexpr unsigned int vlen = VECTYPE::vec_len;

    const unsigned int vec_head_dim = head_dim / vlen;
    const unsigned int q_head_num = kv_head_num * q_heads_per_kv_head;
    const unsigned int flat_q_head_num = batch_size * q_head_num;

    const T inv_sqrt_head_dim = static_cast<T>(1.f / sqrtf(float(head_dim)));

    const VECTYPE *vec_q = reinterpret_cast<const VECTYPE *>(q); // (batch_size, q_head_num, 1, head_dim)
    const VECTYPE *vec_k = reinterpret_cast<const VECTYPE *>(k); // (batch_size, kv_head_num, kv_cache_len, head_dim)
    const VECTYPE *vec_v = reinterpret_cast<const VECTYPE *>(v); // (batch_size, kv_head_num, kv_cache_len, head_dim)
    VECTYPE *vec_qkv = reinterpret_cast<VECTYPE *>(qkv);         // (batch_size, q_head_num, 1, head_dim)

    const unsigned int lane_id = threadIdx.x;
    const unsigned int warp_id = threadIdx.y;
    const unsigned int tid = warp_id * WARP_SIZE + lane_id;

    const unsigned int flat_q_head_id_stride = gridDim.x;

    extern __shared__ char shared_mem[];
    VECTYPE *vec_scaled_q = reinterpret_cast<VECTYPE *>(shared_mem);
    VECTYPE *vec_acc_base = vec_scaled_q + vec_head_dim;
    VECTYPE *vec_acc = vec_acc_base + warp_id * vec_head_dim;
    float *warp_running_max = reinterpret_cast<float *>(vec_acc_base + blockDim.y * vec_head_dim);
    float *warp_running_sum = warp_running_max + blockDim.y;

    unsigned int flat_q_head_id = blockIdx.x;
    while (flat_q_head_id < flat_q_head_num)
    {
        const unsigned int seq_id = flat_q_head_id / q_head_num;
        const bool done = is_done[seq_id];
        if (done)
        {
            flat_q_head_id += flat_q_head_id_stride;
            continue;
        }
        const unsigned int kv_len = min(kv_lens[seq_id], kv_cache_len);
        const unsigned int kv_head_offset = flat_q_head_id / q_heads_per_kv_head * kv_cache_len;
        const unsigned int q_head_offset = flat_q_head_id * vec_head_dim;

        // load scaled q from global memory to shared memory
        for (unsigned int i = tid; i < vec_head_dim; i += THREADS_PER_BLOCK)
            vec_scaled_q[i] = vec_q[q_head_offset + i] * inv_sqrt_head_dim;
        __syncthreads();

        // init running max, running sum, acc
        float running_max = -FLT_MAX;
        float running_sum = 1.f;
        for (unsigned int i = lane_id; i < vec_head_dim; i += WARP_SIZE)
            vec_acc[i] = VECTYPE{};

        // each warp accumulates the softmax-weighted average of v over its kv token subset
        // (kv_id = warp_id + n * WARPS_PER_BLOCK) into its own shared acc
        unsigned int kv_id = warp_id;
        while (kv_id < kv_len)
        {
            const unsigned int kv_offset = (kv_head_offset + kv_id) * vec_head_dim;

            float score = 0.f;
            for (unsigned int i = lane_id; i < vec_head_dim; i += WARP_SIZE)
            {
                VECTYPE q_element = vec_scaled_q[i];
                VECTYPE k_element = vec_k[kv_offset + i];
                score += float(q_element.dot(k_element));
            }
            score = shuffle_warp_reduce<WARP_SIZE, float, AddOp, true>(score);

            T alpha;
            T beta;
            merge_softmax_states(running_max, score, running_sum, 1.f, running_max, running_sum, alpha, beta);

            for (unsigned int i = lane_id; i < vec_head_dim; i += WARP_SIZE)
            {
                VECTYPE acc_element = vec_acc[i];
                VECTYPE v_element = vec_v[kv_offset + i];
                vec_acc[i] = acc_element * alpha + v_element * beta;
            }

            kv_id += WARPS_PER_BLOCK;
        }
        if (0 == lane_id)
        {
            warp_running_max[warp_id] = running_max;
            warp_running_sum[warp_id] = running_sum;
        }
        __syncthreads();

        // tree-merge all warps' partial (running_max, running_sum, acc) into warp 0's acc
#pragma unroll
        for (unsigned int warp_id_stride = WARPS_PER_BLOCK / 2; warp_id_stride > 0; warp_id_stride >>= 1)
        {
            if (warp_id < warp_id_stride)
            {
                float merged_running_max;
                float merged_running_sum;
                T alpha;
                T beta;
                merge_softmax_states(warp_running_max[warp_id],
                                     warp_running_max[warp_id + warp_id_stride],
                                     warp_running_sum[warp_id],
                                     warp_running_sum[warp_id + warp_id_stride],
                                     merged_running_max,
                                     merged_running_sum,
                                     alpha,
                                     beta);

                const VECTYPE *peer_acc = vec_acc + warp_id_stride * vec_head_dim;
                for (unsigned int i = lane_id; i < vec_head_dim; i += WARP_SIZE)
                {
                    VECTYPE self_element = vec_acc[i];
                    VECTYPE peer_element = peer_acc[i];
                    vec_acc[i] = self_element * alpha + peer_element * beta;
                }

                if (0 == lane_id)
                {
                    warp_running_max[warp_id] = merged_running_max;
                    warp_running_sum[warp_id] = merged_running_sum;
                }
            }
            __syncthreads();
        }

        // store qkv from shared memory to global memory
        for (unsigned int i = tid; i < vec_head_dim; i += THREADS_PER_BLOCK)
            vec_qkv[q_head_offset + i] = vec_acc_base[i];

        // next q head
        flat_q_head_id += flat_q_head_id_stride;
    }
}

template <typename T>
void launch_fused_qkgemv_masked_attention_avgemv_decode(const Tensor<unsigned char> &is_done,
                                                        const Tensor<unsigned int> &kv_lens,
                                                        const Tensor<T> &q,
                                                        const Tensor<T> &k,
                                                        const Tensor<T> &v,
                                                        Tensor<T> &qkv)
{
    const unsigned int batch_size = is_done.shape()[0];
    assert(batch_size == kv_lens.shape()[0] && "Incorrect kv_lens size");
    assert(batch_size == q.shape()[0] && "Batch size of q do not match");
    assert(batch_size == k.shape()[0] && "Batch size of k do not match");
    assert(batch_size == v.shape()[0] && "Batch size of v do not match");
    assert(batch_size == qkv.shape()[0] && "Batch size of qkv do not match");

    const unsigned int q_head_num = q.shape()[1];
    assert(q_head_num == qkv.shape()[1] && "Head num of qkv do not match");
    const unsigned int kv_head_num = k.shape()[1];
    assert(kv_head_num == v.shape()[1] && "Head num of v do not match");
    assert(q_head_num % kv_head_num == 0 && "q_head_num is not divisible by kv_head_num");

    const unsigned int kv_cache_len = k.shape()[2];
    assert(kv_cache_len == v.shape()[2] && "KV cache len of v do not match");
    assert(1 == q.shape()[2] && "Incorrect q lens");
    assert(1 == qkv.shape()[2] && "Incorrect qkv lens");

    const unsigned int head_dim = q.shape()[3];
    assert(head_dim == k.shape()[3] && "Head dim of k do not match");
    assert(head_dim == v.shape()[3] && "Head dim of v do not match");
    assert(head_dim == qkv.shape()[3] && "Head dim of qkv do not match");

    const unsigned int q_heads_per_kv_head = q_head_num / kv_head_num;
    constexpr unsigned int vlen = Vec<T, CUDA_VEC_LS_BYTE_SIZE>::vec_len;
    assert(head_dim % vlen == 0 && "Head dim must be divisible by vector length");

    const dim3 threads_per_block{WARP_SIZE, WARPS_PER_BLOCK};
    const dim3 n_threads{std::min(NUM_BLOCKS_X, batch_size * q_head_num) * threads_per_block.x, threads_per_block.y};
    const unsigned int shared_mem_bytes = (1 + WARPS_PER_BLOCK) * head_dim * sizeof(T) + WARPS_PER_BLOCK * 2 * sizeof(float);
    CUDA_LAUNCH_SHAREDMEM(fused_qkgemv_masked_attention_avgemv_decode_kernel, n_threads, threads_per_block, shared_mem_bytes)(batch_size,
                                                                                                                              kv_head_num,
                                                                                                                              q_heads_per_kv_head,
                                                                                                                              kv_cache_len,
                                                                                                                              head_dim,
                                                                                                                              is_done.data(),
                                                                                                                              kv_lens.data(),
                                                                                                                              q.data(),
                                                                                                                              k.data(),
                                                                                                                              v.data(),
                                                                                                                              qkv.data());
    CUDA_KERNEL_LAUNCH_CHECK();
}

template void launch_fused_qkgemv_masked_attention_avgemv_decode<float>(const Tensor<unsigned char> &is_done,
                                                                        const Tensor<unsigned int> &kv_lens,
                                                                        const Tensor<float> &q,
                                                                        const Tensor<float> &k,
                                                                        const Tensor<float> &v,
                                                                        Tensor<float> &qkv);

template void launch_fused_qkgemv_masked_attention_avgemv_decode<half>(const Tensor<unsigned char> &is_done,
                                                                       const Tensor<unsigned int> &kv_lens,
                                                                       const Tensor<half> &q,
                                                                       const Tensor<half> &k,
                                                                       const Tensor<half> &v,
                                                                       Tensor<half> &qkv);
