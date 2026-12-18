#include <kernel/fused_qkgemv_masked_attention_avgemv_llama2_decode.h>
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
__global__ void fused_qkgemv_masked_attention_avgemv_llama2_decode_kernel(const unsigned int batch_size,
                                                                          const unsigned int kv_head_num,
                                                                          const unsigned int q_heads_per_kv_head,
                                                                          const unsigned int kv_cache_len,
                                                                          const unsigned char *__restrict__ is_done,
                                                                          const unsigned int *__restrict__ kv_lens,
                                                                          const T *__restrict__ q,
                                                                          const T *__restrict__ k,
                                                                          const T *__restrict__ v,
                                                                          T *__restrict__ qkv)
{
    constexpr unsigned int VEC4_SIZE = 4;
    using VEC4 = typename VecN<T, VEC4_SIZE>;
    constexpr unsigned int H_D = WARP_SIZE;                  // 32
    constexpr unsigned int HEAD_DIM = WARP_SIZE * VEC4_SIZE; // 128

    const T inv_sqrt_head_dim = static_cast<T>(1.f / sqrtf(float(HEAD_DIM)));

    const unsigned int q_head_num = kv_head_num * q_heads_per_kv_head;
    const unsigned int flat_q_head_num = batch_size * q_head_num;

    const VEC4 *vec_q = reinterpret_cast<const VEC4 *>(q); // (batch_size, q_head_num, 1, head_dim)
    const VEC4 *vec_k = reinterpret_cast<const VEC4 *>(k); // (batch_size, kv_head_num, kv_cache_len, head_dim)
    const VEC4 *vec_v = reinterpret_cast<const VEC4 *>(v); // (batch_size, kv_head_num, kv_cache_len, head_dim)
    VEC4 *vec_qkv = reinterpret_cast<VEC4 *>(qkv);         // (batch_size, q_head_num, 1, head_dim)

    const unsigned int lane_id = threadIdx.x;
    const unsigned int warp_id = threadIdx.y;

    const unsigned int flat_q_head_id_stride = gridDim.x;

    extern __shared__ char shared_mem[];
    VEC4 *vec_acc_base = reinterpret_cast<VEC4 *>(shared_mem);
    VEC4 *vec_acc = vec_acc_base + warp_id * H_D;
    float *warp_running_max = reinterpret_cast<float *>(vec_acc_base + blockDim.y * H_D);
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
        const unsigned int q_head_offset = flat_q_head_id * H_D;

        VEC4 scaled_q = vec_q[q_head_offset + lane_id] * inv_sqrt_head_dim;

        float running_max = -FLT_MAX;
        float running_sum = 1.f;
        VEC4 acc{};

        unsigned int kv_id = warp_id;
        unsigned int kv_offset = (kv_head_offset + kv_id) * H_D;
        VEC4 k_next;
        VEC4 v_next;
        if (kv_id < kv_len)
        {
            k_next = vec_k[kv_offset + lane_id];
            v_next = vec_v[kv_offset + lane_id];
        }
        while (kv_id < kv_len)
        {
            const VEC4 k_cur = k_next;
            const VEC4 v_cur = v_next;
            if (kv_id + WARPS_PER_BLOCK < kv_len)
            {
                kv_offset += WARPS_PER_BLOCK * H_D;
                k_next = vec_k[kv_offset + lane_id];
                v_next = vec_v[kv_offset + lane_id];
            }

            float score = float(scaled_q.dot(k_cur));
            score = shuffle_warp_reduce<WARP_SIZE, float, AddOp, true>(score);

            T alpha;
            T beta;
            merge_softmax_states(running_max, score, running_sum, 1.f, running_max, running_sum, alpha, beta);

            acc = acc * alpha + v_cur * beta;

            kv_id += WARPS_PER_BLOCK;
        }

        vec_acc[lane_id] = acc;
        if (0 == lane_id)
        {
            warp_running_max[warp_id] = running_max;
            warp_running_sum[warp_id] = running_sum;
        }
        __syncthreads();

#pragma unroll
        for (unsigned int warp_id_stride = WARPS_PER_BLOCK / 2; warp_id_stride > 0; warp_id_stride >>= 1)
        {
            if (warp_id < warp_id_stride)
            {
                VEC4 self_element = vec_acc[lane_id];
                VEC4 peer_element = vec_acc[warp_id_stride * H_D + lane_id];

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

                vec_acc[lane_id] = self_element * alpha + peer_element * beta;

                if (0 == lane_id)
                {
                    warp_running_max[warp_id] = merged_running_max;
                    warp_running_sum[warp_id] = merged_running_sum;
                }
            }
            __syncthreads();
        }

        if (0 == warp_id)
            vec_qkv[q_head_offset + lane_id] = vec_acc_base[lane_id];

        flat_q_head_id += flat_q_head_id_stride;
    }
}

template <typename T>
void launch_fused_qkgemv_masked_attention_avgemv_llama2_decode(const Tensor<unsigned char> &is_done,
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
    assert(head_dim == 128 && "Head dim should be 128");
    assert(head_dim == k.shape()[3] && "Head dim of k do not match");
    assert(head_dim == v.shape()[3] && "Head dim of v do not match");
    assert(head_dim == qkv.shape()[3] && "Head dim of qkv do not match");

    const unsigned int q_heads_per_kv_head = q_head_num / kv_head_num;

    const dim3 threads_per_block{WARP_SIZE, WARPS_PER_BLOCK};
    const dim3 n_threads{std::min(NUM_BLOCKS_X, batch_size * q_head_num) * threads_per_block.x, threads_per_block.y};
    const unsigned int shared_mem_bytes = WARPS_PER_BLOCK * head_dim * sizeof(T) + WARPS_PER_BLOCK * 2 * sizeof(float);
    CUDA_LAUNCH_SHAREDMEM(fused_qkgemv_masked_attention_avgemv_llama2_decode_kernel, n_threads, threads_per_block, shared_mem_bytes)(batch_size,
                                                                                                                                     kv_head_num,
                                                                                                                                     q_heads_per_kv_head,
                                                                                                                                     kv_cache_len,
                                                                                                                                     is_done.data(),
                                                                                                                                     kv_lens.data(),
                                                                                                                                     q.data(),
                                                                                                                                     k.data(),
                                                                                                                                     v.data(),
                                                                                                                                     qkv.data());
    CUDA_KERNEL_LAUNCH_CHECK();
}

template void launch_fused_qkgemv_masked_attention_avgemv_llama2_decode<float>(const Tensor<unsigned char> &is_done,
                                                                               const Tensor<unsigned int> &kv_lens,
                                                                               const Tensor<float> &q,
                                                                               const Tensor<float> &k,
                                                                               const Tensor<float> &v,
                                                                               Tensor<float> &qkv);

template void launch_fused_qkgemv_masked_attention_avgemv_llama2_decode<half>(const Tensor<unsigned char> &is_done,
                                                                              const Tensor<unsigned int> &kv_lens,
                                                                              const Tensor<half> &q,
                                                                              const Tensor<half> &k,
                                                                              const Tensor<half> &v,
                                                                              Tensor<half> &qkv);
