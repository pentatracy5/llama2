#include <kernel/fused_rope_kvcache_qkgemv_masked_attention_avgemv_llama2_decode.h>
#include <kernel/reduction.cuh>
#include <kernel/rope.cuh>
#include <kernel/softmax.cuh>
#include <core/Tensor.cuh>
#include <common/types.h>
#include <common/macro.h>
#include <common/config.h>
#include <cmath>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

template <typename T>
__global__ void fused_rope_kvcache_qkgemv_masked_attention_avgemv_llama2_decode_kernel(const unsigned int batch_size,
                                                                                       const unsigned int kv_head_num,
                                                                                       const unsigned int q_heads_per_kv_head,
                                                                                       const unsigned int kv_cache_len,
                                                                                       const unsigned char *__restrict__ is_done,
                                                                                       const unsigned int *__restrict__ kv_lens,
                                                                                       const T *__restrict__ input,
                                                                                       T *__restrict__ k_cache,
                                                                                       T *__restrict__ v_cache,
                                                                                       T *__restrict__ qkv)
{
    constexpr unsigned int VEC4_SIZE = 4;
    using VEC4 = typename VecN<T, VEC4_SIZE>;
    constexpr unsigned int HEAD_DIM = WARP_SIZE * VEC4_SIZE; // 128
    constexpr unsigned int H_D = WARP_SIZE;                  // 32
    constexpr unsigned int LANE_GROUP_SIZE = WARP_SIZE / 2;  // 16
    if (H_D != blockDim.x)
        return;

    const unsigned int q_head_num = kv_head_num * q_heads_per_kv_head;
    const unsigned int total_head_num = q_head_num + 2 * kv_head_num;
    const unsigned int flat_q_head_num = batch_size * q_head_num;

    const T inv_sqrt_head_dim = static_cast<T>(1.f / sqrtf(float(HEAD_DIM)));

    const VEC4 *vec_input = reinterpret_cast<const VEC4 *>(input);
    VEC4 *vec_k = reinterpret_cast<VEC4 *>(k_cache);
    VEC4 *vec_v = reinterpret_cast<VEC4 *>(v_cache);
    VEC4 *vec_qkv = reinterpret_cast<VEC4 *>(qkv);

    const unsigned int lane_id = threadIdx.x;
    const unsigned int lane_group_id = lane_id / LANE_GROUP_SIZE;                    // 0 or 1
    const unsigned int lane_id_in_group = lane_id - lane_group_id * LANE_GROUP_SIZE; // 0 - 15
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

        const unsigned int kv_len = kv_lens[seq_id];
        const unsigned int history_len = kv_len - 1;

        const unsigned int q_head_id = flat_q_head_id % q_head_num;
        const unsigned int kv_head_id = q_head_id / q_heads_per_kv_head;
        const unsigned int q_head_id_in_kv_head = q_head_id % q_heads_per_kv_head;

        const unsigned int q_head_offset = (seq_id * total_head_num + q_head_id) * H_D;
        const unsigned int k_head_offset = (seq_id * total_head_num + q_head_num + kv_head_id) * H_D;
        const unsigned int v_head_offset = (seq_id * total_head_num + q_head_num + kv_head_num + kv_head_id) * H_D;
        const unsigned int kv_cache_head_offset = flat_q_head_id / q_heads_per_kv_head * kv_cache_len;
        const unsigned int qkv_head_offset = flat_q_head_id * H_D;

        VEC4 scaled_q = vec_input[q_head_offset + lane_id];
        head_dim_128_warp_shuffle_rope<T>(lane_group_id, lane_id_in_group, history_len, HEAD_DIM, kv_len, scaled_q);
        scaled_q *= inv_sqrt_head_dim;

        float score = 0.f;
        float running_max = -FLT_MAX;
        float running_sum = 1.f;
        T alpha;
        T beta;
        VEC4 acc{};
        VEC4 k_next;
        VEC4 v_next;
        if (0 == warp_id)
        {
            k_next = vec_input[k_head_offset + lane_id];
            head_dim_128_warp_shuffle_rope<T>(lane_group_id, lane_id_in_group, history_len, HEAD_DIM, kv_len, k_next);
            if (0 == q_head_id_in_kv_head)
                vec_k[(kv_cache_head_offset + history_len) * H_D + lane_id] = k_next;

            score = float(scaled_q.dot(k_next));
            score = shuffle_warp_reduce<WARP_SIZE, float, AddOp, true>(score);

            merge_softmax_states(running_max, score, running_sum, 1.f, running_max, running_sum, alpha, beta);

            v_next = vec_input[v_head_offset + lane_id];
            acc = v_next * beta;
            if (0 == q_head_id_in_kv_head)
                vec_v[(kv_cache_head_offset + history_len) * H_D + lane_id] = v_next;
        }

        unsigned int kv_id = warp_id;
        unsigned int kv_offset = (kv_cache_head_offset + kv_id) * H_D;
        if (kv_id < history_len)
        {
            k_next = vec_k[kv_offset + lane_id];
            v_next = vec_v[kv_offset + lane_id];
        }
        while (kv_id < history_len)
        {
            const VEC4 k_cur = k_next;
            const VEC4 v_cur = v_next;
            if (kv_id + WARPS_PER_BLOCK < history_len)
            {
                kv_offset += WARPS_PER_BLOCK * H_D;
                k_next = vec_k[kv_offset + lane_id];
                v_next = vec_v[kv_offset + lane_id];
            }

            score = float(scaled_q.dot(k_cur));
            score = shuffle_warp_reduce<WARP_SIZE, float, AddOp, true>(score);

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

                merge_softmax_states(warp_running_max[warp_id],
                                     warp_running_max[warp_id + warp_id_stride],
                                     warp_running_sum[warp_id],
                                     warp_running_sum[warp_id + warp_id_stride],
                                     running_max,
                                     running_sum,
                                     alpha,
                                     beta);

                vec_acc[lane_id] = self_element * alpha + peer_element * beta;

                __syncwarp();
                if (0 == lane_id)
                {
                    warp_running_max[warp_id] = running_max;
                    warp_running_sum[warp_id] = running_sum;
                }
            }
            __syncthreads();
        }

        if (0 == warp_id)
        {
            const T inv_running_sum = static_cast<T>(1.f / warp_running_sum[0]);
            vec_qkv[qkv_head_offset + lane_id] = vec_acc_base[lane_id] * inv_running_sum;
        }

        flat_q_head_id += flat_q_head_id_stride;
    }
}

template <typename T>
void launch_fused_rope_kvcache_qkgemv_masked_attention_avgemv_llama2_decode(const Tensor<unsigned char> &is_done,
                                                                            const Tensor<unsigned int> &kv_lens,
                                                                            const Tensor<T> &input,
                                                                            Tensor<T> &k_cache,
                                                                            Tensor<T> &v_cache,
                                                                            Tensor<T> &qkv)
{
    const unsigned int batch_size = is_done.shape()[0];
    assert(batch_size == kv_lens.shape()[0] && "Incorrect kv_lens size");
    assert(batch_size == input.shape()[0] && "Batch size of input do not match");
    assert(batch_size == k_cache.shape()[0] && "Batch size of k_cache do not match");
    assert(batch_size == v_cache.shape()[0] && "Batch size of v_cache do not match");
    assert(batch_size == qkv.shape()[0] && "Batch size of qkv do not match");

    const unsigned int head_dim = qkv.shape()[3];
    assert(head_dim == 128 && "Head dim should be 128");
    assert(head_dim == k_cache.shape()[3] && "Head dim of k_cache do not match");
    assert(head_dim == v_cache.shape()[3] && "Head dim of v_cache do not match");

    const unsigned int embed_dim = input.shape()[1];
    assert(embed_dim % head_dim == 0 && "Embed dim must be divisible by head dim");

    const unsigned int total_head_num = embed_dim / head_dim;
    const unsigned int q_head_num = qkv.shape()[1];
    const unsigned int kv_head_num = k_cache.shape()[1];
    const unsigned int q_heads_per_kv_head = q_head_num / kv_head_num;
    assert(kv_head_num == v_cache.shape()[1] && "Head num of v_cache do not match");
    assert(q_head_num % kv_head_num == 0 && "q_head_num is not divisible by kv_head_num");
    assert(total_head_num == q_head_num + 2 * kv_head_num && "Total head num do not match");

    const unsigned int kv_cache_len = k_cache.shape()[2];
    assert(kv_cache_len == v_cache.shape()[2] && "KV cache len of v_cache do not match");
    assert(1 == qkv.shape()[2] && "Incorrect qkv lens");

    const dim3 threads_per_block{WARP_SIZE, WARPS_PER_BLOCK};
    const dim3 n_threads{std::min(NUM_BLOCKS_X, batch_size * q_head_num) * threads_per_block.x, threads_per_block.y};
    const unsigned int shared_mem_bytes = WARPS_PER_BLOCK * head_dim * sizeof(T) + WARPS_PER_BLOCK * 2 * sizeof(float);
    CUDA_LAUNCH_SHAREDMEM(fused_rope_kvcache_qkgemv_masked_attention_avgemv_llama2_decode_kernel, n_threads, threads_per_block, shared_mem_bytes)(batch_size,
                                                                                                                                                  kv_head_num,
                                                                                                                                                  q_heads_per_kv_head,
                                                                                                                                                  kv_cache_len,
                                                                                                                                                  is_done.data(),
                                                                                                                                                  kv_lens.data(),
                                                                                                                                                  input.data(),
                                                                                                                                                  k_cache.data(),
                                                                                                                                                  v_cache.data(),
                                                                                                                                                  qkv.data());
    CUDA_KERNEL_LAUNCH_CHECK();
}

template void launch_fused_rope_kvcache_qkgemv_masked_attention_avgemv_llama2_decode<float>(const Tensor<unsigned char> &is_done,
                                                                                            const Tensor<unsigned int> &kv_lens,
                                                                                            const Tensor<float> &input,
                                                                                            Tensor<float> &k_cache,
                                                                                            Tensor<float> &v_cache,
                                                                                            Tensor<float> &qkv);

template void launch_fused_rope_kvcache_qkgemv_masked_attention_avgemv_llama2_decode<half>(const Tensor<unsigned char> &is_done,
                                                                                           const Tensor<unsigned int> &kv_lens,
                                                                                           const Tensor<half> &input,
                                                                                           Tensor<half> &k_cache,
                                                                                           Tensor<half> &v_cache,
                                                                                           Tensor<half> &qkv);
