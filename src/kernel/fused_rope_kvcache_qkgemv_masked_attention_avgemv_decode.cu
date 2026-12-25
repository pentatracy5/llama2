#include <kernel/fused_rope_kvcache_qkgemv_masked_attention_avgemv_decode.h>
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
__global__ void fused_rope_kvcache_qkgemv_masked_attention_avgemv_decode_kernel(const unsigned int batch_size,
                                                                                const unsigned int kv_head_num,
                                                                                const unsigned int q_heads_per_kv_head,
                                                                                const unsigned int kv_cache_len,
                                                                                const unsigned int head_dim,
                                                                                const unsigned char *__restrict__ is_done,
                                                                                const unsigned int *__restrict__ kv_lens,
                                                                                const T *__restrict__ input,
                                                                                T *__restrict__ k_cache,
                                                                                T *__restrict__ v_cache,
                                                                                T *__restrict__ qkv)
{
    constexpr unsigned int VEC2_SIZE = 2;
    using VEC2 = typename VecN<T, VEC2_SIZE>;

    const unsigned int vec_head_dim = head_dim / VEC2_SIZE;
    const unsigned int q_head_num = kv_head_num * q_heads_per_kv_head;
    const unsigned int total_head_num = q_head_num + 2 * kv_head_num;
    const unsigned int flat_q_head_num = batch_size * q_head_num;

    const T inv_sqrt_head_dim = static_cast<T>(1.f / sqrtf(float(head_dim)));

    const VEC2 *vec_input = reinterpret_cast<const VEC2 *>(input); // (batch_size, q_head_num + 2 * kv_head_num, 1, vec_head_dim)
    VEC2 *vec_k = reinterpret_cast<VEC2 *>(k_cache);
    VEC2 *vec_v = reinterpret_cast<VEC2 *>(v_cache);
    VEC2 *vec_qkv = reinterpret_cast<VEC2 *>(qkv);

    const unsigned int lane_id = threadIdx.x;
    const unsigned int warp_id = threadIdx.y;
    const unsigned int tid = warp_id * WARP_SIZE + lane_id;

    const unsigned int flat_q_head_id_stride = gridDim.x;

    extern __shared__ char shared_mem[];
    VEC2 *vec_scaled_q = reinterpret_cast<VEC2 *>(shared_mem);
    VEC2 *vec_acc_base = vec_scaled_q + vec_head_dim;
    VEC2 *vec_acc = vec_acc_base + warp_id * vec_head_dim;
    float *score_reduce_buffer = reinterpret_cast<float *>(vec_acc_base + blockDim.y * vec_head_dim);
    float *warp_running_max = score_reduce_buffer;
    float *warp_running_sum = score_reduce_buffer + blockDim.y;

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

        const unsigned int q_head_offset = (seq_id * total_head_num + q_head_id) * vec_head_dim;
        const unsigned int k_head_offset = (seq_id * total_head_num + q_head_num + kv_head_id) * vec_head_dim;
        const unsigned int v_head_offset = (seq_id * total_head_num + q_head_num + kv_head_num + kv_head_id) * vec_head_dim;
        const unsigned int kv_cache_head_offset = flat_q_head_id / q_heads_per_kv_head * kv_cache_len;
        const unsigned int qkv_head_offset = flat_q_head_id * vec_head_dim;

        float score = 0.f;
        for (unsigned int i = tid; i < vec_head_dim; i += THREADS_PER_BLOCK)
        {
            VEC2 q_element = vec_input[q_head_offset + i];
            q_element = vec2_rope<T>(history_len, i, head_dim, kv_len, q_element);
            q_element *= inv_sqrt_head_dim;
            vec_scaled_q[i] = q_element;

            VEC2 k_element = vec_input[k_head_offset + i];
            k_element = vec2_rope<T>(history_len, i, head_dim, kv_len, k_element);
            if (0 == q_head_id_in_kv_head)
                vec_k[(kv_cache_head_offset + history_len) * vec_head_dim + i] = k_element;

            score += float(q_element.dot(k_element));
        }
        score = shuffle_warp_reduce<WARP_SIZE, float, AddOp>(score);
        if (lane_id == 0)
            score_reduce_buffer[warp_id] = score;
        __syncthreads();
        if (tid < WARPS_PER_BLOCK)
            score = shuffle_warp_reduce<WARPS_PER_BLOCK, float, AddOp>(score_reduce_buffer[tid]);
        if (tid == 0)
            score_reduce_buffer[0] = score;
        __syncthreads();
        score = score_reduce_buffer[0];

        float running_max = -FLT_MAX;
        float running_sum = 1.f;
        T alpha;
        T beta;
        merge_softmax_states(running_max, score, running_sum, 1.f, running_max, running_sum, alpha, beta);

        for (unsigned int i = tid; i < vec_head_dim; i += THREADS_PER_BLOCK)
        {
            VEC2 v_element = vec_input[v_head_offset + i];
            vec_acc_base[i] = v_element * beta;
            if (0 == q_head_id_in_kv_head)
                vec_v[(kv_cache_head_offset + history_len) * vec_head_dim + i] = v_element;
        }
        if (0 != warp_id)
        {
            running_max = -FLT_MAX;
            running_sum = 1.f;
            for (unsigned int i = lane_id; i < vec_head_dim; i += WARP_SIZE)
                vec_acc[i] = VEC2{};
        }
        __syncthreads();

        unsigned int kv_id = warp_id;
        while (kv_id < history_len)
        {
            const unsigned int kv_offset = (kv_cache_head_offset + kv_id) * vec_head_dim;

            score = 0.f;
            for (unsigned int i = lane_id; i < vec_head_dim; i += WARP_SIZE)
            {
                VEC2 q_element = vec_scaled_q[i];
                VEC2 k_element = vec_k[kv_offset + i];
                score += float(q_element.dot(k_element));
            }
            score = shuffle_warp_reduce<WARP_SIZE, float, AddOp, true>(score);

            merge_softmax_states(running_max, score, running_sum, 1.f, running_max, running_sum, alpha, beta);

            for (unsigned int i = lane_id; i < vec_head_dim; i += WARP_SIZE)
            {
                VEC2 acc_element = vec_acc[i];
                VEC2 v_element = vec_v[kv_offset + i];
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

#pragma unroll
        for (unsigned int warp_id_stride = WARPS_PER_BLOCK / 2; warp_id_stride > 0; warp_id_stride >>= 1)
        {
            if (warp_id < warp_id_stride)
            {
                merge_softmax_states(warp_running_max[warp_id],
                                     warp_running_max[warp_id + warp_id_stride],
                                     warp_running_sum[warp_id],
                                     warp_running_sum[warp_id + warp_id_stride],
                                     running_max,
                                     running_sum,
                                     alpha,
                                     beta);

                const VEC2 *peer_acc = vec_acc + warp_id_stride * vec_head_dim;
                for (unsigned int i = lane_id; i < vec_head_dim; i += WARP_SIZE)
                {
                    VEC2 self_element = vec_acc[i];
                    VEC2 peer_element = peer_acc[i];
                    vec_acc[i] = self_element * alpha + peer_element * beta;
                }

                __syncwarp();
                if (0 == lane_id)
                {
                    warp_running_max[warp_id] = running_max;
                    warp_running_sum[warp_id] = running_sum;
                }
            }
            __syncthreads();
        }

        const T inv_running_sum = static_cast<T>(1.f / warp_running_sum[0]);
        for (unsigned int i = tid; i < vec_head_dim; i += THREADS_PER_BLOCK)
            vec_qkv[qkv_head_offset + i] = vec_acc_base[i] * inv_running_sum;

        flat_q_head_id += flat_q_head_id_stride;
    }
}

template <typename T>
void launch_fused_rope_kvcache_qkgemv_masked_attention_avgemv_decode(const Tensor<unsigned char> &is_done,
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
    assert(head_dim % 2 == 0 && "Head dim should be even");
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
    const unsigned int shared_mem_bytes = (1 + WARPS_PER_BLOCK) * head_dim * sizeof(T) + WARPS_PER_BLOCK * 2 * sizeof(float);
    CUDA_LAUNCH_SHAREDMEM(fused_rope_kvcache_qkgemv_masked_attention_avgemv_decode_kernel, n_threads, threads_per_block, shared_mem_bytes)(batch_size,
                                                                                                                                           kv_head_num,
                                                                                                                                           q_heads_per_kv_head,
                                                                                                                                           kv_cache_len,
                                                                                                                                           head_dim,
                                                                                                                                           is_done.data(),
                                                                                                                                           kv_lens.data(),
                                                                                                                                           input.data(),
                                                                                                                                           k_cache.data(),
                                                                                                                                           v_cache.data(),
                                                                                                                                           qkv.data());
    CUDA_KERNEL_LAUNCH_CHECK();
}

template void launch_fused_rope_kvcache_qkgemv_masked_attention_avgemv_decode<float>(const Tensor<unsigned char> &is_done,
                                                                                     const Tensor<unsigned int> &kv_lens,
                                                                                     const Tensor<float> &input,
                                                                                     Tensor<float> &k_cache,
                                                                                     Tensor<float> &v_cache,
                                                                                     Tensor<float> &qkv);

template void launch_fused_rope_kvcache_qkgemv_masked_attention_avgemv_decode<half>(const Tensor<unsigned char> &is_done,
                                                                                    const Tensor<unsigned int> &kv_lens,
                                                                                    const Tensor<half> &input,
                                                                                    Tensor<half> &k_cache,
                                                                                    Tensor<half> &v_cache,
                                                                                    Tensor<half> &qkv);
