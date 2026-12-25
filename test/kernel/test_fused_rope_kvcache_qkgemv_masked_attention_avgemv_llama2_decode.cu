#include <gtest/gtest.h>
#include <kernel/fused_rope_kvcache_qkgemv_masked_attention_avgemv_llama2_decode.h>
#include <core/Tensor.cuh>
#include <common/config.h>

#include <vector>
#include <cmath>
#include <random>
#include <algorithm>

// ------------------------------------------------------------------
// The kernel consumes the raw linear output
//     input: (batch_size, (q_head_num + 2 * kv_head_num) * head_dim)
// in which q/k are NOT yet RoPE'd and the current token is NOT yet in
// the kv cache. head_dim is fixed at 128 (each lane holds one VecN<T,4>
// of q/acc in registers). For every live (!is_done) sequence it must:
//   1. apply LLaMA2 RoPE (half rotation: dim d pairs with d + 64) to q
//      and to the new k with token_idx = kv_len - 1 and seq_len =
//      kv_len (same convention as head_dim_128_warp_shuffle_rope /
//      fused_reshape_rope_kvcache_llama2_decode),
//   2. write the RoPE'd k and the raw v into cache slot
//      history_len = kv_len - 1; under GQA only the first q head of
//      each kv head group (q_head_id_in_kv_head == 0) performs the
//      write, every group member recomputes the RoPE'd k locally,
//   3. attend over all kv_len tokens (history from the cache, current
//      token from input) with softmax(q~ . k / sqrt(head_dim)) and write
//      the weighted average of v into
//      qkv: (batch_size, q_head_num, 1, head_dim).
// Done sequences are skipped entirely: qkv keeps its previous value and
// the cache is untouched.
//
// Preconditions (asserted in the harness):
//     !is_done  =>  1 <= kv_len <= kv_cache_len
// Unlike the pre-fusion kernel there is no min(kv_len, kv_cache_len)
// clamping and kv_len == 0 is no longer supported: the current token
// always occupies cache slot kv_len - 1.
//
// Cache slots at positions >= history_len of live sequences are
// pre-filled with a distinctive garbage value, so both over-reading the
// history and over-writing past slot history_len fail the test. The
// reference is computed in double; tolerances absorb device-vs-host
// rounding of the RoPE trigonometry and the T-precision accumulation.
// ------------------------------------------------------------------

// ------------------------------------------------------------------
// Host mirror of head_dim_128_warp_shuffle_rope / vec2_rope (float
// precision, LLaMA2 half-rotation pairing d <-> d + head_dim/2),
// identical to the one validated against the device in
// test_fused_reshape_rope_kvcache_llama2_decode.cu.
// ------------------------------------------------------------------
static void apply_rotation_llama2_decode(const std::vector<float> &head,
                                         unsigned int head_dim,
                                         unsigned int token_pos,
                                         unsigned int seq_len,
                                         std::vector<float> &out)
{
    out.resize(head_dim);
    const unsigned int half_dim = head_dim / 2;
    for (unsigned int idx_in_head = 0; idx_in_head < half_dim; ++idx_in_head)
    {
        float x0 = head[idx_in_head];
        float x1 = head[idx_in_head + half_dim];

        float theta = 1.f / std::pow(ROPE_BASE, 2.f * idx_in_head / head_dim);
        float alpha = 1.f / std::pow(std::max(1.f, static_cast<float>(seq_len) / TRAIN_SEQ_LEN),
                                     2.f * idx_in_head / (head_dim - 2));
        float cos_value = std::cos(token_pos * alpha * theta);
        float sin_value = std::sin(token_pos * alpha * theta);

        out[idx_in_head] = cos_value * x0 - sin_value * x1;
        out[idx_in_head + half_dim] = sin_value * x0 + cos_value * x1;
    }
}

// ------------------------------------------------------------------
// Helper: fill a host buffer with deterministic pseudo-random values.
// ------------------------------------------------------------------
template <typename T>
static void fill_random(std::vector<T> &out, const float lo, const float hi, const unsigned int seed)
{
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (auto &v : out)
        v = static_cast<T>(dist(gen));
}

// ------------------------------------------------------------------
// Helper: run one test case and compare qkv output plus the kv cache
// side effects against the host reference.
// ------------------------------------------------------------------
template <typename T>
static void run_decode_attention_test(const unsigned int batch_size,
                                      const unsigned int q_head_num,
                                      const unsigned int kv_head_num,
                                      const unsigned int kv_cache_len,
                                      const std::vector<unsigned char> &is_done,
                                      const std::vector<unsigned int> &kv_lens,
                                      const float lo,
                                      const float hi,
                                      const T qkv_sentinel,
                                      const float out_tol,
                                      const float cache_k_tol,
                                      const unsigned int seed)
{
    // the llama2 kernel is specialized for head_dim == 128
    const unsigned int head_dim = 128;
    const unsigned int q_heads_per_kv_head = q_head_num / kv_head_num;
    const unsigned int total_head_num = q_head_num + 2 * kv_head_num;

    ASSERT_EQ(is_done.size(), static_cast<size_t>(batch_size));
    ASSERT_EQ(kv_lens.size(), static_cast<size_t>(batch_size));
    for (unsigned int s = 0; s < batch_size; ++s)
    {
        if (is_done[s])
            continue;
        ASSERT_GE(kv_lens[s], 1u) << "kv_len must be >= 1 for live seq " << s;
        ASSERT_LE(kv_lens[s], kv_cache_len) << "kv_len must be <= kv_cache_len for live seq " << s;
    }

    // ---- host inputs ----
    std::vector<T> input_host(static_cast<size_t>(batch_size) * total_head_num * head_dim);
    fill_random(input_host, lo, hi, seed);

    std::vector<T> k_init(static_cast<size_t>(batch_size) * kv_head_num * kv_cache_len * head_dim);
    std::vector<T> v_init(k_init.size());
    fill_random(k_init, lo, hi, seed + 1000);
    fill_random(v_init, lo, hi, seed + 2000);

    // Slots >= history_len of live sequences (including the slot the
    // kernel is about to overwrite) hold a distinctive garbage value.
    const T garbage = static_cast<T>(4.5f);
    for (unsigned int s = 0; s < batch_size; ++s)
    {
        if (is_done[s])
            continue;
        const unsigned int history_len = kv_lens[s] - 1;
        for (unsigned int h = 0; h < kv_head_num; ++h)
            for (unsigned int p = history_len; p < kv_cache_len; ++p)
                for (unsigned int d = 0; d < head_dim; ++d)
                {
                    const size_t idx = (static_cast<size_t>(s) * kv_head_num + h) * kv_cache_len * head_dim + static_cast<size_t>(p) * head_dim + d;
                    k_init[idx] = garbage;
                    v_init[idx] = garbage;
                }
    }

    const size_t out_numel = static_cast<size_t>(batch_size) * q_head_num * head_dim;
    std::vector<T> qkv_init_host(out_numel, qkv_sentinel);

    // ---- device tensors ----
    Tensor<unsigned char> is_done_d({batch_size}, GPU);
    Tensor<unsigned int> kv_lens_d({batch_size}, GPU);
    Tensor<T> input_d({batch_size, total_head_num * head_dim}, GPU);
    Tensor<T> k_d({batch_size, kv_head_num, kv_cache_len, head_dim}, GPU);
    Tensor<T> v_d({batch_size, kv_head_num, kv_cache_len, head_dim}, GPU);
    Tensor<T> qkv_d({batch_size, q_head_num, 1, head_dim}, GPU);

    CUDA_CHECK(cudaMemcpy(is_done_d.data(), is_done.data(),
                          batch_size * sizeof(unsigned char), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(kv_lens_d.data(), kv_lens.data(),
                          batch_size * sizeof(unsigned int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(input_d.data(), input_host.data(),
                          input_host.size() * sizeof(T), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(k_d.data(), k_init.data(),
                          k_init.size() * sizeof(T), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(v_d.data(), v_init.data(),
                          v_init.size() * sizeof(T), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(qkv_d.data(), qkv_init_host.data(),
                          out_numel * sizeof(T), cudaMemcpyHostToDevice));

    // ---- launch ----
    launch_fused_rope_kvcache_qkgemv_masked_attention_avgemv_llama2_decode<T>(is_done_d, kv_lens_d, input_d, k_d, v_d, qkv_d);
    CUDA_KERNEL_LAUNCH_CHECK();

    // ---- copy results back ----
    Tensor<T> qkv_h({batch_size, q_head_num, 1, head_dim}, CPU);
    Tensor<T> k_h({batch_size, kv_head_num, kv_cache_len, head_dim}, CPU);
    Tensor<T> v_h({batch_size, kv_head_num, kv_cache_len, head_dim}, CPU);
    CUDA_CHECK(cudaMemcpy(qkv_h.data(), qkv_d.data(), out_numel * sizeof(T), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(k_h.data(), k_d.data(), k_h.numel() * sizeof(T), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(v_h.data(), v_d.data(), v_h.numel() * sizeof(T), cudaMemcpyDeviceToHost));

    const std::vector<float> input_f(input_host.begin(), input_host.end());
    const std::vector<float> k_init_f(k_init.begin(), k_init.end());
    const std::vector<float> v_init_f(v_init.begin(), v_init.end());

    // ---- expected new-token k (RoPE'd) and v (raw) per (seq, kv head) ----
    std::vector<float> exp_k_new(static_cast<size_t>(batch_size) * kv_head_num * head_dim);
    std::vector<float> exp_v_new(exp_k_new.size());
    for (unsigned int s = 0; s < batch_size; ++s)
    {
        if (is_done[s])
            continue;
        const unsigned int kv_len = kv_lens[s];
        const unsigned int history_len = kv_len - 1;
        for (unsigned int h = 0; h < kv_head_num; ++h)
        {
            const size_t k_off = (static_cast<size_t>(s) * total_head_num + q_head_num + h) * head_dim;
            const std::vector<float> k_head(input_f.begin() + k_off, input_f.begin() + k_off + head_dim);
            std::vector<float> rotated_k;
            apply_rotation_llama2_decode(k_head, head_dim, history_len, kv_len, rotated_k);

            const size_t v_off = (static_cast<size_t>(s) * total_head_num + q_head_num + kv_head_num + h) * head_dim;
            const size_t dst = (static_cast<size_t>(s) * kv_head_num + h) * head_dim;
            for (unsigned int d = 0; d < head_dim; ++d)
            {
                exp_k_new[dst + d] = rotated_k[d];
                exp_v_new[dst + d] = input_f[v_off + d];
            }
        }
    }

    // ---- expected qkv (double accumulation) ----
    const double inv_sqrt_head_dim = static_cast<double>(static_cast<T>(1.f / std::sqrt(static_cast<float>(head_dim))));
    const float sentinel_f = static_cast<float>(qkv_sentinel);
    std::vector<float> expected(out_numel);

    for (unsigned int s = 0; s < batch_size; ++s)
    {
        const size_t q_seq_base = static_cast<size_t>(s) * q_head_num * head_dim;
        if (is_done[s])
        {
            std::fill(expected.begin() + q_seq_base,
                      expected.begin() + q_seq_base + static_cast<ptrdiff_t>(q_head_num) * head_dim,
                      sentinel_f);
            continue;
        }
        const unsigned int kv_len = kv_lens[s];
        const unsigned int history_len = kv_len - 1;

        for (unsigned int qh = 0; qh < q_head_num; ++qh)
        {
            const unsigned int kvh = qh / q_heads_per_kv_head;

            // RoPE'd, scaled reference q
            const size_t q_off = (static_cast<size_t>(s) * total_head_num + qh) * head_dim;
            const std::vector<float> q_head(input_f.begin() + q_off, input_f.begin() + q_off + head_dim);
            std::vector<float> q_rot;
            apply_rotation_llama2_decode(q_head, head_dim, history_len, kv_len, q_rot);
            std::vector<double> q_ref(head_dim);
            for (unsigned int d = 0; d < head_dim; ++d)
                q_ref[d] = static_cast<double>(q_rot[d]) * inv_sqrt_head_dim;

            // scores over all kv_len tokens: history from the initial
            // cache contents, current token from the RoPE mirror
            const size_t cache_plane = (static_cast<size_t>(s) * kv_head_num + kvh) * kv_cache_len * head_dim;
            const size_t new_off = (static_cast<size_t>(s) * kv_head_num + kvh) * head_dim;
            std::vector<double> scores(kv_len);
            for (unsigned int j = 0; j < history_len; ++j)
            {
                double dot = 0.0;
                for (unsigned int d = 0; d < head_dim; ++d)
                    dot += q_ref[d] * static_cast<double>(k_init_f[cache_plane + static_cast<size_t>(j) * head_dim + d]);
                scores[j] = dot;
            }
            {
                double dot = 0.0;
                for (unsigned int d = 0; d < head_dim; ++d)
                    dot += q_ref[d] * static_cast<double>(exp_k_new[new_off + d]);
                scores[history_len] = dot;
            }

            // softmax in double
            const double max_score = *std::max_element(scores.begin(), scores.end());
            double sum_exp = 0.0;
            for (unsigned int j = 0; j < kv_len; ++j)
            {
                scores[j] = std::exp(scores[j] - max_score);
                sum_exp += scores[j];
            }

            // weighted average of v
            const size_t out_off = q_seq_base + static_cast<size_t>(qh) * head_dim;
            for (unsigned int d = 0; d < head_dim; ++d)
            {
                double acc = 0.0;
                for (unsigned int j = 0; j < history_len; ++j)
                    acc += scores[j] * static_cast<double>(v_init_f[cache_plane + static_cast<size_t>(j) * head_dim + d]);
                acc += scores[history_len] * static_cast<double>(exp_v_new[new_off + d]);
                expected[out_off + d] = static_cast<float>(acc / sum_exp);
            }
        }
    }

    // ---- compare qkv ----
    for (unsigned int i = 0; i < out_numel; ++i)
    {
        const float actual = static_cast<float>(qkv_h.data()[i]);
        ASSERT_NEAR(actual, expected[i], out_tol)
            << "qkv mismatch at idx=" << i
            << ", seq=" << i / (q_head_num * head_dim)
            << ", head=" << (i / head_dim) % q_head_num
            << ", dim=" << i % head_dim
            << ", actual=" << actual
            << ", expected=" << expected[i];
    }

    // ---- compare cache side effects ----
    for (unsigned int s = 0; s < batch_size; ++s)
    {
        const bool live = !is_done[s];
        const unsigned int history_len = live ? kv_lens[s] - 1 : 0;
        for (unsigned int h = 0; h < kv_head_num; ++h)
        {
            for (unsigned int p = 0; p < kv_cache_len; ++p)
            {
                for (unsigned int d = 0; d < head_dim; ++d)
                {
                    const size_t idx = (static_cast<size_t>(s) * kv_head_num + h) * kv_cache_len * head_dim + static_cast<size_t>(p) * head_dim + d;
                    const float actual_k = static_cast<float>(k_h.data()[idx]);
                    const float actual_v = static_cast<float>(v_h.data()[idx]);
                    if (live && p == history_len)
                    {
                        // the kernel must write RoPE'd k and raw v here
                        const size_t n = (static_cast<size_t>(s) * kv_head_num + h) * head_dim + d;
                        ASSERT_NEAR(actual_k, exp_k_new[n], cache_k_tol)
                            << "k cache write mismatch at seq=" << s << ", head=" << h
                            << ", pos=" << p << ", dim=" << d;
                        ASSERT_NEAR(actual_v, exp_v_new[n], 0.f)
                            << "v cache write mismatch at seq=" << s << ", head=" << h
                            << ", pos=" << p << ", dim=" << d;
                    }
                    else
                    {
                        // everything else must be untouched, bit-exact
                        ASSERT_NEAR(actual_k, k_init_f[idx], 0.f)
                            << "k cache modified at seq=" << s << ", head=" << h
                            << ", pos=" << p << ", dim=" << d;
                        ASSERT_NEAR(actual_v, v_init_f[idx], 0.f)
                            << "v cache modified at seq=" << s << ", head=" << h
                            << ", pos=" << p << ", dim=" << d;
                    }
                }
            }
        }
    }
}

// ------------------------------------------------------------------
// Test: single sequence, single head, partial kv_len.
// kv_len=5 < WARPS_PER_BLOCK(=16): warp 0 handles the current token
// plus history slot 0, warps 1-3 cover slots 1-3 and warps 4-15 stay
// empty, so the tree merge must give the empty states exactly zero
// weight.
// ------------------------------------------------------------------
TEST(FusedRopeKVCacheQKGemvMaskedAttentionAVGemvLlama2DecodeTest, SingleSeqSingleHead)
{
    const std::vector<unsigned char> is_done = {0};
    const std::vector<unsigned int> kv_lens = {5};

    run_decode_attention_test<float>(1, 1, 1, 8,
                                     is_done, kv_lens,
                                     -1.f, 1.f, 0.777f,
                                     3e-3f, 1e-3f, 42);
}

// ------------------------------------------------------------------
// Test: multi-head attention (q_head_num == kv_head_num) with
// kv_len == kv_cache_len: the new token lands in the very last cache
// slot and the 15 history slots leave warp 15 empty.
// ------------------------------------------------------------------
TEST(FusedRopeKVCacheQKGemvMaskedAttentionAVGemvLlama2DecodeTest, MultiHeadFullKvLen)
{
    const std::vector<unsigned char> is_done = {0};
    const std::vector<unsigned int> kv_lens = {16};

    run_decode_attention_test<float>(1, 4, 4, 16,
                                     is_done, kv_lens,
                                     -1.f, 1.f, 0.777f,
                                     3e-3f, 1e-3f, 45);
}

// ------------------------------------------------------------------
// Test: GQA (q_head_num = 4 * kv_head_num), multiple sequences with
// different kv_lens; kv_len=20 > WARPS_PER_BLOCK exercises the
// per-warp strided history loop (kv_id += WARPS_PER_BLOCK). Only the
// first q head of each group may write the cache; the k/v values
// written must still match the RoPE mirror.
// ------------------------------------------------------------------
TEST(FusedRopeKVCacheQKGemvMaskedAttentionAVGemvLlama2DecodeTest, GqaMultiSeq)
{
    const std::vector<unsigned char> is_done = {0, 0};
    const std::vector<unsigned int> kv_lens = {7, 20};

    run_decode_attention_test<float>(2, 8, 2, 32,
                                     is_done, kv_lens,
                                     -1.f, 1.f, 0.777f,
                                     3e-3f, 1e-3f, 48);
}

// ------------------------------------------------------------------
// Test: is_done masking. The done sequence must keep the qkv sentinel
// and its cache planes must be completely untouched (no RoPE, no
// write-back), while its kv_len is deliberately valid-looking.
// Note: kv_len == 0 (allowed by the pre-fusion kernel) is no longer
// supported -- the current token always occupies slot kv_len - 1.
// ------------------------------------------------------------------
TEST(FusedRopeKVCacheQKGemvMaskedAttentionAVGemvLlama2DecodeTest, DoneMask)
{
    const std::vector<unsigned char> is_done = {0, 1, 0, 0};
    const std::vector<unsigned int> kv_lens = {3, 5, 9, 16};

    run_decode_attention_test<float>(4, 4, 2, 16,
                                     is_done, kv_lens,
                                     -1.f, 1.f, 0.777f,
                                     3e-3f, 1e-3f, 51);
}

// ------------------------------------------------------------------
// Test: kv_len boundary values: seq 0 has kv_len == 1 (empty history,
// softmax over the single new token -> output == new v exactly) and
// seq 1 has kv_len == kv_cache_len (write into the last cache slot).
// ------------------------------------------------------------------
TEST(FusedRopeKVCacheQKGemvMaskedAttentionAVGemvLlama2DecodeTest, KvLenBoundaries)
{
    const std::vector<unsigned char> is_done = {0, 0, 0, 0, 0};
    const std::vector<unsigned int> kv_lens = {1, 24, 13, 7, 2};

    run_decode_attention_test<float>(5, 6, 3, 24,
                                     is_done, kv_lens,
                                     -1.f, 1.f, 0.777f,
                                     3e-3f, 1e-3f, 54);
}

// ------------------------------------------------------------------
// Test: kv_len == 1 for every sequence. Softmax over a single position
// is exactly 1 (first merge: alpha == 0, beta == 1), so the output
// must equal the raw, un-RoPE'd new v bit-for-bit up to float rounding.
// ------------------------------------------------------------------
TEST(FusedRopeKVCacheQKGemvMaskedAttentionAVGemvLlama2DecodeTest, KvLenOne)
{
    const std::vector<unsigned char> is_done = {0, 0};
    const std::vector<unsigned int> kv_lens = {1, 1};

    run_decode_attention_test<float>(2, 2, 2, 8,
                                     is_done, kv_lens,
                                     -1.f, 1.f, 0.777f,
                                     1e-6f, 1e-3f, 57);
}

// ------------------------------------------------------------------
// Test: flat q head count (9 * 32 = 288) exceeds NUM_BLOCKS_X (=256),
// so the first 32 blocks run two grid-stride iterations. This
// exercises shared-memory reuse (vec_acc / warp_running_*) across
// iterations of the persistent head loop, including several seq/kv_len
// changes per block.
// ------------------------------------------------------------------
TEST(FusedRopeKVCacheQKGemvMaskedAttentionAVGemvLlama2DecodeTest, GridStrideMultiHead)
{
    const std::vector<unsigned char> is_done(9, 0);
    const std::vector<unsigned int> kv_lens = {17, 48, 3, 33, 8, 45, 1, 16, 24};

    run_decode_attention_test<float>(9, 32, 8, 48,
                                     is_done, kv_lens,
                                     -1.f, 1.f, 0.777f,
                                     3e-3f, 1e-3f, 66);
}

// ------------------------------------------------------------------
// Test: llama2-7B decode shape (32 q heads, 32 kv heads, head_dim
// 128), MHA without grouping, one seq with partial kv_len and one
// with a full cache (new token in the last of 128 slots).
// ------------------------------------------------------------------
TEST(FusedRopeKVCacheQKGemvMaskedAttentionAVGemvLlama2DecodeTest, Llama27BShape)
{
    const std::vector<unsigned char> is_done = {0, 0};
    const std::vector<unsigned int> kv_lens = {77, 128};

    run_decode_attention_test<float>(2, 32, 32, 128,
                                     is_done, kv_lens,
                                     -1.f, 1.f, 0.777f,
                                     3e-3f, 1e-3f, 69);
}

// ------------------------------------------------------------------
// Test: half precision, GQA layout with multiple sequences. Input range
// is kept small ([-0.5, 0.5]) because the kernel accumulates the moving
// average in T; the wider tolerance accounts for half-precision
// rounding over up to 32 update steps.
// ------------------------------------------------------------------
TEST(FusedRopeKVCacheQKGemvMaskedAttentionAVGemvLlama2DecodeHalfTest, GqaMultiSeq)
{
    const std::vector<unsigned char> is_done = {0, 0};
    const std::vector<unsigned int> kv_lens = {32, 17};

    run_decode_attention_test<half>(2, 4, 2, 64,
                                    is_done, kv_lens,
                                    -0.5f, 0.5f, half(0.777f),
                                    1e-2f, 2e-3f, 60);
}

// ------------------------------------------------------------------
// Test: half precision with is_done masking and a longer kv_len
// (48 sequential half-precision moving-average updates).
// ------------------------------------------------------------------
TEST(FusedRopeKVCacheQKGemvMaskedAttentionAVGemvLlama2DecodeHalfTest, DoneMaskLongKvLen)
{
    const std::vector<unsigned char> is_done = {0, 0, 1};
    const std::vector<unsigned int> kv_lens = {48, 8, 3};

    run_decode_attention_test<half>(3, 2, 1, 64,
                                    is_done, kv_lens,
                                    -0.5f, 0.5f, half(0.777f),
                                    2e-2f, 2e-3f, 63);
}
