#include <gtest/gtest.h>
#include <kernel/fused_qkgemv_masked_attention_avgemv_llama2_decode.h>
#include <core/Tensor.cuh>

#include <vector>
#include <cmath>
#include <random>
#include <limits>
#include <algorithm>

// ------------------------------------------------------------------
// Helper: compute expected fused llama2 decode attention on the host.
//
// Mirrors the kernel behavior (head_dim is fixed at 128, each lane
// holds one VEC4 of q/acc in registers):
//   - score = (q . k) / sqrt(head_dim), softmax over j in [0, kv_len)
//   - out = sum_j softmax_j * v_j
//   - q head h attends to kv head h / q_heads_per_kv_head (GQA grouping)
//   - is_done sequences are skipped: qkv keeps its initial value
//   - kv_len == 0 sequences produce all zeros
//
// Output is computed in double and stored as float to keep the
// reference itself error-free; the kernel accumulates in float (or in
// T for the moving average), which the tolerance absorbs.
// ------------------------------------------------------------------
static void compute_expected_llama2_decode_attention(const std::vector<unsigned char> &is_done,
                                                     const std::vector<unsigned int> &kv_lens,
                                                     const std::vector<float> &q_host,
                                                     const std::vector<float> &k_host,
                                                     const std::vector<float> &v_host,
                                                     const std::vector<float> &qkv_init,
                                                     const unsigned int batch_size,
                                                     const unsigned int q_head_num,
                                                     const unsigned int kv_head_num,
                                                     const unsigned int kv_cache_len,
                                                     const unsigned int head_dim,
                                                     std::vector<float> &expected)
{
    const unsigned int q_heads_per_kv_head = q_head_num / kv_head_num;
    const double inv_sqrt_head_dim = 1.0 / sqrt(static_cast<double>(head_dim));

    expected.resize(batch_size * q_head_num * head_dim);

    for (unsigned int seq_id = 0; seq_id < batch_size; ++seq_id)
    {
        for (unsigned int q_head_id = 0; q_head_id < q_head_num; ++q_head_id)
        {
            const unsigned int q_base = (seq_id * q_head_num + q_head_id) * head_dim;

            if (is_done[seq_id])
            {
                // kernel never touches done sequences
                for (unsigned int d = 0; d < head_dim; ++d)
                    expected[q_base + d] = qkv_init[q_base + d];
                continue;
            }

            const unsigned int kv_len = std::min(kv_lens[seq_id], kv_cache_len);
            if (kv_len == 0)
            {
                // kernel writes back the zero-initialized accumulator
                for (unsigned int d = 0; d < head_dim; ++d)
                    expected[q_base + d] = 0.f;
                continue;
            }

            const unsigned int kv_head_id = q_head_id / q_heads_per_kv_head;
            const unsigned int kv_base = (seq_id * kv_head_num + kv_head_id) * kv_cache_len * head_dim;

            // scores
            std::vector<double> scores(kv_len);
            double max_score = -std::numeric_limits<double>::infinity();
            for (unsigned int j = 0; j < kv_len; ++j)
            {
                double dot = 0.0;
                for (unsigned int d = 0; d < head_dim; ++d)
                    dot += static_cast<double>(q_host[q_base + d]) * static_cast<double>(k_host[kv_base + j * head_dim + d]);
                scores[j] = dot * inv_sqrt_head_dim;
                max_score = std::max(max_score, scores[j]);
            }

            // softmax weights
            double sum_exp = 0.0;
            for (unsigned int j = 0; j < kv_len; ++j)
            {
                scores[j] = exp(scores[j] - max_score);
                sum_exp += scores[j];
            }

            // weighted average of v
            for (unsigned int d = 0; d < head_dim; ++d)
            {
                double acc = 0.0;
                for (unsigned int j = 0; j < kv_len; ++j)
                    acc += scores[j] / sum_exp * static_cast<double>(v_host[kv_base + j * head_dim + d]);
                expected[q_base + d] = static_cast<float>(acc);
            }
        }
    }
}

// ------------------------------------------------------------------
// Helper: fill a host buffer with deterministic pseudo-random values.
// ------------------------------------------------------------------
template <typename T>
static void fill_random_llama2(std::vector<T> &out, const float lo, const float hi, const unsigned int seed)
{
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (auto &v : out)
        v = static_cast<T>(dist(gen));
}

// ------------------------------------------------------------------
// Helper: run one test case and compare with expected output.
//
// qkv is initialized on the host with a sentinel value so that
// sequences masked out by is_done can be verified as untouched.
// ------------------------------------------------------------------
template <typename T>
static void run_llama2_decode_attention_test(const unsigned int batch_size,
                                             const unsigned int q_head_num,
                                             const unsigned int kv_head_num,
                                             const unsigned int kv_cache_len,
                                             const std::vector<unsigned char> &is_done,
                                             const std::vector<unsigned int> &kv_lens,
                                             const std::vector<T> &q_host,
                                             const std::vector<T> &k_host,
                                             const std::vector<T> &v_host,
                                             const T qkv_sentinel,
                                             const float tolerance)
{
    // the llama2 kernel is specialized for head_dim == 128
    const unsigned int head_dim = 128;

    ASSERT_EQ(q_host.size(), static_cast<size_t>(batch_size) * q_head_num * head_dim);
    ASSERT_EQ(k_host.size(), static_cast<size_t>(batch_size) * kv_head_num * kv_cache_len * head_dim);
    ASSERT_EQ(v_host.size(), k_host.size());

    const unsigned int out_numel = batch_size * q_head_num * head_dim;
    std::vector<T> qkv_init_host(out_numel, qkv_sentinel);

    // device tensors
    Tensor<unsigned char> is_done_d({batch_size}, GPU);
    Tensor<unsigned int> kv_lens_d({batch_size}, GPU);
    Tensor<T> q_d({batch_size, q_head_num, 1, head_dim}, GPU);
    Tensor<T> k_d({batch_size, kv_head_num, kv_cache_len, head_dim}, GPU);
    Tensor<T> v_d({batch_size, kv_head_num, kv_cache_len, head_dim}, GPU);
    Tensor<T> qkv_d({batch_size, q_head_num, 1, head_dim}, GPU);

    CUDA_CHECK(cudaMemcpy(is_done_d.data(), is_done.data(),
                          batch_size * sizeof(unsigned char), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(kv_lens_d.data(), kv_lens.data(),
                          batch_size * sizeof(unsigned int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(q_d.data(), q_host.data(),
                          q_host.size() * sizeof(T), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(k_d.data(), k_host.data(),
                          k_host.size() * sizeof(T), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(v_d.data(), v_host.data(),
                          v_host.size() * sizeof(T), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(qkv_d.data(), qkv_init_host.data(),
                          out_numel * sizeof(T), cudaMemcpyHostToDevice));

    // launch kernel
    launch_fused_qkgemv_masked_attention_avgemv_llama2_decode<T>(is_done_d, kv_lens_d, q_d, k_d, v_d, qkv_d);
    CUDA_KERNEL_LAUNCH_CHECK();

    // copy result back
    Tensor<T> qkv_h({batch_size, q_head_num, 1, head_dim}, CPU);
    CUDA_CHECK(cudaMemcpy(qkv_h.data(), qkv_d.data(),
                          out_numel * sizeof(T), cudaMemcpyDeviceToHost));

    // compute expected (in float)
    std::vector<float> q_f(q_host.begin(), q_host.end());
    std::vector<float> k_f(k_host.begin(), k_host.end());
    std::vector<float> v_f(v_host.begin(), v_host.end());
    std::vector<float> qkv_init_f(qkv_init_host.begin(), qkv_init_host.end());
    std::vector<float> expected;
    compute_expected_llama2_decode_attention(is_done, kv_lens, q_f, k_f, v_f, qkv_init_f,
                                             batch_size, q_head_num, kv_head_num,
                                             kv_cache_len, head_dim, expected);

    // compare
    for (unsigned int i = 0; i < out_numel; ++i)
    {
        const float actual = static_cast<float>(qkv_h.data()[i]);
        ASSERT_NEAR(actual, expected[i], tolerance)
            << "mismatch at idx=" << i
            << ", seq=" << i / (q_head_num * head_dim)
            << ", head=" << (i / head_dim) % q_head_num
            << ", dim=" << i % head_dim
            << ", actual=" << actual
            << ", expected=" << expected[i];
    }
}

// ------------------------------------------------------------------
// Test: single sequence, single head, partial kv_len.
// kv_len=5 < WARPS_PER_BLOCK(=16), so 11 warps stay empty and the
// tree merge must give them exactly zero weight.
// ------------------------------------------------------------------
TEST(FusedQKGemvMaskedAttentionAvgEmvLlama2DecodeTest, SingleSeqSingleHead)
{
    const unsigned int batch_size = 1;
    const unsigned int q_head_num = 1;
    const unsigned int kv_head_num = 1;
    const unsigned int kv_cache_len = 8;
    const unsigned int head_dim = 128;

    const std::vector<unsigned char> is_done = {0};
    const std::vector<unsigned int> kv_lens = {5};

    std::vector<float> q(batch_size * q_head_num * head_dim);
    std::vector<float> k(batch_size * kv_head_num * kv_cache_len * head_dim);
    std::vector<float> v(k.size());
    fill_random_llama2(q, -2.f, 2.f, 100);
    fill_random_llama2(k, -2.f, 2.f, 101);
    fill_random_llama2(v, -2.f, 2.f, 102);

    run_llama2_decode_attention_test<float>(batch_size, q_head_num, kv_head_num,
                                            kv_cache_len, is_done, kv_lens,
                                            q, k, v, 0.777f, 1e-4f);
}

// ------------------------------------------------------------------
// Test: multi-head attention (q_head_num == kv_head_num), kv_len equal
// to kv_cache_len and exactly WARPS_PER_BLOCK, so every warp handles
// exactly one kv token.
// ------------------------------------------------------------------
TEST(FusedQKGemvMaskedAttentionAvgEmvLlama2DecodeTest, MultiHeadFullKvLen)
{
    const unsigned int batch_size = 1;
    const unsigned int q_head_num = 4;
    const unsigned int kv_head_num = 4;
    const unsigned int kv_cache_len = 16;
    const unsigned int head_dim = 128;

    const std::vector<unsigned char> is_done = {0};
    const std::vector<unsigned int> kv_lens = {16};

    std::vector<float> q(batch_size * q_head_num * head_dim);
    std::vector<float> k(batch_size * kv_head_num * kv_cache_len * head_dim);
    std::vector<float> v(k.size());
    fill_random_llama2(q, -2.f, 2.f, 103);
    fill_random_llama2(k, -2.f, 2.f, 104);
    fill_random_llama2(v, -2.f, 2.f, 105);

    run_llama2_decode_attention_test<float>(batch_size, q_head_num, kv_head_num,
                                            kv_cache_len, is_done, kv_lens,
                                            q, k, v, 0.777f, 1e-4f);
}

// ------------------------------------------------------------------
// Test: GQA (q_head_num = 4 * kv_head_num), multiple sequences with
// different kv_lens; kv_len=20 > WARPS_PER_BLOCK exercises the
// per-warp kv strided loop (kv_id += WARPS_PER_BLOCK).
// ------------------------------------------------------------------
TEST(FusedQKGemvMaskedAttentionAvgEmvLlama2DecodeTest, GqaMultiSeq)
{
    const unsigned int batch_size = 2;
    const unsigned int q_head_num = 8;
    const unsigned int kv_head_num = 2;
    const unsigned int kv_cache_len = 32;
    const unsigned int head_dim = 128;

    const std::vector<unsigned char> is_done = {0, 0};
    const std::vector<unsigned int> kv_lens = {7, 20};

    std::vector<float> q(batch_size * q_head_num * head_dim);
    std::vector<float> k(batch_size * kv_head_num * kv_cache_len * head_dim);
    std::vector<float> v(k.size());
    fill_random_llama2(q, -2.f, 2.f, 106);
    fill_random_llama2(k, -2.f, 2.f, 107);
    fill_random_llama2(v, -2.f, 2.f, 108);

    run_llama2_decode_attention_test<float>(batch_size, q_head_num, kv_head_num,
                                            kv_cache_len, is_done, kv_lens,
                                            q, k, v, 0.777f, 1e-4f);
}

// ------------------------------------------------------------------
// Test: is_done masking and kv_len == 0.
//   - seq 1 is done: its qkv slice must keep the sentinel value
//   - seq 2 has kv_len == 0: its qkv slice must be zeroed
// ------------------------------------------------------------------
TEST(FusedQKGemvMaskedAttentionAvgEmvLlama2DecodeTest, DoneMaskAndZeroKvLen)
{
    const unsigned int batch_size = 4;
    const unsigned int q_head_num = 4;
    const unsigned int kv_head_num = 2;
    const unsigned int kv_cache_len = 16;
    const unsigned int head_dim = 128;

    const std::vector<unsigned char> is_done = {0, 1, 0, 0};
    const std::vector<unsigned int> kv_lens = {3, 5, 0, 9};

    std::vector<float> q(batch_size * q_head_num * head_dim);
    std::vector<float> k(batch_size * kv_head_num * kv_cache_len * head_dim);
    std::vector<float> v(k.size());
    fill_random_llama2(q, -2.f, 2.f, 109);
    fill_random_llama2(k, -2.f, 2.f, 110);
    fill_random_llama2(v, -2.f, 2.f, 111);

    run_llama2_decode_attention_test<float>(batch_size, q_head_num, kv_head_num,
                                            kv_cache_len, is_done, kv_lens,
                                            q, k, v, 0.777f, 1e-4f);
}

// ------------------------------------------------------------------
// Test: kv_len == 1. Softmax over a single position is exactly 1, so
// the output must equal v[0] for every head (alpha==0, beta==1 in the
// first merge makes this bit-exact up to float rounding).
// ------------------------------------------------------------------
TEST(FusedQKGemvMaskedAttentionAvgEmvLlama2DecodeTest, KvLenOne)
{
    const unsigned int batch_size = 2;
    const unsigned int q_head_num = 2;
    const unsigned int kv_head_num = 2;
    const unsigned int kv_cache_len = 8;
    const unsigned int head_dim = 128;

    const std::vector<unsigned char> is_done = {0, 0};
    const std::vector<unsigned int> kv_lens = {1, 1};

    std::vector<float> q(batch_size * q_head_num * head_dim);
    std::vector<float> k(batch_size * kv_head_num * kv_cache_len * head_dim);
    std::vector<float> v(k.size());
    fill_random_llama2(q, -2.f, 2.f, 112);
    fill_random_llama2(k, -2.f, 2.f, 113);
    fill_random_llama2(v, -2.f, 2.f, 114);

    run_llama2_decode_attention_test<float>(batch_size, q_head_num, kv_head_num,
                                            kv_cache_len, is_done, kv_lens,
                                            q, k, v, 0.777f, 1e-5f);
}

// ------------------------------------------------------------------
// Test: flat q head count (9 * 32 = 288) exceeds NUM_BLOCKS_X (=256),
// so the first 32 blocks run two grid-stride iterations. This
// exercises shared-memory / register reuse across iterations of the
// persistent head loop.
// ------------------------------------------------------------------
TEST(FusedQKGemvMaskedAttentionAvgEmvLlama2DecodeTest, GridStrideMultiHead)
{
    const unsigned int batch_size = 9;
    const unsigned int q_head_num = 32;
    const unsigned int kv_head_num = 8;
    const unsigned int kv_cache_len = 48;
    const unsigned int head_dim = 128;

    const std::vector<unsigned char> is_done(batch_size, 0);
    const std::vector<unsigned int> kv_lens = {17, 48, 3, 33, 8, 45, 1, 16, 24};

    std::vector<float> q(batch_size * q_head_num * head_dim);
    std::vector<float> k(batch_size * kv_head_num * kv_cache_len * head_dim);
    std::vector<float> v(k.size());
    fill_random_llama2(q, -2.f, 2.f, 115);
    fill_random_llama2(k, -2.f, 2.f, 116);
    fill_random_llama2(v, -2.f, 2.f, 117);

    run_llama2_decode_attention_test<float>(batch_size, q_head_num, kv_head_num,
                                            kv_cache_len, is_done, kv_lens,
                                            q, k, v, 0.777f, 1e-4f);
}

// ------------------------------------------------------------------
// Test: llama2-7B decode shape (32 q heads, 32 kv heads, head_dim
// 128), MHA without grouping, one seq with partial kv_len and one
// with a full cache.
// ------------------------------------------------------------------
TEST(FusedQKGemvMaskedAttentionAvgEmvLlama2DecodeTest, Llama27BShape)
{
    const unsigned int batch_size = 2;
    const unsigned int q_head_num = 32;
    const unsigned int kv_head_num = 32;
    const unsigned int kv_cache_len = 128;
    const unsigned int head_dim = 128;

    const std::vector<unsigned char> is_done = {0, 0};
    const std::vector<unsigned int> kv_lens = {77, 128};

    std::vector<float> q(batch_size * q_head_num * head_dim);
    std::vector<float> k(batch_size * kv_head_num * kv_cache_len * head_dim);
    std::vector<float> v(k.size());
    fill_random_llama2(q, -2.f, 2.f, 118);
    fill_random_llama2(k, -2.f, 2.f, 119);
    fill_random_llama2(v, -2.f, 2.f, 120);

    run_llama2_decode_attention_test<float>(batch_size, q_head_num, kv_head_num,
                                            kv_cache_len, is_done, kv_lens,
                                            q, k, v, 0.777f, 1e-4f);
}

// ------------------------------------------------------------------
// Test: half precision, GQA layout with multiple sequences.
// Input range is kept small ([-0.5, 0.5]) because the kernel
// accumulates the moving average in T; the wider tolerance accounts
// for half-precision rounding over up to 32 update steps.
// ------------------------------------------------------------------
TEST(FusedQKGemvMaskedAttentionAvgEmvLlama2DecodeHalfTest, GqaMultiSeq)
{
    const unsigned int batch_size = 2;
    const unsigned int q_head_num = 4;
    const unsigned int kv_head_num = 2;
    const unsigned int kv_cache_len = 64;
    const unsigned int head_dim = 128;

    const std::vector<unsigned char> is_done = {0, 0};
    const std::vector<unsigned int> kv_lens = {32, 17};

    std::vector<half> q(batch_size * q_head_num * head_dim);
    std::vector<half> k(batch_size * kv_head_num * kv_cache_len * head_dim);
    std::vector<half> v(k.size());
    fill_random_llama2(q, -0.5f, 0.5f, 121);
    fill_random_llama2(k, -0.5f, 0.5f, 122);
    fill_random_llama2(v, -0.5f, 0.5f, 123);

    run_llama2_decode_attention_test<half>(batch_size, q_head_num, kv_head_num,
                                           kv_cache_len, is_done, kv_lens,
                                           q, k, v, half(0.777f), 1e-2f);
}

// ------------------------------------------------------------------
// Test: half precision with is_done masking and a longer kv_len
// (48 sequential half-precision moving-average updates).
// ------------------------------------------------------------------
TEST(FusedQKGemvMaskedAttentionAvgEmvLlama2DecodeHalfTest, DoneMaskLongKvLen)
{
    const unsigned int batch_size = 3;
    const unsigned int q_head_num = 2;
    const unsigned int kv_head_num = 1;
    const unsigned int kv_cache_len = 64;
    const unsigned int head_dim = 128;

    const std::vector<unsigned char> is_done = {0, 0, 1};
    const std::vector<unsigned int> kv_lens = {48, 8, 3};

    std::vector<half> q(batch_size * q_head_num * head_dim);
    std::vector<half> k(batch_size * kv_head_num * kv_cache_len * head_dim);
    std::vector<half> v(k.size());
    fill_random_llama2(q, -0.5f, 0.5f, 124);
    fill_random_llama2(k, -0.5f, 0.5f, 125);
    fill_random_llama2(v, -0.5f, 0.5f, 126);

    run_llama2_decode_attention_test<half>(batch_size, q_head_num, kv_head_num,
                                           kv_cache_len, is_done, kv_lens,
                                           q, k, v, half(0.777f), 2e-2f);
}
