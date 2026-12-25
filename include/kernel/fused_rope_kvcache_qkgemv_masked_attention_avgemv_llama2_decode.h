#pragma once

template <typename T>
class Tensor;

template <typename T>
void launch_fused_rope_kvcache_qkgemv_masked_attention_avgemv_llama2_decode(const Tensor<unsigned char> &is_done, // (batch_size)
                                                                            const Tensor<unsigned int> &kv_lens,  // (batch_size) which includes input seq lens and history lens
                                                                            const Tensor<T> &input,               // (batch_size, (q_head_num + 2 * kv_head_num) * head_dim)
                                                                            Tensor<T> &k_cache,                   // (batch_size, kv_head_num, kv_cache_len, head_dim)
                                                                            Tensor<T> &v_cache,                   // (batch_size, kv_head_num, kv_cache_len, head_dim)
                                                                            Tensor<T> &qkv);                      // (batch_size, q_head_num, 1, head_dim)
