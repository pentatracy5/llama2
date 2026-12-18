#pragma once

template <typename T>
class Tensor;

template <typename T>
void launch_fused_qkgemv_masked_attention_avgemv_llama2_decode(const Tensor<unsigned char> &is_done, // (batch_size)
                                                               const Tensor<unsigned int> &kv_lens,  // (batch_size) which includes input seq lens and history lens
                                                               const Tensor<T> &q,                   // (batch_size, q_head_num, 1, head_dim)
                                                               const Tensor<T> &k,                   // (batch_size, kv_head_num, kv_cache_len, head_dim)
                                                               const Tensor<T> &v,                   // (batch_size, kv_head_num, kv_cache_len, head_dim)
                                                               Tensor<T> &qkv);                      // (batch_size, q_head_num, 1, head_dim)
