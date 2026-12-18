#pragma once

#include <cuda_runtime.h>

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