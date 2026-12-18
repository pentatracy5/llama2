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
    const float scale_a = __expf(running_max_a - merged_running_max);
    const float scale_b = __expf(running_max_b - merged_running_max);
    merged_running_sum = running_sum_a * scale_a + running_sum_b * scale_b;
    weight_a = static_cast<T>(scale_a);
    weight_b = static_cast<T>(scale_b);
}
