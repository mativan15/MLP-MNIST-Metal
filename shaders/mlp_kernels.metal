#include <metal_stdlib>
using namespace metal;

kernel void dense_forward_kernel(device const float* weights [[buffer(0)]],device const float* input [[buffer(1)]],
    device const float* bias [[buffer(2)]],device float* output [[buffer(3)]],
    constant uint& input_size [[buffer(4)]],constant uint& output_size [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
    
    if (gid >= output_size) {
        return;
    }

    float sum = bias[gid];
    const uint row_start = gid * input_size;
    for (uint i = 0; i < input_size; ++i) {
        sum += weights[row_start + i] * input[i];
    }
    output[gid] = sum;
}

kernel void relu_kernel(device float* values [[buffer(0)]],constant uint& size [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {

    if (gid < size) {
        values[gid] = max(values[gid], 0.0f);
    }
}

kernel void dropout_kernel(device float* values [[buffer(0)]],
                           device const float* mask [[buffer(1)]],
                           constant uint& size [[buffer(2)]],
                           uint gid [[thread_position_in_grid]]) {
    if (gid < size) {
        values[gid] *= mask[gid];
    }
}

kernel void softmax_cross_entropy_kernel(device const float* logits [[buffer(0)]],device float* probabilities [[buffer(1)]],
    device float* loss [[buffer(2)]],constant uint& label [[buffer(3)]],
    constant uint& output_size [[buffer(4)]],uint gid [[thread_position_in_grid]]) {
    
    if (gid != 0) {
        return;
    }

    float max_logit = logits[0];
    for (uint i = 1; i < output_size; ++i) {
        max_logit = max(max_logit, logits[i]);
    }

    float sum_exp = 0.0f;
    for (uint i = 0; i < output_size; ++i) {
        const float value = exp(logits[i] - max_logit);
        probabilities[i] = value;
        sum_exp += value;
    }

    const float inv_sum = 1.0f / sum_exp;
    for (uint i = 0; i < output_size; ++i) {
        probabilities[i] *= inv_sum;
    }

    const float selected = max(probabilities[label], 1.0e-20f);
    loss[0] = -log(selected);
}

kernel void output_delta_kernel(device const float* probabilities [[buffer(0)]],device float* delta [[buffer(1)]],
    constant uint& label [[buffer(2)]],constant uint& output_size [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    
    if (gid < output_size) {
        delta[gid] = probabilities[gid] - (gid == label ? 1.0f : 0.0f);
    }
}

kernel void dense_input_delta_kernel(device const float* weights [[buffer(0)]],device const float* delta_out [[buffer(1)]],
    device float* delta_input [[buffer(2)]],constant uint& input_size [[buffer(3)]],
    constant uint& output_size [[buffer(4)]],uint gid [[thread_position_in_grid]]) {
    
    if (gid >= input_size) {
        return;
    }

    float sum = 0.0f;
    for (uint out = 0; out < output_size; ++out) {
        sum += weights[out * input_size + gid] * delta_out[out];
    }
    delta_input[gid] = sum;
}

kernel void relu_backward_kernel(device const float* delta_activation [[buffer(0)]],device const float* activation [[buffer(1)]],
    device float* delta_z [[buffer(2)]],constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    
    if (gid < size) {
        delta_z[gid] = activation[gid] > 0.0f ? delta_activation[gid] : 0.0f;
    }
}

kernel void relu_dropout_backward_kernel(device const float* delta_activation [[buffer(0)]],
                                         device const float* activation [[buffer(1)]],
                                         device const float* mask [[buffer(2)]],
                                         device float* delta_z [[buffer(3)]],
                                         constant uint& size [[buffer(4)]],
                                         uint gid [[thread_position_in_grid]]) {
    if (gid < size) {
        delta_z[gid] = activation[gid] > 0.0f ? delta_activation[gid] * mask[gid] : 0.0f;
    }
}

kernel void dense_backward_kernel(device const float* delta_out [[buffer(0)]],device const float* input_activation [[buffer(1)]],
    device float* grad_weights [[buffer(2)]],device float* grad_bias [[buffer(3)]],
    constant uint& input_size [[buffer(4)]],constant uint& output_size [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {

    const uint total_weights = input_size * output_size;

    if (gid < total_weights) {
        const uint out = gid / input_size;
        const uint in = gid - out * input_size;
        grad_weights[gid] = delta_out[out] * input_activation[in];
    } else if (gid < total_weights + output_size) {
        const uint out = gid - total_weights;
        grad_bias[out] = delta_out[out];
    }
}

kernel void sgd_update_kernel(device float* weights [[buffer(0)]],  device float* bias [[buffer(1)]],
    device const float* grad_weights [[buffer(2)]], device const float* grad_bias [[buffer(3)]],
    constant float& learning_rate [[buffer(4)]], constant uint& total_weights [[buffer(5)]],
    constant uint& output_size [[buffer(6)]],uint gid [[thread_position_in_grid]]) {
    
    if (gid < total_weights) {
        weights[gid] -= learning_rate * grad_weights[gid];
    } else if (gid < total_weights + output_size) {
        const uint out = gid - total_weights;
        bias[out] -= learning_rate * grad_bias[out];
    }
}
