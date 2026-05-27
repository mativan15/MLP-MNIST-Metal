#include "mlp_metal.hpp"

#include "utils.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>

namespace {

constexpr std::array<uint32_t, 6> kLayerSizes = {784, 512, 256, 128, 64, 10};
constexpr size_t kLayerCount = kLayerSizes.size() - 1;
constexpr char kModelMagic[8] = {'M', 'L', 'P', 'M', 'T', 'L', '1', '\0'};
constexpr uint32_t kModelVersion = 2;
constexpr uint32_t kImageWidth = 28;
constexpr uint32_t kImageHeight = 28;
constexpr float kPi = 3.14159265358979323846f;
constexpr float kAugmentDegrees = 10.0f;
constexpr float kAugmentTranslate = 0.10f;
constexpr float kAugmentMinScale = 0.85f;
constexpr float kAugmentMaxScale = 1.15f;
constexpr float kAugmentShearDegrees = 5.0f;
constexpr float kNormalizedBlack = (0.0f - MNIST_MEAN) / MNIST_STD;

std::string ns_error_message(NSError* error) {
    if (!error) {
        return "unknown Metal error";
    }
    NSString* description = [error localizedDescription];
    return description ? std::string([description UTF8String]) : "unknown Metal error";
}

id<MTLComputePipelineState> make_pipeline(id<MTLDevice> device, id<MTLLibrary> library,const char* name) {
    NSError* error = nil;
    NSString* function_name = [NSString stringWithUTF8String:name];
    id<MTLFunction> function = [library newFunctionWithName:function_name];
    if (!function) {
        throw std::runtime_error(std::string("Missing Metal kernel: ") + name);
    }

    id<MTLComputePipelineState> pipeline =
        [device newComputePipelineStateWithFunction:function error:&error];
    if (!pipeline) {
        throw std::runtime_error(std::string("Could not build pipeline ") + name +
                                 ": " + ns_error_message(error));
    }
    return pipeline;
}

id<MTLBuffer> make_buffer(id<MTLDevice> device, size_t float_count) {
    id<MTLBuffer> buffer =
        [device newBufferWithLength:float_count * sizeof(float)
                            options:MTLResourceStorageModeShared];
    if (!buffer) {
        throw std::runtime_error("Could not allocate Metal buffer");
    }
    return buffer;
}

void dispatch_1d(id<MTLComputeCommandEncoder> encoder,
                 id<MTLComputePipelineState> pipeline,
                 NSUInteger element_count) {
    if (element_count == 0) {
        return;
    }

    const NSUInteger max_threads = [pipeline maxTotalThreadsPerThreadgroup];
    const NSUInteger width = std::min<NSUInteger>(max_threads, 256);
    const MTLSize grid_size = MTLSizeMake(element_count, 1, 1);
    const MTLSize group_size = MTLSizeMake(width, 1, 1);
    [encoder dispatchThreads:grid_size threadsPerThreadgroup:group_size];
}

void copy_to_buffer(id<MTLBuffer> buffer, const float* source, size_t count) {
    std::memcpy([buffer contents], source, count * sizeof(float));
}

std::vector<float> copy_from_buffer(id<MTLBuffer> buffer, size_t count) {
    std::vector<float> values(count);
    std::memcpy(values.data(), [buffer contents], count * sizeof(float));
    return values;
}

float sample_bilinear(const float* image, float x, float y, float fill_value) {
    if (x < 0.0f || y < 0.0f ||
        x > static_cast<float>(kImageWidth - 1) ||
        y > static_cast<float>(kImageHeight - 1)) {
        return fill_value;
    }

    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const int x1 = std::min<int>(x0 + 1, kImageWidth - 1);
    const int y1 = std::min<int>(y0 + 1, kImageHeight - 1);
    const float dx = x - static_cast<float>(x0);
    const float dy = y - static_cast<float>(y0);

    const float v00 = image[y0 * kImageWidth + x0];
    const float v10 = image[y0 * kImageWidth + x1];
    const float v01 = image[y1 * kImageWidth + x0];
    const float v11 = image[y1 * kImageWidth + x1];

    const float top = v00 * (1.0f - dx) + v10 * dx;
    const float bottom = v01 * (1.0f - dx) + v11 * dx;
    return top * (1.0f - dy) + bottom * dy;
}

template <typename T>
void write_binary(std::ofstream& file, const T& value) {
    file.write(reinterpret_cast<const char*>(&value), sizeof(T));
    if (!file) {
        throw std::runtime_error("Could not write model file");
    }
}

template <typename T>
void read_binary(std::ifstream& file, T& value) {
    file.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!file) {
        throw std::runtime_error("Unexpected end of model file");
    }
}

} // namespace

struct MLPMetal::Impl {
    struct LayerBuffers {
        uint32_t input_size = 0;
        uint32_t output_size = 0;
        id<MTLBuffer> weights = nil;
        id<MTLBuffer> bias = nil;
        id<MTLBuffer> grad_weights = nil;
        id<MTLBuffer> grad_bias = nil;
    };

    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;

    id<MTLComputePipelineState> dense_forward = nil;
    id<MTLComputePipelineState> relu = nil;
    id<MTLComputePipelineState> dropout = nil;
    id<MTLComputePipelineState> softmax_cross_entropy = nil;
    id<MTLComputePipelineState> output_delta = nil;
    id<MTLComputePipelineState> relu_backward = nil;
    id<MTLComputePipelineState> relu_dropout_backward = nil;
    id<MTLComputePipelineState> dense_input_delta = nil;
    id<MTLComputePipelineState> dense_backward = nil;
    id<MTLComputePipelineState> sgd_update = nil;

    std::vector<LayerBuffers> layers;
    std::vector<id<MTLBuffer>> activations;
    std::vector<id<MTLBuffer>> deltas;
    std::vector<id<MTLBuffer>> delta_inputs;
    std::vector<id<MTLBuffer>> dropout_masks;
    std::vector<std::vector<float>> host_dropout_masks;
    id<MTLBuffer> probabilities = nil;
    id<MTLBuffer> loss = nil;
    std::mt19937 dropout_rng;
    std::mt19937 order_rng;
    std::mt19937 augment_rng;

    explicit Impl(const std::string& metallib_path, uint32_t seed)
        : dropout_rng(seed + 1),
          order_rng(seed + 2),
          augment_rng(seed + 3) {
        device = MTLCreateSystemDefaultDevice();
        if (!device) {
            throw std::runtime_error("Metal is not available on this Mac");
        }

        queue = [device newCommandQueue];
        if (!queue) {
            throw std::runtime_error("Could not create Metal command queue");
        }

        NSError* error = nil;
        NSString* path = [NSString stringWithUTF8String:metallib_path.c_str()];
        NSURL* library_url = [NSURL fileURLWithPath:path];
        library = [device newLibraryWithURL:library_url error:&error];
        if (!library) {
            throw std::runtime_error("Could not load metallib: " + metallib_path +
                                     " (" + ns_error_message(error) + ")");
        }

        dense_forward = make_pipeline(device, library, "dense_forward_kernel");
        relu = make_pipeline(device, library, "relu_kernel");
        dropout = make_pipeline(device, library, "dropout_kernel");
        softmax_cross_entropy = make_pipeline(device, library, "softmax_cross_entropy_kernel");
        output_delta = make_pipeline(device, library, "output_delta_kernel");
        relu_backward = make_pipeline(device, library, "relu_backward_kernel");
        relu_dropout_backward = make_pipeline(device, library, "relu_dropout_backward_kernel");
        dense_input_delta = make_pipeline(device, library, "dense_input_delta_kernel");
        dense_backward = make_pipeline(device, library, "dense_backward_kernel");
        sgd_update = make_pipeline(device, library, "sgd_update_kernel");

        initialize_buffers(seed);
    }

    void initialize_buffers(uint32_t seed) {
        std::mt19937 rng(seed);

        layers.reserve(kLayerCount);
        for (size_t i = 0; i < kLayerCount; ++i) {
            LayerBuffers layer;
            layer.input_size = kLayerSizes[i];
            layer.output_size = kLayerSizes[i + 1];

            const size_t weight_count =
                static_cast<size_t>(layer.input_size) * layer.output_size;
            layer.weights = make_buffer(device, weight_count);
            layer.bias = make_buffer(device, layer.output_size);
            layer.grad_weights = make_buffer(device, weight_count);
            layer.grad_bias = make_buffer(device, layer.output_size);

            const float stddev = std::sqrt(2.0f / static_cast<float>(layer.input_size));
            std::normal_distribution<float> normal(0.0f, stddev);

            float* weights_ptr = static_cast<float*>([layer.weights contents]);
            for (size_t w = 0; w < weight_count; ++w) {
                weights_ptr[w] = normal(rng);
            }
            std::memset([layer.bias contents], 0, layer.output_size * sizeof(float));
            std::memset([layer.grad_weights contents], 0, weight_count * sizeof(float));
            std::memset([layer.grad_bias contents], 0, layer.output_size * sizeof(float));

            layers.push_back(layer);
        }

        activations.reserve(kLayerSizes.size());
        for (uint32_t size : kLayerSizes) {
            activations.push_back(make_buffer(device, size));
        }

        dropout_masks.reserve(kLayerCount - 1);
        host_dropout_masks.reserve(kLayerCount - 1);
        for (size_t i = 1; i < kLayerCount; ++i) {
            dropout_masks.push_back(make_buffer(device, kLayerSizes[i]));
            host_dropout_masks.emplace_back(kLayerSizes[i], 1.0f);
        }

        deltas.reserve(kLayerCount);
        delta_inputs.reserve(kLayerCount);
        for (size_t i = 0; i < kLayerCount; ++i) {
            deltas.push_back(make_buffer(device, kLayerSizes[i + 1]));
            delta_inputs.push_back(make_buffer(device, kLayerSizes[i]));
        }

        probabilities = make_buffer(device, kLayerSizes.back());
        loss = make_buffer(device, 1);
    }

    void encode_dense_forward(id<MTLComputeCommandEncoder> encoder,
                              const LayerBuffers& layer,
                              id<MTLBuffer> input,
                              id<MTLBuffer> output) {
        [encoder setComputePipelineState:dense_forward];
        [encoder setBuffer:layer.weights offset:0 atIndex:0];
        [encoder setBuffer:input offset:0 atIndex:1];
        [encoder setBuffer:layer.bias offset:0 atIndex:2];
        [encoder setBuffer:output offset:0 atIndex:3];
        [encoder setBytes:&layer.input_size length:sizeof(uint32_t) atIndex:4];
        [encoder setBytes:&layer.output_size length:sizeof(uint32_t) atIndex:5];
        dispatch_1d(encoder, dense_forward, layer.output_size);
    }

    void encode_relu(id<MTLComputeCommandEncoder> encoder,
                     id<MTLBuffer> values,
                     uint32_t size) {
        [encoder setComputePipelineState:relu];
        [encoder setBuffer:values offset:0 atIndex:0];
        [encoder setBytes:&size length:sizeof(uint32_t) atIndex:1];
        dispatch_1d(encoder, relu, size);
    }

    void encode_dropout(id<MTLComputeCommandEncoder> encoder,
                        id<MTLBuffer> values,
                        id<MTLBuffer> mask,
                        uint32_t size) {
        [encoder setComputePipelineState:dropout];
        [encoder setBuffer:values offset:0 atIndex:0];
        [encoder setBuffer:mask offset:0 atIndex:1];
        [encoder setBytes:&size length:sizeof(uint32_t) atIndex:2];
        dispatch_1d(encoder, dropout, size);
    }

    void generate_dropout_masks(float dropout_rate) {
        const float keep_probability = 1.0f - dropout_rate;
        const float scale = 1.0f / keep_probability;
        std::bernoulli_distribution keep(keep_probability);

        for (size_t i = 0; i < host_dropout_masks.size(); ++i) {
            std::vector<float>& mask = host_dropout_masks[i];
            for (float& value : mask) {
                value = keep(dropout_rng) ? scale : 0.0f;
            }
            copy_to_buffer(dropout_masks[i], mask.data(), mask.size());
        }
    }

    void encode_forward(id<MTLComputeCommandEncoder> encoder,
                        bool training,
                        float dropout_rate) {
        for (size_t i = 0; i < kLayerCount; ++i) {
            encode_dense_forward(encoder, layers[i], activations[i], activations[i + 1]);
            if (i + 1 < kLayerCount) {
                encode_relu(encoder, activations[i + 1], layers[i].output_size);
                if (training && dropout_rate > 0.0f) {
                    encode_dropout(encoder,
                                   activations[i + 1],
                                   dropout_masks[i],
                                   layers[i].output_size);
                }
            }
        }
    }

    void encode_softmax_loss(id<MTLComputeCommandEncoder> encoder, uint32_t label) {
        const uint32_t output_size = kLayerSizes.back();
        [encoder setComputePipelineState:softmax_cross_entropy];
        [encoder setBuffer:activations.back() offset:0 atIndex:0];
        [encoder setBuffer:probabilities offset:0 atIndex:1];
        [encoder setBuffer:loss offset:0 atIndex:2];
        [encoder setBytes:&label length:sizeof(uint32_t) atIndex:3];
        [encoder setBytes:&output_size length:sizeof(uint32_t) atIndex:4];
        dispatch_1d(encoder, softmax_cross_entropy, 1);
    }

    void encode_output_delta(id<MTLComputeCommandEncoder> encoder, uint32_t label) {
        const uint32_t output_size = kLayerSizes.back();
        [encoder setComputePipelineState:output_delta];
        [encoder setBuffer:probabilities offset:0 atIndex:0];
        [encoder setBuffer:deltas.back() offset:0 atIndex:1];
        [encoder setBytes:&label length:sizeof(uint32_t) atIndex:2];
        [encoder setBytes:&output_size length:sizeof(uint32_t) atIndex:3];
        dispatch_1d(encoder, output_delta, output_size);
    }

    void encode_dense_input_delta(id<MTLComputeCommandEncoder> encoder,
                                  const LayerBuffers& layer,
                                  id<MTLBuffer> delta_out,
                                  id<MTLBuffer> delta_input) {
        [encoder setComputePipelineState:dense_input_delta];
        [encoder setBuffer:layer.weights offset:0 atIndex:0];
        [encoder setBuffer:delta_out offset:0 atIndex:1];
        [encoder setBuffer:delta_input offset:0 atIndex:2];
        [encoder setBytes:&layer.input_size length:sizeof(uint32_t) atIndex:3];
        [encoder setBytes:&layer.output_size length:sizeof(uint32_t) atIndex:4];
        dispatch_1d(encoder, dense_input_delta, layer.input_size);
    }

    void encode_relu_backward(id<MTLComputeCommandEncoder> encoder,
                              id<MTLBuffer> delta_activation,
                              id<MTLBuffer> activation,
                              id<MTLBuffer> delta_z,
                              uint32_t size) {
        [encoder setComputePipelineState:relu_backward];
        [encoder setBuffer:delta_activation offset:0 atIndex:0];
        [encoder setBuffer:activation offset:0 atIndex:1];
        [encoder setBuffer:delta_z offset:0 atIndex:2];
        [encoder setBytes:&size length:sizeof(uint32_t) atIndex:3];
        dispatch_1d(encoder, relu_backward, size);
    }

    void encode_relu_dropout_backward(id<MTLComputeCommandEncoder> encoder,id<MTLBuffer> delta_activation,
        id<MTLBuffer> activation,id<MTLBuffer> mask,
        id<MTLBuffer> delta_z,uint32_t size) {
        
        [encoder setComputePipelineState:relu_dropout_backward];
        [encoder setBuffer:delta_activation offset:0 atIndex:0];
        [encoder setBuffer:activation offset:0 atIndex:1];
        [encoder setBuffer:mask offset:0 atIndex:2];
        [encoder setBuffer:delta_z offset:0 atIndex:3];
        [encoder setBytes:&size length:sizeof(uint32_t) atIndex:4];
        dispatch_1d(encoder, relu_dropout_backward, size);
    }

    void encode_dense_backward(id<MTLComputeCommandEncoder> encoder, LayerBuffers& layer,
            id<MTLBuffer> delta_out,id<MTLBuffer> input_activation) {
        
        [encoder setComputePipelineState:dense_backward];
        [encoder setBuffer:delta_out offset:0 atIndex:0];
        [encoder setBuffer:input_activation offset:0 atIndex:1];
        [encoder setBuffer:layer.grad_weights offset:0 atIndex:2];
        [encoder setBuffer:layer.grad_bias offset:0 atIndex:3];
        [encoder setBytes:&layer.input_size length:sizeof(uint32_t) atIndex:4];
        [encoder setBytes:&layer.output_size length:sizeof(uint32_t) atIndex:5];

        const NSUInteger count =
            static_cast<NSUInteger>(layer.input_size) * layer.output_size + layer.output_size;
        dispatch_1d(encoder, dense_backward, count);
    }

    void encode_sgd_update(id<MTLComputeCommandEncoder> encoder, LayerBuffers& layer,
        float learning_rate) {

        const uint32_t total_weights = layer.input_size * layer.output_size;
        [encoder setComputePipelineState:sgd_update];
        [encoder setBuffer:layer.weights offset:0 atIndex:0];
        [encoder setBuffer:layer.bias offset:0 atIndex:1];
        [encoder setBuffer:layer.grad_weights offset:0 atIndex:2];
        [encoder setBuffer:layer.grad_bias offset:0 atIndex:3];
        [encoder setBytes:&learning_rate length:sizeof(float) atIndex:4];
        [encoder setBytes:&total_weights length:sizeof(uint32_t) atIndex:5];
        [encoder setBytes:&layer.output_size length:sizeof(uint32_t) atIndex:6];

        const NSUInteger count = static_cast<NSUInteger>(total_weights) + layer.output_size;
        dispatch_1d(encoder, sgd_update, count);
    }

    float train_sample(const float* image, uint8_t label, float learning_rate, float dropout_rate) {
        copy_to_buffer(activations.front(), image, kLayerSizes.front());
        if (dropout_rate > 0.0f) {
            generate_dropout_masks(dropout_rate);
        }

        id<MTLCommandBuffer> command_buffer = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];

        encode_forward(encoder, true, dropout_rate);
        encode_softmax_loss(encoder, static_cast<uint32_t>(label));
        encode_output_delta(encoder, static_cast<uint32_t>(label));

        for (int layer_index = static_cast<int>(kLayerCount) - 1; layer_index >= 0; --layer_index) {
            LayerBuffers& layer = layers[static_cast<size_t>(layer_index)];

            if (layer_index > 0) {
                encode_dense_input_delta(encoder,
                    layer,  deltas[static_cast<size_t>(layer_index)],
                    delta_inputs[static_cast<size_t>(layer_index)]);
            }

            encode_dense_backward(encoder,
                layer, deltas[static_cast<size_t>(layer_index)],
                activations[static_cast<size_t>(layer_index)]);
            encode_sgd_update(encoder, layer, learning_rate);

            if (layer_index > 0) {
                if (dropout_rate > 0.0f) {
                    encode_relu_dropout_backward(encoder,
                        delta_inputs[static_cast<size_t>(layer_index)],
                        activations[static_cast<size_t>(layer_index)],
                        dropout_masks[static_cast<size_t>(layer_index - 1)],
                        deltas[static_cast<size_t>(layer_index - 1)],
                        layer.input_size);
                } else {
                    encode_relu_backward(encoder,delta_inputs[static_cast<size_t>(layer_index)],
                        activations[static_cast<size_t>(layer_index)],deltas[static_cast<size_t>(layer_index - 1)],
                        layer.input_size);
                }
            }
        }

        [encoder endEncoding];
        [command_buffer commit];
        [command_buffer waitUntilCompleted];

        NSError* error = [command_buffer error];
        if (error) {
            throw std::runtime_error("Metal command failed: " + ns_error_message(error));
        }

        return *static_cast<float*>([loss contents]);
    }

    void augment_image(const float* source, float* target) {
        std::uniform_real_distribution<float> angle_dist(-kAugmentDegrees, kAugmentDegrees);
        std::uniform_real_distribution<float> translate_dist(-kAugmentTranslate, kAugmentTranslate);
        std::uniform_real_distribution<float> scale_dist(kAugmentMinScale, kAugmentMaxScale);
        std::uniform_real_distribution<float> shear_dist(-kAugmentShearDegrees, kAugmentShearDegrees);

        const float angle = angle_dist(augment_rng) * kPi / 180.0f;
        const float translate_x = translate_dist(augment_rng) * static_cast<float>(kImageWidth);
        const float translate_y = translate_dist(augment_rng) * static_cast<float>(kImageHeight);
        const float scale = scale_dist(augment_rng);
        const float shear = std::tan(shear_dist(augment_rng) * kPi / 180.0f);

        const float c = std::cos(angle);
        const float s = std::sin(angle);

        // Forward transform approximates torchvision RandomAffine:
        // centered_output = rotation * shear_x * scale * centered_input + translation.
        const float a00 = c * scale;
        const float a01 = (c * shear - s) * scale;
        const float a10 = s * scale;
        const float a11 = (s * shear + c) * scale;
        const float determinant = a00 * a11 - a01 * a10;

        const float inv00 = a11 / determinant;
        const float inv01 = -a01 / determinant;
        const float inv10 = -a10 / determinant;
        const float inv11 = a00 / determinant;

        const float center_x = (static_cast<float>(kImageWidth) - 1.0f) * 0.5f;
        const float center_y = (static_cast<float>(kImageHeight) - 1.0f) * 0.5f;

        for (uint32_t y = 0; y < kImageHeight; ++y) {
            for (uint32_t x = 0; x < kImageWidth; ++x) {
                const float out_x = static_cast<float>(x) - center_x - translate_x;
                const float out_y = static_cast<float>(y) - center_y - translate_y;

                const float in_x = inv00 * out_x + inv01 * out_y + center_x;
                const float in_y = inv10 * out_x + inv11 * out_y + center_y;
                target[y * kImageWidth + x] = sample_bilinear(source, in_x, in_y, kNormalizedBlack);
            }
        }
    }

    std::vector<float> forward_logits(const float* image) {
        copy_to_buffer(activations.front(), image, kLayerSizes.front());

        id<MTLCommandBuffer> command_buffer = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
        encode_forward(encoder, false, 0.0f);
        [encoder endEncoding];
        [command_buffer commit];
        [command_buffer waitUntilCompleted];

        NSError* error = [command_buffer error];
        if (error) {
            throw std::runtime_error("Metal command failed: " + ns_error_message(error));
        }

        return copy_from_buffer(activations.back(), kLayerSizes.back());
    }

    void save_model(const std::string& path) const {
        const std::filesystem::path output_path(path);
        if (output_path.has_parent_path()) {
            std::filesystem::create_directories(output_path.parent_path());
        }

        std::ofstream file(path, std::ios::binary);
        if (!file) {
            throw std::runtime_error("Could not open model file for writing: " + path);
        }

        file.write(kModelMagic, sizeof(kModelMagic));
        write_binary(file, kModelVersion);

        const uint32_t layer_count = static_cast<uint32_t>(kLayerCount);
        write_binary(file, layer_count);
        for (uint32_t size : kLayerSizes) {
            write_binary(file, size);
        }

        for (const LayerBuffers& layer : layers) {
            write_binary(file, layer.input_size);
            write_binary(file, layer.output_size);

            const size_t weight_count =
                static_cast<size_t>(layer.input_size) * layer.output_size;
            file.write(static_cast<const char*>([layer.weights contents]),
                       static_cast<std::streamsize>(weight_count * sizeof(float)));
            file.write(static_cast<const char*>([layer.bias contents]),
                       static_cast<std::streamsize>(layer.output_size * sizeof(float)));
            if (!file) {
                throw std::runtime_error("Could not write model parameters");
            }
        }
    }

    void load_model(const std::string& path) {
        std::ifstream file(path, std::ios::binary);
        if (!file) {
            throw std::runtime_error("Could not open model file for reading: " + path);
        }

        char magic[sizeof(kModelMagic)] = {};
        file.read(magic, sizeof(magic));
        if (std::memcmp(magic, kModelMagic, sizeof(kModelMagic)) != 0) {
            throw std::runtime_error("Invalid model file magic: " + path);
        }

        uint32_t version = 0;
        read_binary(file, version);
        if (version != kModelVersion) {
            throw std::runtime_error("Unsupported model file version");
        }

        uint32_t layer_count = 0;
        read_binary(file, layer_count);
        if (layer_count != kLayerCount) {
            throw std::runtime_error("Model layer count does not match this program");
        }

        for (uint32_t expected_size : kLayerSizes) {
            uint32_t file_size = 0;
            read_binary(file, file_size);
            if (file_size != expected_size) {
                throw std::runtime_error("Model architecture does not match this program");
            }
        }

        for (LayerBuffers& layer : layers) {
            uint32_t input_size = 0;
            uint32_t output_size = 0;
            read_binary(file, input_size);
            read_binary(file, output_size);
            if (input_size != layer.input_size || output_size != layer.output_size) {
                throw std::runtime_error("Layer shape mismatch in model file");
            }

            const size_t weight_count =
                static_cast<size_t>(layer.input_size) * layer.output_size;
            file.read(static_cast<char*>([layer.weights contents]),
                      static_cast<std::streamsize>(weight_count * sizeof(float)));
            file.read(static_cast<char*>([layer.bias contents]),
                      static_cast<std::streamsize>(layer.output_size * sizeof(float)));
            if (!file) {
                throw std::runtime_error("Unexpected end while reading model parameters");
            }

            std::memset([layer.grad_weights contents], 0, weight_count * sizeof(float));
            std::memset([layer.grad_bias contents], 0, layer.output_size * sizeof(float));
        }
    }
};

MLPMetal::MLPMetal(const std::string& metallib_path, uint32_t seed)
    : impl_(std::make_unique<Impl>(metallib_path, seed)) {}

MLPMetal::~MLPMetal() = default;

float MLPMetal::train_epoch(const MNISTDataset& dataset,
                            float learning_rate,
                            float dropout_rate,
                            bool augment_training,
                            size_t sample_limit,
                            size_t progress_interval) {
    const size_t limit = effective_limit(sample_limit, dataset.size());
    std::vector<size_t> sample_order(limit);
    std::iota(sample_order.begin(), sample_order.end(), size_t{0});
    std::shuffle(sample_order.begin(), sample_order.end(), impl_->order_rng);

    double loss_sum = 0.0;
    Timer timer;
    std::vector<float> augmented_image(kLayerSizes.front());

    for (size_t i = 0; i < limit; ++i) {
        const size_t sample_index = sample_order[i];
        const float* image = dataset.image_ptr(sample_index);
        if (augment_training) {
            impl_->augment_image(image, augmented_image.data());
            image = augmented_image.data();
        }

        const float loss = impl_->train_sample(image,
                    dataset.labels[sample_index],
                    learning_rate,
                    dropout_rate);
        loss_sum += static_cast<double>(loss);

        if (progress_interval > 0 && (i + 1) % progress_interval == 0) {
            print_progress(i + 1, limit, loss_sum, timer.seconds());
        }
    }

    return limit > 0 ? static_cast<float>(loss_sum / static_cast<double>(limit)) : 0.0f;
}

EvaluationResult MLPMetal::evaluate(const MNISTDataset& dataset, size_t sample_limit) {
    const size_t limit = effective_limit(sample_limit, dataset.size());
    EvaluationResult result;
    result.total = limit;

    for (size_t i = 0; i < limit; ++i) {
        const int predicted = predict(dataset.image_ptr(i));
        if (predicted == static_cast<int>(dataset.labels[i])) {
            ++result.correct;
        }
    }

    result.accuracy = limit > 0
        ? static_cast<float>(result.correct) / static_cast<float>(limit)
        : 0.0f;
    return result;
}

void MLPMetal::save_model(const std::string& path) const {
    impl_->save_model(path);
}

void MLPMetal::load_model(const std::string& path) {
    impl_->load_model(path);
}

int MLPMetal::predict(const float* image) {
    const std::vector<float> logits = predict_logits(image);
    return static_cast<int>(std::distance(logits.begin(),
        std::max_element(logits.begin(), logits.end())));
}

std::vector<float> MLPMetal::predict_logits(const float* image) {
    return impl_->forward_logits(image);
}
