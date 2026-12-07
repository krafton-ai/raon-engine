#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <memory>
#include <stdexcept>
#include <vector>
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include "mlx/allocator.h"
#include "mlx/backend/metal/device.h"
#include "mlx/primitives.h"

namespace nb = nanobind;
namespace mx = mlx::core;
using Arrays = std::vector<mx::array>;

constexpr int Rows = 8, Hidden = 2560, Vocab = 259840, Tile = 32;

struct Pipelines {
    id<MTLComputePipelineState> prepare, project, reduce;

    explicit Pipelines(const std::string& shader) {
        @autoreleasepool {
            auto* native = mx::metal::device(mx::Device(mx::Device::gpu)).mtl_device();
            auto device = (__bridge id<MTLDevice>)native;
            auto source = [[NSString alloc] initWithBytes:shader.data() length:shader.size()
                                                 encoding:NSUTF8StringEncoding];
            auto options = [MTLCompileOptions new];
            options.languageVersion = MTLLanguageVersion4_1;
            NSError* error = nil;
            auto library = [device newLibraryWithSource:source options:options error:&error];
            if (!library) throw std::runtime_error(error.localizedDescription.UTF8String);
            prepare = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"prepare_input"] error:&error];
            if (!prepare) throw std::runtime_error(error.localizedDescription.UTF8String);
            project = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"project"] error:&error];
            if (!project) throw std::runtime_error(error.localizedDescription.UTF8String);
            reduce = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"reduce_choices"] error:&error];
            if (!reduce) throw std::runtime_error(error.localizedDescription.UTF8String);
        }
    }
};

class CompactHeadPrimitive final : public mx::Primitive {
public:
    CompactHeadPrimitive(mx::Stream stream, std::shared_ptr<Pipelines> kernels)
        : mx::Primitive(stream), kernels_(std::move(kernels)) {}

    const char* name() const override { return "RaonCompactMXFP8Head"; }

    void eval_cpu(const Arrays&, Arrays&) override {
        throw std::runtime_error("The compact MXFP8 head requires Metal");
    }

    void eval_gpu(const Arrays& inputs, Arrays& outputs) override {
        const uint32_t live_rows = inputs[0].shape(0);
        mx::array tiles({Vocab / Tile, Rows, 2, 2}, mx::uint32, nullptr, {});
        tiles.set_data(mx::allocator::malloc(tiles.nbytes()));
        outputs[0].set_data(mx::allocator::malloc(outputs[0].nbytes()));
        mx::array half({Rows, Hidden}, mx::float16, nullptr, {});
        half.set_data(mx::allocator::malloc(half.nbytes()));
        mx::array guard({Rows, 3}, mx::uint32, nullptr, {});
        guard.set_data(mx::allocator::malloc(guard.nbytes()));
        auto& encoder = mx::metal::get_command_encoder(stream());
        encoder.set_compute_pipeline_state((__bridge MTL::ComputePipelineState*)kernels_->prepare);
        encoder.set_input_array(inputs[0], 0);
        encoder.set_output_array(half, 1);
        encoder.set_output_array(guard, 2);
        encoder.set_bytes(live_rows, 3);
        encoder.dispatch_threadgroups({Rows, 1, 1}, {128, 1, 1});
        encoder.set_compute_pipeline_state((__bridge MTL::ComputePipelineState*)kernels_->project);
        encoder.set_input_array(half, 0);
        encoder.set_input_array(inputs[1], 1);
        encoder.set_output_array(tiles, 2);
        encoder.set_input_array(inputs[2], 3);
        encoder.dispatch_threadgroups({Vocab / Tile, 1, 1}, {32, 1, 1});
        encoder.set_compute_pipeline_state((__bridge MTL::ComputePipelineState*)kernels_->reduce);
        encoder.set_input_array(tiles, 0);
        encoder.set_output_array(outputs[0], 1);
        encoder.set_input_array(guard, 2);
        encoder.dispatch_threadgroups({live_rows, 1, 1}, {128, 1, 1});
        encoder.add_temporary(std::move(tiles));
        encoder.add_temporary(std::move(half));
        encoder.add_temporary(std::move(guard));
    }

private:
    std::shared_ptr<Pipelines> kernels_;
};

class CompactHead {
public:
    explicit CompactHead(const std::string& shader) : kernels_(std::make_shared<Pipelines>(shader)) {}

    mx::array score(const mx::array& x, const mx::array& weight, const mx::array& scales) const {
        if (x.ndim() != 2 || x.shape(0) < 6 || x.shape(0) > Rows
            || x.shape(1) != Hidden || x.dtype() != mx::bfloat16
            || weight.shape() != mx::Shape{Vocab, Hidden / 4} || weight.dtype() != mx::uint32
            || scales.shape() != mx::Shape{Vocab, Hidden / 32} || scales.dtype() != mx::uint8) {
            throw std::invalid_argument("Invalid compact MXFP8 projection inputs");
        }
        return mx::array::make_arrays({{x.shape(0)}}, {mx::uint32},
            std::make_shared<CompactHeadPrimitive>(mx::default_stream(mx::Device(mx::Device::gpu)), kernels_),
            {x, weight, scales})[0];
    }

private:
    std::shared_ptr<Pipelines> kernels_;
};

NB_MODULE(_greedy_head, module) {
    nb::class_<CompactHead>(module, "CompactHead")
        .def(nb::init<const std::string&>())
        .def("score", &CompactHead::score);
}
