#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include "mlx/allocator.h"
#include "mlx/backend/metal/device.h"
#include "mlx/primitives.h"

namespace nb = nanobind;
namespace mx = mlx::core;
using Arrays = std::vector<mx::array>;

namespace partitioned_head {

constexpr int Rows = 8, Hidden = 2560, Vocab = 259840, Tile = 32;

struct Pipelines {
    id<MTLComputePipelineState> prepare, prefix, floor, tail, reduce;
    id<MTLComputePipelineState> hint_scores, hint_floor, fused, fused_reduce;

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
            prefix = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"project_prefix"] error:&error];
            if (!prefix) throw std::runtime_error(error.localizedDescription.UTF8String);
            floor = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"find_floor"] error:&error];
            if (!floor) throw std::runtime_error(error.localizedDescription.UTF8String);
            tail = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"project_tail"] error:&error];
            if (!tail) throw std::runtime_error(error.localizedDescription.UTF8String);
            reduce = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"reduce_choices"] error:&error];
            if (!reduce) throw std::runtime_error(error.localizedDescription.UTF8String);
            hint_scores = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"score_hints"] error:&error];
            if (!hint_scores) throw std::runtime_error(error.localizedDescription.UTF8String);
            hint_floor = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"reduce_hint_floor"] error:&error];
            if (!hint_floor) throw std::runtime_error(error.localizedDescription.UTF8String);
            fused = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"project_fused"] error:&error];
            if (!fused) throw std::runtime_error(error.localizedDescription.UTF8String);
            fused_reduce = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"reduce_fused_choices"] error:&error];
            if (!fused_reduce) throw std::runtime_error(error.localizedDescription.UTF8String);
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
        const bool hinted = inputs.size() == 8;
        mx::array tiles({Vocab / (hinted ? Tile : 16), Rows, 2, 2}, mx::uint32, nullptr, {});
        tiles.set_data(mx::allocator::malloc(tiles.nbytes()));
        outputs[0].set_data(mx::allocator::malloc(outputs[0].nbytes()));
        mx::array half({Rows, Hidden}, mx::float16, nullptr, {});
        half.set_data(mx::allocator::malloc(half.nbytes()));
        mx::array guard({Rows, 4}, mx::uint32, nullptr, {});
        guard.set_data(mx::allocator::malloc(guard.nbytes()));
        mx::array floors({Rows}, mx::float32, nullptr, {});
        floors.set_data(mx::allocator::malloc(floors.nbytes()));
        auto& encoder = mx::metal::get_command_encoder(stream());
        encoder.set_compute_pipeline_state((__bridge MTL::ComputePipelineState*)kernels_->prepare);
        encoder.set_input_array(inputs[0], 0);
        encoder.set_output_array(half, 1);
        encoder.set_output_array(guard, 2);
        encoder.set_bytes(live_rows, 3);
        encoder.set_input_array(inputs[6], 4);
        encoder.dispatch_threadgroups({Rows, 1, 1}, {128, 1, 1});
        if (hinted) {
            const uint32_t hint_count = inputs[7].shape(0);
            mx::array scores({static_cast<int>(hint_count), Rows}, mx::float32, nullptr, {});
            scores.set_data(mx::allocator::malloc(scores.nbytes()));
            encoder.set_compute_pipeline_state((__bridge MTL::ComputePipelineState*)kernels_->hint_scores);
            encoder.set_input_array(half,0);
            encoder.set_input_array(inputs[1],1);
            encoder.set_input_array(inputs[2],2);
            encoder.set_input_array(inputs[3],3);
            encoder.set_input_array(inputs[4],4);
            encoder.set_input_array(inputs[7],5);
            encoder.set_output_array(scores,6);
            encoder.dispatch_threadgroups({hint_count/4,1,1},{128,1,1});
            encoder.set_compute_pipeline_state((__bridge MTL::ComputePipelineState*)kernels_->hint_floor);
            encoder.set_input_array(scores,0);
            encoder.set_input_array(guard,1);
            encoder.set_output_array(floors,2);
            encoder.set_bytes(hint_count,3);
            encoder.dispatch_threadgroups({Rows,1,1},{128,1,1});
            encoder.set_compute_pipeline_state((__bridge MTL::ComputePipelineState*)kernels_->fused);
            encoder.set_input_array(half,0);
            encoder.set_input_array(inputs[1],1);
            encoder.set_input_array(inputs[2],2);
            encoder.set_input_array(inputs[3],3);
            encoder.set_input_array(inputs[4],4);
            encoder.set_input_array(floors,5);
            encoder.set_input_array(inputs[5],6);
            encoder.set_input_array(guard,7);
            encoder.set_output_array(tiles,8);
            encoder.dispatch_threadgroups({Vocab/Tile,1,1},{32,1,1});
            encoder.add_temporary(std::move(scores));
        } else {
            mx::array partial_scores({Vocab, Rows}, mx::float32, nullptr, {});
            partial_scores.set_data(mx::allocator::malloc(partial_scores.nbytes()));
            mx::array winners({Vocab / Tile, Rows, 2}, mx::uint32, nullptr, {});
            winners.set_data(mx::allocator::malloc(winners.nbytes()));
            encoder.set_compute_pipeline_state((__bridge MTL::ComputePipelineState*)kernels_->prefix);
            encoder.set_input_array(half, 0);
            encoder.set_input_array(inputs[1], 1);
            encoder.set_output_array(partial_scores, 2);
            encoder.set_input_array(inputs[2], 3);
            encoder.set_output_array(winners, 4);
            encoder.dispatch_threadgroups({Vocab / Tile, 1, 1}, {32, 1, 1});
            encoder.set_compute_pipeline_state((__bridge MTL::ComputePipelineState*)kernels_->floor);
            encoder.set_input_array(winners, 0);
            encoder.set_input_array(half, 1);
            encoder.set_input_array(inputs[3], 2);
            encoder.set_input_array(inputs[4], 3);
            encoder.set_input_array(guard, 4);
            encoder.set_output_array(floors, 5);
            encoder.dispatch_threadgroups({live_rows, 1, 1}, {128, 1, 1});
            encoder.set_compute_pipeline_state((__bridge MTL::ComputePipelineState*)kernels_->tail);
            encoder.set_input_array(half, 0);
            encoder.set_input_array(inputs[3], 1);
            encoder.set_output_array(tiles, 2);
            encoder.set_input_array(inputs[4], 3);
            encoder.set_input_array(partial_scores, 4);
            encoder.set_input_array(floors, 5);
            encoder.set_input_array(inputs[5], 6);
            encoder.set_input_array(guard, 7);
            encoder.set_bytes(live_rows, 8);
            encoder.dispatch_threadgroups({Vocab / Tile, 1, 1}, {64, 1, 1});
            encoder.add_temporary(std::move(partial_scores));
            encoder.add_temporary(std::move(winners));
        }
        encoder.set_compute_pipeline_state((__bridge MTL::ComputePipelineState*)(hinted ? kernels_->fused_reduce : kernels_->reduce));
        encoder.set_input_array(tiles, 0);
        encoder.set_output_array(outputs[0], 1);
        encoder.set_input_array(guard, 2);
        encoder.dispatch_threadgroups({live_rows, 1, 1}, {128, 1, 1});
        encoder.add_temporary(std::move(tiles));
        encoder.add_temporary(std::move(floors));
        encoder.add_temporary(std::move(half));
        encoder.add_temporary(std::move(guard));
    }

private:
    std::shared_ptr<Pipelines> kernels_;
};

class CompactHead {
public:
    explicit CompactHead(const std::string& shader) : kernels_(std::make_shared<Pipelines>(shader)) {}

    mx::array score(const mx::array& x, const mx::array& first, const mx::array& first_scales,
                    const mx::array& rest, const mx::array& rest_scales, const mx::array& norms,
                    const mx::array& order, const std::optional<mx::array>& hints) const {
        if (x.ndim()!=2 || x.shape(0)<6 || x.shape(0)>Rows || x.shape(1)!=Hidden || x.dtype()!=mx::bfloat16 ||
            first.shape() != mx::Shape{Vocab, 512} || first.dtype() != mx::uint32 ||
            first_scales.shape() != mx::Shape{Vocab, 64} || first_scales.dtype() != mx::uint8 ||
            rest.shape() != mx::Shape{Vocab, 128} || rest.dtype() != mx::uint32 ||
            rest_scales.shape() != mx::Shape{Vocab, 16} || rest_scales.dtype() != mx::uint8 ||
            norms.shape() != mx::Shape{Vocab} || norms.dtype() != mx::float32 ||
            order.shape() != mx::Shape{80} || order.dtype() != mx::uint16) {
            throw std::invalid_argument("Invalid partitioned MXFP8 inputs");
        }
        Arrays inputs{x, first, first_scales, rest, rest_scales, norms, order};
        if (hints) {
            if (x.shape(0) != Rows || hints->ndim() != 1 || hints->dtype() != mx::uint32
                || (hints->shape(0) != 32 && hints->shape(0) != 80))
                throw std::invalid_argument("Invalid MXFP8 verification hints");
            inputs.push_back(*hints);
        }
        return mx::array::make_arrays({{x.shape(0)}}, {mx::uint32},
            std::make_shared<CompactHeadPrimitive>(mx::default_stream(mx::Device(mx::Device::gpu)), kernels_),
            inputs)[0];
    }

private:
    std::shared_ptr<Pipelines> kernels_;
};

} // namespace partitioned_head

NB_MODULE(_partitioned_head, module) {
    using partitioned_head::CompactHead;
    nb::class_<CompactHead>(module, "CompactHead")
        .def(nb::init<const std::string&>())
        .def("score", &CompactHead::score);
}
