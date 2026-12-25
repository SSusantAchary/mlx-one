// Fused residual add + RMSNorm host launch. Author: Susant Achary.
// MLX allocator/encoder API adaptation. Apple MLX MIT notice in ../MLX_LICENSE.txt.
#include "residual_rms_norm.h"
#include <dlfcn.h>
#include <filesystem>
#include <limits>
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/utils.h"

namespace mlxboost {
namespace {
std::string library_dir() {
  Dl_info info;
  if (!dladdr(reinterpret_cast<void*>(&library_dir), &info))
    throw std::runtime_error("MLXBoost cannot locate its bundled Metal library");
  return std::filesystem::path(info.dli_fname).parent_path().string();
}
auto pipeline(mx::Dtype dtype, mx::Stream s) {
  if (dtype != mx::float16 && dtype != mx::bfloat16 && dtype != mx::float32)
    throw std::invalid_argument("unsupported_dtype: expected float16, bfloat16 or float32");
  auto& dev = mx::metal::device(s.device);
  auto lib = dev.get_library("mlxboost", library_dir());
  const char* name = dtype == mx::float16 ? "mlxboost_residual_rms_norm_f16"
      : dtype == mx::bfloat16 ? "mlxboost_residual_rms_norm_bf16"
      : "mlxboost_residual_rms_norm_f32";
  return dev.get_kernel(name, lib);
}
auto pair_pipeline(mx::Dtype dtype, mx::Stream s) {
  if (dtype != mx::float16 && dtype != mx::bfloat16 && dtype != mx::float32)
    throw std::invalid_argument("unsupported_dtype: expected float16, bfloat16 or float32");
  auto& dev = mx::metal::device(s.device);
  auto lib = dev.get_library("mlxboost", library_dir());
  const char* name = dtype == mx::float16 ? "mlxboost_residual_rms_norm_pair_f16"
      : dtype == mx::bfloat16 ? "mlxboost_residual_rms_norm_pair_bf16"
      : "mlxboost_residual_rms_norm_pair_f32";
  return dev.get_kernel(name, lib);
}
[[noreturn]] void no_transform() {
  throw std::invalid_argument(
      "MLXBoost residual RMSNorm is inference-only: grad/vjp/jvp/vmap unsupported");
}

bool has_realized_strides(const mx::array& value) {
  return value.status() != mx::array::Status::unscheduled;
}

mx::array contiguous_operand(const mx::array& value, mx::Stream stream) {
  // Lazy views may report placeholder flags until their primitive is scheduled.
  // Let MLX resolve and pack the view on the same stream without synchronizing.
  return has_realized_strides(value) ? value : mx::contiguous(value, false, stream);
}
}

int residual_rms_norm_max_threads(mx::Dtype dtype, mx::StreamOrDevice stream) {
  auto s = mx::to_stream(stream);
  if (s.device.type != mx::Device::gpu)
    throw std::invalid_argument("unsupported_stream: GPU stream required");
  return static_cast<int>(pipeline(dtype, s)->maxTotalThreadsPerThreadgroup());
}

void validate(const mx::array& x, const mx::array& residual, const mx::array& weight,
              int threads) {
  if (x.is_tracer() || residual.is_tracer() || weight.is_tracer())
    no_transform();
  if (x.dtype() != residual.dtype() || x.dtype() != weight.dtype() ||
      (x.dtype() != mx::float16 && x.dtype() != mx::bfloat16 && x.dtype() != mx::float32))
    throw std::invalid_argument(
        "unsupported_dtype: matching float16/bfloat16/float32 required");
  if (x.ndim() < 1 || x.shape() != residual.shape())
    throw std::invalid_argument("unsupported_shape: x and residual must share shape");
  if (weight.ndim() != 1 || weight.shape(0) != x.shape(-1))
    throw std::invalid_argument("unsupported_shape: weight must match the last axis");
  if (x.size() > std::numeric_limits<uint32_t>::max())
    throw std::invalid_argument("unsupported_shape: <= UINT32_MAX elements");
  for (const auto* value : {&x, &residual, &weight})
    if (has_realized_strides(*value) && !value->flags().row_contiguous)
      throw std::invalid_argument("unsupported_layout: row contiguous arrays required");
  if (threads != 64 && threads != 128 && threads != 256)
    throw std::invalid_argument("unsupported_configuration: threadgroup must be 64,128,256");
}

mx::array residual_rms_norm(const mx::array& x, const mx::array& residual,
                            const mx::array& weight, float eps, int threads,
                            mx::StreamOrDevice stream) {
  auto s = mx::to_stream(stream);
  if (s.device.type != mx::Device::gpu)
    throw std::invalid_argument("unsupported_stream: use MLX reference for CPU");
  validate(x, residual, weight, threads);
  return mx::array(x.shape(), x.dtype(), std::make_shared<ResidualRmsNorm>(s, eps, threads),
                   {contiguous_operand(x, s), contiguous_operand(residual, s),
                    contiguous_operand(weight, s)});
}

std::vector<mx::array> residual_rms_norm_pair(
    const mx::array& x, const mx::array& residual, const mx::array& weight, float eps,
    int threads, mx::StreamOrDevice stream, std::shared_ptr<ResidualRmsNormTrace> trace) {
  auto s = mx::to_stream(stream);
  if (s.device.type != mx::Device::gpu)
    throw std::invalid_argument("unsupported_stream: use MLX reference for CPU");
  validate(x, residual, weight, threads);
  auto prim = std::make_shared<ResidualRmsNormPair>(s, eps, threads, std::move(trace));
  return mx::array::make_arrays({x.shape(), x.shape()}, {x.dtype(), x.dtype()}, prim,
                                {contiguous_operand(x, s), contiguous_operand(residual, s),
                                 contiguous_operand(weight, s)});
}

void ResidualRmsNorm::eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) {
  throw std::invalid_argument("unsupported_stream: MLXBoost residual RMSNorm requires GPU");
}
void ResidualRmsNorm::eval_gpu(const std::vector<mx::array>& inputs,
                               std::vector<mx::array>& outputs) {
  const auto& x = inputs[0];
  const auto& residual = inputs[1];
  const auto& weight = inputs[2];
  auto& out = outputs[0];
  // The inputs should already be contiguous after graph evaluation.
  if (!x.flags().row_contiguous || !residual.flags().row_contiguous ||
      !weight.flags().row_contiguous)
    throw std::invalid_argument("unsupported_layout: realized input is not row contiguous");
  out.set_data(mx::allocator::malloc(out.nbytes()));
  if (!out.size()) return;
  auto kernel = pipeline(out.dtype(), stream());
  if (threads_ > static_cast<int>(kernel->maxTotalThreadsPerThreadgroup()))
    throw std::invalid_argument("unsupported_configuration: device threadgroup limit");
  auto& enc = mx::metal::get_command_encoder(stream());
  enc.set_compute_pipeline_state(kernel);
  enc.set_input_array(x, 0);
  enc.set_input_array(residual, 1);
  enc.set_input_array(weight, 2);
  enc.set_output_array(out, 3);
  enc.set_bytes(eps_, 4);
  uint32_t axis_size = static_cast<uint32_t>(x.shape(-1));
  enc.set_bytes(axis_size, 5);
  size_t rows = out.size() / axis_size;
  enc.dispatch_threadgroups(MTL::Size(rows, 1, 1), MTL::Size(threads_, 1, 1));
}
std::vector<mx::array> ResidualRmsNorm::jvp(const std::vector<mx::array>&,
                                            const std::vector<mx::array>&,
                                            const std::vector<int>&) { no_transform(); }
std::vector<mx::array> ResidualRmsNorm::vjp(const std::vector<mx::array>&,
                                            const std::vector<mx::array>&,
                                            const std::vector<int>&,
                                            const std::vector<mx::array>&) { no_transform(); }
std::pair<std::vector<mx::array>, std::vector<int>> ResidualRmsNorm::vmap(
    const std::vector<mx::array>&, const std::vector<int>&) { no_transform(); }
bool ResidualRmsNorm::is_equivalent(const mx::Primitive& other) const {
  const auto& rhs = static_cast<const ResidualRmsNorm&>(other);
  return eps_ == rhs.eps_ && threads_ == rhs.threads_;
}

std::vector<mx::Shape> ResidualRmsNormPair::output_shapes(
    const std::vector<mx::array>& inputs) {
  return {inputs[0].shape(), inputs[0].shape()};
}
void ResidualRmsNormPair::eval_cpu(const std::vector<mx::array>&,
                                   std::vector<mx::array>&) {
  throw std::invalid_argument("unsupported_stream: MLXBoost residual RMSNorm requires GPU");
}
void ResidualRmsNormPair::eval_gpu(const std::vector<mx::array>& inputs,
                                   std::vector<mx::array>& outputs) {
  const auto& x = inputs[0];
  const auto& residual = inputs[1];
  const auto& weight = inputs[2];
  auto& residual_out = outputs[0];
  auto& normed_out = outputs[1];
  if (!x.flags().row_contiguous || !residual.flags().row_contiguous ||
      !weight.flags().row_contiguous)
    throw std::invalid_argument("unsupported_layout: realized input is not row contiguous");
  residual_out.set_data(mx::allocator::malloc(residual_out.nbytes()));
  normed_out.set_data(mx::allocator::malloc(normed_out.nbytes()));
  if (!residual_out.size()) return;
  auto kernel = pair_pipeline(residual_out.dtype(), stream());
  if (threads_ > static_cast<int>(kernel->maxTotalThreadsPerThreadgroup()))
    throw std::invalid_argument("unsupported_configuration: device threadgroup limit");
  auto& enc = mx::metal::get_command_encoder(stream());
  enc.set_compute_pipeline_state(kernel);
  enc.set_input_array(x, 0);
  enc.set_input_array(residual, 1);
  enc.set_input_array(weight, 2);
  enc.set_output_array(residual_out, 3);
  enc.set_output_array(normed_out, 4);
  enc.set_bytes(eps_, 5);
  uint32_t axis_size = static_cast<uint32_t>(x.shape(-1));
  enc.set_bytes(axis_size, 6);
  size_t rows = residual_out.size() / axis_size;
  enc.dispatch_threadgroups(MTL::Size(rows, 1, 1), MTL::Size(threads_, 1, 1));
  if (trace_) trace_->dispatches.fetch_add(1, std::memory_order_relaxed);
}
std::vector<mx::array> ResidualRmsNormPair::jvp(const std::vector<mx::array>&,
                                                const std::vector<mx::array>&,
                                                const std::vector<int>&) { no_transform(); }
std::vector<mx::array> ResidualRmsNormPair::vjp(const std::vector<mx::array>&,
                                                const std::vector<mx::array>&,
                                                const std::vector<int>&,
                                                const std::vector<mx::array>&) { no_transform(); }
std::pair<std::vector<mx::array>, std::vector<int>> ResidualRmsNormPair::vmap(
    const std::vector<mx::array>&, const std::vector<int>&) { no_transform(); }
bool ResidualRmsNormPair::is_equivalent(const mx::Primitive& other) const {
  const auto& rhs = static_cast<const ResidualRmsNormPair&>(other);
  return eps_ == rhs.eps_ && threads_ == rhs.threads_ && trace_.get() == rhs.trace_.get();
}
}  // namespace mlxboost
