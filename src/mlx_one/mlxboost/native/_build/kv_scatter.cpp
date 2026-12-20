// MLX extension API adaptation. Copyright © 2023-2025 Apple Inc. MIT; see ../MLX_LICENSE.txt.
#include "kv_scatter.h"

#include <algorithm>
#include <dlfcn.h>
#include <filesystem>
#include <limits>
#include <stdexcept>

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

auto scatter_pipeline(mx::Dtype dtype, mx::Stream s) {
  if (dtype != mx::float16 && dtype != mx::float32)
    throw std::invalid_argument("unsupported_dtype: expected float16 or float32 KV");
  if (s.device.type != mx::Device::gpu)
    throw std::invalid_argument("unsupported_stream: GPU stream required");
  auto& dev = mx::metal::device(s.device);
  auto lib = dev.get_library("mlxboost", library_dir());
  return dev.get_kernel(dtype == mx::float16 ? "mlxboost_kv_scatter_f16"
                                             : "mlxboost_kv_scatter_f32",
                        lib);
}

[[noreturn]] void no_scatter_transform() {
  throw std::invalid_argument("MLXBoost kv_scatter is inference-only: grad/vjp/jvp/vmap unsupported");
}
}  // namespace

void validate_batch_descriptor(const BatchDescriptor& descriptor, int batch, int width,
                               int kv_heads, int head_dim, int history) {
  if (batch < 1 || width < 1 || kv_heads < 1 || head_dim < 1 || history < 0)
    throw std::invalid_argument("invalid batch descriptor dimensions");
  if (descriptor.layer_count < 1)
    throw std::invalid_argument("batch descriptor requires at least one layer");
  if (descriptor.kv_heads != kv_heads || descriptor.head_dim != head_dim ||
      descriptor.width != width || descriptor.history != history)
    throw std::invalid_argument("batch descriptor shape mismatch");
  const auto size = static_cast<size_t>(batch);
  if (descriptor.row_indices.size() != size || descriptor.logical_positions.size() != size ||
      descriptor.valid_lengths.size() != size ||
      descriptor.destination_offsets.size() != size ||
      descriptor.request_generations.size() != size)
    throw std::invalid_argument("batch descriptor row arrays must match batch size");
  std::vector<int> seen(batch, 0);
  for (size_t row = 0; row < size; ++row) {
    const int index = descriptor.row_indices[row];
    if (index < 0 || index >= batch || seen[index])
      throw std::invalid_argument("batch descriptor row indices must be unique and in range");
    seen[index] = 1;
    if (descriptor.logical_positions[row] < 0 || descriptor.destination_offsets[row] < 0)
      throw std::invalid_argument("batch descriptor positions and offsets must be nonnegative");
    if (descriptor.valid_lengths[row] < 0 || descriptor.valid_lengths[row] > width - history)
      throw std::invalid_argument("batch descriptor valid length exceeds batch width");
    if (descriptor.logical_positions[row] != descriptor.destination_offsets[row])
      throw std::invalid_argument("dense batch descriptor logical position must match offset");
  }
}

mx::array kv_scatter(const mx::array& delta, const std::vector<mx::array>& destinations,
                     const BatchDescriptor& descriptor, mx::StreamOrDevice stream) {
  auto s = mx::to_stream(stream);
  if (s.device.type != mx::Device::gpu)
    throw std::invalid_argument("unsupported_stream: use MLX reference on CPU");
  if (delta.ndim() != 4)
    throw std::invalid_argument("unsupported_shape: packed KV delta must be rank four");
  if (delta.dtype() != mx::float16 && delta.dtype() != mx::float32)
    throw std::invalid_argument("unsupported_dtype: packed KV delta must be float16 or float32");
  if (!delta.flags().row_contiguous)
    throw std::invalid_argument("unsupported_layout: packed KV delta must be row contiguous");
  const int batch = delta.shape(0);
  const int kv_heads = delta.shape(1);
  const int width = delta.shape(2);
  const int head_dim = delta.shape(3);
  validate_batch_descriptor(descriptor, batch, width, kv_heads, head_dim, descriptor.history);
  if (destinations.size() != static_cast<size_t>(batch))
    throw std::invalid_argument("kv_scatter requires one destination per row");
  for (int row = 0; row < batch; ++row) {
    const int required = descriptor.destination_offsets[row] + descriptor.valid_lengths[row];
    const auto& dest = destinations[static_cast<size_t>(row)];
    if (dest.ndim() != 4 || dest.dtype() != delta.dtype() || !dest.flags().row_contiguous ||
        dest.shape(0) != 1 || dest.shape(1) != kv_heads || dest.shape(3) != head_dim ||
        dest.shape(2) < required)
      throw std::invalid_argument("invalid kv_scatter destination layout or capacity");
  }
  std::vector<mx::array> inputs;
  inputs.reserve(1 + destinations.size());
  inputs.push_back(delta);
  inputs.insert(inputs.end(), destinations.begin(), destinations.end());
  return mx::array({1}, mx::int32, std::make_shared<KvScatter>(s, descriptor), inputs);
}

void KvScatter::eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) {
  throw std::invalid_argument("unsupported_stream: MLXBoost kv_scatter requires GPU");
}

void KvScatter::eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) {
  const auto& delta = inputs[0];
  auto& out = outputs[0];
  if (!delta.flags().row_contiguous)
    throw std::invalid_argument("unsupported_layout: realized KV delta is not row contiguous");
  out.set_data(mx::allocator::malloc(out.nbytes()));
  auto kernel = scatter_pipeline(delta.dtype(), stream());
  auto& enc = mx::metal::get_command_encoder(stream());
  enc.set_compute_pipeline_state(kernel);
  enc.set_input_array(delta, 0);
  enc.set_output_array(out, 9);
  const int batch = delta.shape(0);
  const int kv_heads = delta.shape(1);
  const int width = delta.shape(2);
  const int head_dim = delta.shape(3);
  const uint32_t heads_u = static_cast<uint32_t>(kv_heads);
  const uint32_t width_u = static_cast<uint32_t>(width);
  const uint32_t dim_u = static_cast<uint32_t>(head_dim);
  const uint32_t source_u = static_cast<uint32_t>(descriptor_.history);
  const uint32_t columns = static_cast<uint32_t>(kv_heads * head_dim);
  const uint32_t threads = std::min<uint32_t>(256, columns);
  for (int row = 0; row < batch; ++row) {
    const int valid = descriptor_.valid_lengths[row];
    if (valid <= 0) continue;
    const uint32_t row_u = static_cast<uint32_t>(descriptor_.row_indices[row]);
    const uint32_t valid_u = static_cast<uint32_t>(valid);
    const uint32_t offset_u = static_cast<uint32_t>(descriptor_.destination_offsets[row]);
    const auto& dest = inputs[1 + static_cast<size_t>(row)];
    if (!dest.flags().row_contiguous)
      throw std::invalid_argument("unsupported_layout: realized KV destination is not contiguous");
    const uint32_t capacity_u = static_cast<uint32_t>(dest.shape(2));
    enc.set_input_array(dest, 1);
    enc.set_bytes(row_u, 2);
    enc.set_bytes(valid_u, 3);
    enc.set_bytes(offset_u, 4);
    enc.set_bytes(heads_u, 5);
    enc.set_bytes(width_u, 6);
    enc.set_bytes(dim_u, 7);
    enc.set_bytes(capacity_u, 8);
    enc.set_bytes(source_u, 10);
    enc.dispatch_threads(MTL::Size(columns, valid_u, 1), MTL::Size(threads, 1, 1));
  }
}

std::vector<mx::array> KvScatter::jvp(const std::vector<mx::array>&,
                                      const std::vector<mx::array>&,
                                      const std::vector<int>&) {
  no_scatter_transform();
}
std::vector<mx::array> KvScatter::vjp(const std::vector<mx::array>&,
                                      const std::vector<mx::array>&,
                                      const std::vector<int>&,
                                      const std::vector<mx::array>&) {
  no_scatter_transform();
}
std::pair<std::vector<mx::array>, std::vector<int>> KvScatter::vmap(
    const std::vector<mx::array>&, const std::vector<int>&) {
  no_scatter_transform();
}
bool KvScatter::is_equivalent(const mx::Primitive& other) const {
  const auto& rhs = static_cast<const KvScatter&>(other);
  return descriptor_.row_indices == rhs.descriptor_.row_indices &&
         descriptor_.logical_positions == rhs.descriptor_.logical_positions &&
         descriptor_.valid_lengths == rhs.descriptor_.valid_lengths &&
         descriptor_.destination_offsets == rhs.descriptor_.destination_offsets &&
         descriptor_.request_generations == rhs.descriptor_.request_generations &&
         descriptor_.layer_count == rhs.descriptor_.layer_count &&
         descriptor_.kv_heads == rhs.descriptor_.kv_heads &&
         descriptor_.head_dim == rhs.descriptor_.head_dim &&
         descriptor_.width == rhs.descriptor_.width &&
         descriptor_.history == rhs.descriptor_.history;
}

}  // namespace mlxboost
