// MLX extension API adaptation. Copyright © 2023-2025 Apple Inc. MIT; see ../MLX_LICENSE.txt.
#pragma once

#include <cstdint>
#include <vector>

#include "axpby.h"

namespace mlxboost {

struct BatchDescriptor {
  std::vector<int> row_indices;
  std::vector<int> logical_positions;
  std::vector<int> valid_lengths;
  std::vector<int> destination_offsets;
  std::vector<uint64_t> request_generations;
  int layer_count = 0;
  int kv_heads = 0;
  int head_dim = 0;
  int width = 0;
  int history = 0;
};

void validate_batch_descriptor(const BatchDescriptor& descriptor, int batch, int width,
                               int kv_heads, int head_dim, int history);

mx::array kv_scatter(const mx::array& delta, const std::vector<mx::array>& destinations,
                     const BatchDescriptor& descriptor, mx::StreamOrDevice stream);

class KvScatter final : public mx::Primitive {
 public:
  KvScatter(mx::Stream s, BatchDescriptor descriptor)
      : Primitive(s), descriptor_(std::move(descriptor)) {}
  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override;
  void eval_gpu(const std::vector<mx::array>&, std::vector<mx::array>&) override;
  std::vector<mx::array> jvp(const std::vector<mx::array>&, const std::vector<mx::array>&,
                             const std::vector<int>&) override;
  std::vector<mx::array> vjp(const std::vector<mx::array>&, const std::vector<mx::array>&,
                             const std::vector<int>&, const std::vector<mx::array>&) override;
  std::pair<std::vector<mx::array>, std::vector<int>> vmap(
      const std::vector<mx::array>&, const std::vector<int>&) override;
  const char* name() const override { return "MLXBoostKvScatterInferenceOnly"; }
  bool is_equivalent(const mx::Primitive&) const override;

 private:
  BatchDescriptor descriptor_;
};

}  // namespace mlxboost
