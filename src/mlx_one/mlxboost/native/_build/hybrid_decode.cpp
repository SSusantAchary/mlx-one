#include "hybrid_decode.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "mlx/fast.h"
#include "mlx/ops.h"

namespace mlxboost {
namespace mx = mlx::core;
namespace {

mx::array pack_decode_rows(
    const mx::array& delta,
    const std::vector<mx::array>& history,
    const std::vector<int>& offsets,
    int max_history) {
  const int heads = delta.shape(1);
  const int dims = delta.shape(3);
  std::vector<mx::array> rows;
  rows.reserve(offsets.size());
  for (int row = 0; row < delta.shape(0); ++row) {
    const auto& state = history[row];
    const int length = offsets[row];
    if (state.ndim() != 4 || state.dtype() != delta.dtype() ||
        state.shape(0) != 1 || state.shape(1) != heads ||
        state.shape(2) < length || state.shape(3) != dims) {
      throw std::invalid_argument("invalid hybrid decode KV history");
    }
    auto prefix = mx::slice(state, {0, 0, 0, 0}, {1, heads, length, dims});
    if (length < max_history) {
      prefix = mx::pad(prefix, {2}, {max_history - length}, {0});
    }
    auto next = mx::slice(delta, {row, 0, 0, 0}, {row + 1, heads, 1, dims});
    rows.push_back(mx::concatenate({prefix, next}, 2));
  }
  return mx::concatenate(rows, 0);
}

}  // namespace

mx::array hybrid_decode_attention(
    const mx::array& queries,
    const mx::array& keys,
    const mx::array& values,
    const std::vector<mx::array>& key_history,
    const std::vector<mx::array>& value_history,
    const std::vector<int>& offsets,
    float scale) {
  if (queries.ndim() != 4 || keys.ndim() != 4 || keys.shape() != values.shape() ||
      queries.dtype() != mx::float16 || keys.dtype() != queries.dtype() ||
      values.dtype() != queries.dtype() || queries.shape(0) != keys.shape(0) ||
      queries.shape(2) != 1 || keys.shape(2) != 1 ||
      queries.shape(3) != keys.shape(3) || keys.shape(1) <= 0 ||
      queries.shape(1) % keys.shape(1) != 0 ||
      !std::isfinite(scale) || scale <= 0 ||
      offsets.empty() || offsets.size() != static_cast<size_t>(keys.shape(0)) ||
      offsets.size() != key_history.size() || offsets.size() != value_history.size() ||
      *std::min_element(offsets.begin(), offsets.end()) <= 0) {
    throw std::invalid_argument("expected a full-attention FP16 hybrid decode batch");
  }

  const int max_history = *std::max_element(offsets.begin(), offsets.end());
  const auto packed_keys = pack_decode_rows(keys, key_history, offsets, max_history);
  const auto packed_values = pack_decode_rows(values, value_history, offsets, max_history);
  std::vector<int> first_positions;
  first_positions.reserve(offsets.size());
  for (int offset : offsets) {
    first_positions.push_back(max_history - offset);
  }
  const mx::array starts(first_positions.begin(), {keys.shape(0), 1, 1, 1});
  const auto positions = mx::arange(max_history + 1);
  const auto mask = mx::greater_equal(positions, starts);
  return mx::fast::scaled_dot_product_attention(
      queries, packed_keys, packed_values, scale, "", mask);
}

}  // namespace mlxboost
