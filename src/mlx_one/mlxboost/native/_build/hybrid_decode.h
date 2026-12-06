#pragma once

#include <vector>

#include "mlx/array.h"

namespace mlxboost {

mlx::core::array hybrid_decode_attention(
    const mlx::core::array& queries,
    const mlx::core::array& keys,
    const mlx::core::array& values,
    const std::vector<mlx::core::array>& key_history,
    const std::vector<mlx::core::array>& value_history,
    const std::vector<int>& offsets,
    float scale);

}  // namespace mlxboost
