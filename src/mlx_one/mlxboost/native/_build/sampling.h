// MLX extension API adaptation. Apple MLX MIT notice in ../MLX_LICENSE.txt.
#pragma once
#include "mlx/array.h"

namespace mlxboost {
// Rank a one-dimensional float32 probability vector, apply top-k/top-p, and
// select one token from the Python-supplied uniform draw. The draw is passed in
// so the caller keeps ownership of the seeded RNG state. ``neumaier`` selects
// CPython 3.12+ compensated summation; older interpreters sum sequentially.
int sample_top_k_top_p(const mlx::core::array& probabilities, int top_k, double top_p, double u,
                       bool neumaier);
}  // namespace mlxboost
