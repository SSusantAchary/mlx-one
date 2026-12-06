// MLX extension API adaptation. Apple MLX MIT notice in ../MLX_LICENSE.txt.
#include "sampling.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "mlx/transforms.h"

namespace mlxboost {
namespace {

// CPython 3.12+ sums exact floats with Neumaier compensation. The reference
// sampler relies on that rounding, so the native path must reproduce it.
struct NeumaierSum {
  double sum = 0.0;
  double compensation = 0.0;

  void add(double value) {
    const double next = sum + value;
    if (std::fabs(sum) >= std::fabs(value)) {
      compensation += (sum - next) + value;
    } else {
      compensation += (value - next) + sum;
    }
    sum = next;
  }

  double total() const { return sum + compensation; }
};

double sum_values(const double* values, size_t count, bool neumaier) {
  if (!neumaier) {
    // CPython 3.10/3.11 sum exact floats with plain left-to-right addition.
    double sum = 0.0;
    for (size_t i = 0; i < count; ++i) {
      sum += values[i];
    }
    return sum;
  }
  NeumaierSum sum;
  for (size_t i = 0; i < count; ++i) {
    sum.add(values[i]);
  }
  return sum.total();
}

uint16_t bf16_key(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  // -0.0 and +0.0 share the reference's zero bucket.
  return value == 0.0f ? 0 : static_cast<uint16_t>(bits >> 16);
}

// BF16 probabilities exported as FP32 have zero low mantissa bits. Their
// nonnegative IEEE encodings preserve numeric order, so a stable counting sort
// over the high 16 bits matches NumPy's uint16 argsort fast path.
void bf16_rank(const float* data, size_t size, std::vector<uint32_t>& order) {
  std::vector<uint32_t> offsets(65536, 0);
  for (size_t i = 0; i < size; ++i) {
    ++offsets[bf16_key(data[i])];
  }
  uint32_t running = 0;
  for (int key = 65535; key >= 0; --key) {
    const uint32_t bucket = offsets[key];
    offsets[key] = running;
    running += bucket;
  }
  for (size_t i = 0; i < size; ++i) {
    order[offsets[bf16_key(data[i])]++] = static_cast<uint32_t>(i);
  }
}

}  // namespace

int sample_top_k_top_p(const mlx::core::array& probabilities, int top_k, double top_p, double u,
                       bool neumaier) {
  if (probabilities.ndim() != 1) {
    throw std::invalid_argument("unsupported_shape: one-dimensional probabilities required");
  }
  if (probabilities.dtype() != mlx::core::float32) {
    throw std::invalid_argument("unsupported_dtype: float32 probabilities required");
  }
  if (!probabilities.flags().row_contiguous) {
    throw std::invalid_argument("unsupported_layout: contiguous probabilities required");
  }
  if (!(top_p > 0.0 && top_p <= 1.0)) {
    throw std::invalid_argument("unsupported_parameters: top_p must be within (0, 1]");
  }
  // random.random() yields [0, 1); accept the closed upper bound so the
  // reference terminal-fallback edge (u == 1) stays bit-for-bit comparable.
  if (!std::isfinite(u) || u < 0.0 || u > 1.0) {
    throw std::invalid_argument("unsupported_parameters: u must be within [0, 1]");
  }
  mlx::core::eval(probabilities);
  const float* data = probabilities.data<float>();
  const size_t size = probabilities.size();
  if (size == 0) {
    throw std::runtime_error("sampling probabilities are invalid");
  }
  if (size > std::numeric_limits<uint32_t>::max()) {
    throw std::invalid_argument("unsupported_shape: vocabulary exceeds 32-bit token IDs");
  }

  bool bf16_rankable = true;
  bool all_nonnegative = true;
  for (size_t i = 0; i < size; ++i) {
    const float value = data[i];
    if (!std::isfinite(value)) {
      throw std::runtime_error("sampling probabilities are invalid");
    }
    if (value < 0.0f) {
      all_nonnegative = false;
    }
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0xFFFFu) != 0) {
      bf16_rankable = false;
    }
  }

  std::vector<uint32_t> order(size);
  size_t count = size;
  if (top_k > 0 && static_cast<size_t>(top_k) < count) {
    count = static_cast<size_t>(top_k);
  }

  if (bf16_rankable && all_nonnegative) {
    bf16_rank(data, size, order);
  } else {
    // Stable descending order keeps token-ID order for exact ties, matching
    // NumPy's stable argsort on the negated probabilities. The index tiebreak
    // makes the order total, so an unstable sort is equivalent and faster.
    std::iota(order.begin(), order.end(), 0u);
    const auto descending = [data](uint32_t left, uint32_t right) {
      if (data[left] != data[right]) {
        return data[left] > data[right];
      }
      return left < right;
    };
    if (count < size) {
      // Only the top-k candidates can survive top-k/top-p, so avoid ranking
      // the full vocabulary. This is the common sampled-decoding setup.
      std::partial_sort(order.begin(), order.begin() + count, order.end(), descending);
    } else {
      std::sort(order.begin(), order.end(), descending);
    }
  }

  std::vector<double> ranked(count);
  for (size_t i = 0; i < count; ++i) {
    ranked[i] = static_cast<double>(data[order[i]]);
  }

  if (top_p < 1.0) {
    const double cutoff = top_p * sum_values(ranked.data(), count, neumaier);
    double cumulative = 0.0;
    size_t selected = count;
    for (size_t i = 0; i < count; ++i) {
      cumulative += ranked[i];
      if (cumulative >= cutoff) {
        selected = i + 1;
        break;
      }
    }
    count = std::min(selected, count);
  }

  const double mass = sum_values(ranked.data(), count, neumaier);
  if (!std::isfinite(mass) || mass <= 0.0) {
    throw std::runtime_error("sampling probabilities are invalid");
  }
  const double threshold = u * mass;
  double cumulative = 0.0;
  size_t index = count - 1;
  for (size_t i = 0; i < count; ++i) {
    cumulative += ranked[i];
    if (cumulative >= threshold) {
      index = i;
      break;
    }
  }
  return static_cast<int>(order[index]);
}

}  // namespace mlxboost
