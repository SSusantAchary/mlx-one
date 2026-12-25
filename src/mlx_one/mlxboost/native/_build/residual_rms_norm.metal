// Fused residual add + RMSNorm. Author: Susant Achary.
// MLX arithmetic/API adaptation; Apple MIT notice in ../MLX_LICENSE.txt.
#include <metal_stdlib>
#include <metal_simdgroup>
#include "mlx/backend/metal/kernels/bf16.h"
using namespace metal;

// One threadgroup per row. The residual add is rounded in T to match the
// separate MLX add, then the sum of squares accumulates in FP32. The mean is
// reduced across the threadgroup before the normalized write, so no
// intermediate residual buffer is materialized.
template <typename T>
[[kernel]] void mlxboost_residual_rms_norm(
    device const T* x [[buffer(0)]], device const T* residual [[buffer(1)]],
    device const T* weight [[buffer(2)]], device T* out [[buffer(3)]],
    constant float& eps [[buffer(4)]], constant uint& axis_size [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
    uint threads [[threads_per_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  const uint base = row * axis_size;
  float acc = 0.0f;
  for (uint i = tid; i < axis_size; i += threads) {
    T y = T(x[base + i] + residual[base + i]);
    float v = float(y);
    acc += v * v;
  }
  acc = simd_sum(acc);
  threadgroup float partials[32];
  if (simd_lane == 0) partials[simd_group] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float total = 0.0f;
    uint groups = threads / 32;
    for (uint g = 0; g < groups; ++g) total += partials[g];
    partials[0] = total;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float scale = rsqrt(partials[0] / float(axis_size) + eps);
  for (uint i = tid; i < axis_size; i += threads) {
    T y = T(x[base + i] + residual[base + i]);
    out[base + i] = T(float(y) * scale * float(weight[i]));
  }
}

template [[host_name("mlxboost_residual_rms_norm_f32")]] [[kernel]]
decltype(mlxboost_residual_rms_norm<float>) mlxboost_residual_rms_norm<float>;
template [[host_name("mlxboost_residual_rms_norm_f16")]] [[kernel]]
decltype(mlxboost_residual_rms_norm<half>) mlxboost_residual_rms_norm<half>;
template [[host_name("mlxboost_residual_rms_norm_bf16")]] [[kernel]]
decltype(mlxboost_residual_rms_norm<bfloat16_t>) mlxboost_residual_rms_norm<bfloat16_t>;

// Two-output variant for the Llama post-attention block. It writes the rounded
// residual sum (the block's final-add operand) and the normalized output in one
// pass, so the block does not recompute or re-read the residual sum.
template <typename T>
[[kernel]] void mlxboost_residual_rms_norm_pair(
    device const T* x [[buffer(0)]], device const T* residual [[buffer(1)]],
    device const T* weight [[buffer(2)]], device T* residual_out [[buffer(3)]],
    device T* normed_out [[buffer(4)]], constant float& eps [[buffer(5)]],
    constant uint& axis_size [[buffer(6)]], uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]], uint threads [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  const uint base = row * axis_size;
  float acc = 0.0f;
  for (uint i = tid; i < axis_size; i += threads) {
    T y = T(x[base + i] + residual[base + i]);
    float v = float(y);
    acc += v * v;
  }
  acc = simd_sum(acc);
  threadgroup float partials[32];
  if (simd_lane == 0) partials[simd_group] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float total = 0.0f;
    uint groups = threads / 32;
    for (uint g = 0; g < groups; ++g) total += partials[g];
    partials[0] = total;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float scale = rsqrt(partials[0] / float(axis_size) + eps);
  for (uint i = tid; i < axis_size; i += threads) {
    T y = T(x[base + i] + residual[base + i]);
    residual_out[base + i] = y;
    normed_out[base + i] = T(float(y) * scale * float(weight[i]));
  }
}

template [[host_name("mlxboost_residual_rms_norm_pair_f32")]] [[kernel]]
decltype(mlxboost_residual_rms_norm_pair<float>) mlxboost_residual_rms_norm_pair<float>;
template [[host_name("mlxboost_residual_rms_norm_pair_f16")]] [[kernel]]
decltype(mlxboost_residual_rms_norm_pair<half>) mlxboost_residual_rms_norm_pair<half>;
template [[host_name("mlxboost_residual_rms_norm_pair_bf16")]] [[kernel]]
decltype(mlxboost_residual_rms_norm_pair<bfloat16_t>) mlxboost_residual_rms_norm_pair<bfloat16_t>;
