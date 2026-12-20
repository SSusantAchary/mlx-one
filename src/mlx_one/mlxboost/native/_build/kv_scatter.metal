// MLX encoder/buffer API adaptation. Copyright © 2023-2025 Apple Inc. MIT.
#include <metal_stdlib>
using namespace metal;

template <typename T>
kernel void mlxboost_kv_scatter(
    device const T* delta [[buffer(0)]],
    device T* dest [[buffer(1)]],
    constant uint& row [[buffer(2)]],
    constant uint& valid_length [[buffer(3)]],
    constant uint& destination_offset [[buffer(4)]],
    constant uint& kv_heads [[buffer(5)]],
    constant uint& width [[buffer(6)]],
    constant uint& head_dim [[buffer(7)]],
    constant uint& capacity [[buffer(8)]],
    device int* marker [[buffer(9)]],
    constant uint& source_offset [[buffer(10)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x == 0 && gid.y == 0) marker[0] = 0;
  if (gid.y >= valid_length) return;
  const uint columns = kv_heads * head_dim;
  if (gid.x >= columns) return;
  const uint head = gid.x / head_dim;
  const uint d = gid.x % head_dim;
  const uint src = ((row * kv_heads + head) * width + source_offset + gid.y) * head_dim + d;
  const uint dst = (head * capacity + destination_offset + gid.y) * head_dim + d;
  dest[dst] = delta[src];
}

template [[host_name("mlxboost_kv_scatter_f32")]] kernel decltype(mlxboost_kv_scatter<float>) mlxboost_kv_scatter<float>;
template [[host_name("mlxboost_kv_scatter_f16")]] kernel decltype(mlxboost_kv_scatter<half>) mlxboost_kv_scatter<half>;
