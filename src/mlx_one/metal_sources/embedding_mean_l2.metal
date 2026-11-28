// Author: Susant Achary
// SPDX-License-Identifier: Apache-2.0
// Native Metal implementation by MLX-One
// Begin shader source

    #pragma clang fp contract(off)
    const uint c = thread_position_in_threadgroup.x;
    const uint stripe = thread_position_in_threadgroup.y;
    const uint b = threadgroup_position_in_grid.z;
    constexpr uint columns = 128;
    constexpr uint stripes = 4;
    threadgroup float totals[stripes][D];
    threadgroup float counts[stripes];
    threadgroup float squares[columns / 32];
    threadgroup float denominator;

    const size_t hidden_base = size_t(b) * hidden_strides[0];
    const size_t mask_base = size_t(b) * mask_strides[0];
    float sums[(D + columns - 1) / columns] = {};
    float count = 0.0f;
    for (uint t = stripe; t < hidden_shape[1]; t += stripes) {
        const float weight = float(mask[mask_base + t * mask_strides[1]]);
        if (c == 0) count += weight;
        const size_t row = hidden_base + t * hidden_strides[1];
        for (uint j = 0; c + j * columns < D; ++j) {
            const uint d = c + j * columns;
            sums[j] += hidden[row + d * hidden_strides[2]] * weight;
        }
    }
    if (c == 0) counts[stripe] = count;
    for (uint j = 0; c + j * columns < D; ++j)
        totals[stripe][c + j * columns] = sums[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (stripe == 0) {
        const float divisor = max(counts[0] + counts[1] + counts[2] + counts[3], 1e-9f);
        float sq = 0.0f;
        for (uint d = c; d < D; d += columns) {
            const float mean = (totals[0][d] + totals[1][d] + totals[2][d] + totals[3][d])
                / divisor;
            totals[0][d] = mean;
            sq += mean * mean;
        }
        sq = simd_sum(sq);
        if (c % 32 == 0) squares[c / 32] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (stripe == 0 && c == 0) {
        const float sum = squares[0] + squares[1] + squares[2] + squares[3];
        const float norm = metal::precise::sqrt(sum);
        denominator = norm < 1e-12f ? 1e-12f : norm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (stripe == 0) {
        for (uint d = c; d < D; d += columns)
            output[b * D + d] = totals[0][d] / denominator;
    }
