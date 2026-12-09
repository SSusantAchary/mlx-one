// Bounded positioned-read batch reader for packed expert tensors.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace mlxboost {

struct ReadRequest {
  int fd;
  uint64_t offset;
  uint64_t nbytes;
};

// Read every request with bounded concurrency. Returns one byte vector per
// request in the same order. Throws on the first short or failed read after
// all workers have stopped.
std::vector<std::vector<uint8_t>> read_batch(
    const std::vector<ReadRequest>& requests, int workers);

}  // namespace mlxboost
