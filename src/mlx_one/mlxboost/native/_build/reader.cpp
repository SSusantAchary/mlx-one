// Bounded positioned-read batch reader. Apple MLX MIT notice in ../MLX_LICENSE.txt.
#include "reader.h"

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace mlxboost {
namespace {

void read_exact(int fd, uint8_t* data, size_t bytes, uint64_t offset) {
  while (bytes) {
    const ssize_t got = pread(fd, data, bytes, static_cast<off_t>(offset));
    if (got < 0 && errno == EINTR) {
      continue;
    }
    if (got <= 0) {
      throw std::runtime_error("short read");
    }
    data += got;
    offset += static_cast<uint64_t>(got);
    bytes -= static_cast<size_t>(got);
  }
}

}  // namespace

std::vector<std::vector<uint8_t>> read_batch(
    const std::vector<ReadRequest>& requests, int workers) {
  std::vector<std::vector<uint8_t>> out(requests.size());
  std::atomic<size_t> next{0};
  std::mutex error_mutex;
  std::exception_ptr error;

  auto run = [&]() {
    while (true) {
      const size_t index = next.fetch_add(1);
      if (index >= requests.size()) {
        break;
      }
      try {
        const auto& request = requests[index];
        out[index].resize(request.nbytes);
        read_exact(request.fd, out[index].data(), request.nbytes, request.offset);
      } catch (...) {
        std::lock_guard<std::mutex> lock(error_mutex);
        if (!error) {
          error = std::current_exception();
        }
      }
    }
  };

  const int count = std::max(
      1, std::min<int>(workers, static_cast<int>(requests.size())));
  std::vector<std::jthread> threads;
  threads.reserve(static_cast<size_t>(count));
  for (int i = 0; i < count; ++i) {
    threads.emplace_back(run);
  }
  for (auto& thread : threads) {
    thread.join();
  }
  if (error) {
    std::rethrow_exception(error);
  }
  return out;
}

}  // namespace mlxboost
