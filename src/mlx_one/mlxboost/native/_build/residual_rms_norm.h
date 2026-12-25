// Fused residual add + RMSNorm host primitive. Author: Susant Achary.
// MLX extension API adaptation. Apple MLX MIT notice in ../MLX_LICENSE.txt.
#pragma once
#include "axpby.h"
#include <atomic>

namespace mlxboost {
struct ResidualRmsNormTrace {
  std::atomic<uint64_t> dispatches{0};
};
mx::array residual_rms_norm(const mx::array& x, const mx::array& residual,
                            const mx::array& weight, float eps, int threads,
                            mx::StreamOrDevice);
std::vector<mx::array> residual_rms_norm_pair(
    const mx::array& x, const mx::array& residual, const mx::array& weight, float eps,
    int threads, mx::StreamOrDevice, std::shared_ptr<ResidualRmsNormTrace> trace);
int residual_rms_norm_max_threads(mx::Dtype, mx::StreamOrDevice);
class ResidualRmsNorm final : public mx::Primitive {
 public:
  ResidualRmsNorm(mx::Stream s, float eps, int threads)
      : Primitive(s), eps_(eps), threads_(threads) {}
  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override;
  void eval_gpu(const std::vector<mx::array>&, std::vector<mx::array>&) override;
  std::vector<mx::array> jvp(const std::vector<mx::array>&, const std::vector<mx::array>&,
                            const std::vector<int>&) override;
  std::vector<mx::array> vjp(const std::vector<mx::array>&, const std::vector<mx::array>&,
                            const std::vector<int>&, const std::vector<mx::array>&) override;
  std::pair<std::vector<mx::array>, std::vector<int>> vmap(
      const std::vector<mx::array>&, const std::vector<int>&) override;
  const char* name() const override { return "MLXBoostResidualRmsNormInferenceOnly"; }
  bool is_equivalent(const mx::Primitive&) const override;
 private:
  float eps_;
  int threads_;
};
class ResidualRmsNormPair final : public mx::Primitive {
 public:
  ResidualRmsNormPair(mx::Stream s, float eps, int threads,
                      std::shared_ptr<ResidualRmsNormTrace> trace)
      : Primitive(s), eps_(eps), threads_(threads), trace_(std::move(trace)) {}
  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override;
  void eval_gpu(const std::vector<mx::array>&, std::vector<mx::array>&) override;
  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs) override;
  std::vector<mx::array> jvp(const std::vector<mx::array>&, const std::vector<mx::array>&,
                            const std::vector<int>&) override;
  std::vector<mx::array> vjp(const std::vector<mx::array>&, const std::vector<mx::array>&,
                            const std::vector<int>&, const std::vector<mx::array>&) override;
  std::pair<std::vector<mx::array>, std::vector<int>> vmap(
      const std::vector<mx::array>&, const std::vector<int>&) override;
  const char* name() const override { return "MLXBoostResidualRmsNormPairInferenceOnly"; }
  bool is_equivalent(const mx::Primitive&) const override;
 private:
  float eps_;
  int threads_;
  std::shared_ptr<ResidualRmsNormTrace> trace_;
};
}  // namespace mlxboost
