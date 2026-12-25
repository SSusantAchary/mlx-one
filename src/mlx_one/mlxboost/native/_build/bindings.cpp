// MLX nanobind API adaptation. Copyright © 2023-2025 Apple Inc. MIT.
#include <nanobind/nanobind.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/shared_ptr.h>
#include "axpby.h"
#include "gemv.h"
#include "hybrid_decode.h"
#include "kv_scatter.h"
#include "reader.h"
#include "sampling.h"
#include "residual_rms_norm.h"
#include "build_identity.h"
namespace nb = nanobind;
using namespace nb::literals;
void bind_replay(nb::module_&);
NB_MODULE(_ext, m) {
  bind_replay(m);
  m.attr("mlx_version") = MLXBOOST_MLX_VERSION;
  m.attr("mlx_build_sha256") = MLXBOOST_MLX_SHA;
  m.attr("implementation_sha256") = MLXBOOST_SOURCE_SHA;
  m.attr("build_python") = MLXBOOST_BUILD_PYTHON;
  m.def("axpby", &mlxboost::axpby, "x"_a, "y"_a, "alpha"_a, "beta"_a,
        nb::kw_only(), "threadgroup_size"_a = 128, "stream"_a = nb::none());
  m.def("max_threads", &mlxboost::max_threads, "dtype"_a, nb::kw_only(), "stream"_a = nb::none());
  nb::class_<mlxboost::GemvTrace>(m, "GemvTrace")
      .def(nb::init<>())
      .def_prop_ro("dispatches", [](const mlxboost::GemvTrace& trace) {
        return trace.dispatches.load(std::memory_order_relaxed);
      });
  m.def("quantized_gemv", &mlxboost::quantized_gemv,
        "x"_a, "weight"_a, "scales"_a, "biases"_a, nb::kw_only(),
        "bits"_a, "group_size"_a, "threadgroup_size"_a = 128, "stream"_a = nb::none(),
        "trace"_a = nb::none());
  m.def("gemv_max_threads", &mlxboost::gemv_max_threads, "dtype"_a, "bits"_a,
        "group_size"_a, nb::kw_only(), "stream"_a = nb::none());
  m.def("sample_top_k_top_p", &mlxboost::sample_top_k_top_p,
        "probabilities"_a, "top_k"_a, "top_p"_a, "u"_a, "neumaier"_a = true);
  m.def("hybrid_decode_attention", &mlxboost::hybrid_decode_attention,
        "queries"_a, "keys"_a, "values"_a, "key_history"_a, "value_history"_a,
        "offsets"_a, "scale"_a);
  nb::class_<mlxboost::BatchDescriptor>(m, "BatchDescriptor")
      .def(nb::init<>())
      .def_rw("row_indices", &mlxboost::BatchDescriptor::row_indices)
      .def_rw("logical_positions", &mlxboost::BatchDescriptor::logical_positions)
      .def_rw("valid_lengths", &mlxboost::BatchDescriptor::valid_lengths)
      .def_rw("destination_offsets", &mlxboost::BatchDescriptor::destination_offsets)
      .def_rw("request_generations", &mlxboost::BatchDescriptor::request_generations)
      .def_rw("layer_count", &mlxboost::BatchDescriptor::layer_count)
      .def_rw("kv_heads", &mlxboost::BatchDescriptor::kv_heads)
      .def_rw("head_dim", &mlxboost::BatchDescriptor::head_dim)
      .def_rw("width", &mlxboost::BatchDescriptor::width)
      .def_rw("history", &mlxboost::BatchDescriptor::history);
  m.def("validate_batch_descriptor", &mlxboost::validate_batch_descriptor,
        "descriptor"_a, "batch"_a, "width"_a, "kv_heads"_a, "head_dim"_a, "history"_a);
  m.def("kv_scatter", &mlxboost::kv_scatter,
        "delta"_a, "destinations"_a, "descriptor"_a, nb::kw_only(),
        "stream"_a = nb::none());
  m.def("read_batch", [](const std::vector<int>& fds,
                         const std::vector<uint64_t>& offsets,
                         const std::vector<uint64_t>& nbytes,
                         int workers) {
    if (fds.size() != offsets.size() || fds.size() != nbytes.size()) {
      throw std::invalid_argument("read_batch: mismatched request arrays");
    }
    std::vector<mlxboost::ReadRequest> requests;
    requests.reserve(fds.size());
    for (size_t i = 0; i < fds.size(); ++i) {
      requests.push_back({fds[i], offsets[i], nbytes[i]});
    }
    std::vector<std::vector<uint8_t>> out;
    {
      nb::gil_scoped_release release;
      out = mlxboost::read_batch(requests, workers);
    }
    std::vector<nb::bytes> result;
    result.reserve(out.size());
    for (auto& bytes : out) {
      result.emplace_back(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    }
    return result;
  }, "fds"_a, "offsets"_a, "nbytes"_a, "workers"_a = 4);
  m.def("residual_rms_norm", &mlxboost::residual_rms_norm,
        "x"_a, "residual"_a, "weight"_a, "eps"_a, nb::kw_only(),
        "threadgroup_size"_a = 128, "stream"_a = nb::none());
  m.def("residual_rms_norm_max_threads", &mlxboost::residual_rms_norm_max_threads,
        "dtype"_a, nb::kw_only(), "stream"_a = nb::none());
  nb::class_<mlxboost::ResidualRmsNormTrace>(m, "ResidualRmsNormTrace")
      .def(nb::init<>())
      .def_prop_ro("dispatches", [](const mlxboost::ResidualRmsNormTrace& trace) {
        return trace.dispatches.load(std::memory_order_relaxed);
      });
  m.def("residual_rms_norm_pair", &mlxboost::residual_rms_norm_pair,
        "x"_a, "residual"_a, "weight"_a, "eps"_a, nb::kw_only(),
        "threadgroup_size"_a = 128, "stream"_a = nb::none(), "trace"_a = nb::none());
  m.def("layout", [](const mlxboost::mx::array& x) {
    nb::dict d;
    d["row_contiguous"] = static_cast<bool>(x.flags().row_contiguous);
    // MLX Strides is a SmallVector, not a registered nanobind std::vector.
    nb::list strides;
    for (auto stride : x.strides()) strides.append(nb::int_(stride));
    d["strides"] = strides;
    return d;
  });
}
