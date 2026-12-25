// Isolated research bridge. MLX ownership/encoder API follows the existing F01
// bridge. Original oMLX shaders are compiled from the pinned ignored checkout.
// See ../NOTICE.md; this target is not part of setup.py or any runtime package.
#include <atomic>
#include <filesystem>
#include <dlfcn.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/vector.h>
#include "mlx/ops.h"
#include "mlx/primitives.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/utils.h"
namespace mx = mlx::core;
namespace nb = nanobind;
using namespace nb::literals;
struct ProbeTrace { std::atomic<uint64_t> dispatches{0}; };
struct Tile { int m, k, n; };
Tile tile(int variant) {
  // Same classic affine variants as pinned oMLX affine_qmm.cpp, 70-99.
  switch (variant) {
    case 0: return {32,32,32};
    case 4: return {16,64,64};
    case 8: return {64,32,64};
    default: throw std::invalid_argument("probe supports oMLX variants 0/4/8 only");
  }
}
class ProbeQmm final : public mx::Primitive {
 public:
  ProbeQmm(mx::Stream s, int bits, int group, int variant, std::shared_ptr<ProbeTrace> trace)
    : Primitive(s), bits_(bits), group_(group), variant_(variant), trace_(trace) {}
  void eval_cpu(const std::vector<mx::array>&,std::vector<mx::array>&) override {
    throw std::invalid_argument("GPU-only research probe");
  }
  void eval_gpu(const std::vector<mx::array>& a,std::vector<mx::array>& o) override {
    for(const auto& x:a) if(!x.flags().row_contiguous)
      throw std::invalid_argument("realized strided input");
    auto cfg=tile(variant_);
    auto& device=mx::metal::device(stream().device);
    Dl_info info;
    if(!dladdr(reinterpret_cast<void*>(&tile),&info)) throw std::runtime_error("probe path");
    auto lib=device.get_library("upstream_affine",std::filesystem::path(info.dli_fname).parent_path().string());
    auto name=std::string("qwen35_q")+std::to_string(bits_)+
      (group_==128?"_affine_qmm128_t_":"_affine_qmm_t_")+
      (a[0].dtype()==mx::float16?"float16_t":"bfloat16_t")+
      "_bm_"+std::to_string(cfg.m)+"_bk_"+std::to_string(cfg.k)+"_bn_"+std::to_string(cfg.n);
    auto kernel=device.get_kernel(name,lib);
    if(kernel->maxTotalThreadsPerThreadgroup()<128) throw std::runtime_error("threadgroup limit");
    o[0].set_data(mx::allocator::malloc(o[0].nbytes()));
    int k=a[0].shape(-1), n=a[1].shape(0), m=a[0].size()/k;
    auto& enc=mx::metal::get_command_encoder(stream());
    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(a[1],0);enc.set_input_array(a[2],1);enc.set_input_array(a[3],2);
    enc.set_input_array(a[0],3);enc.set_output_array(o[0],4);
    enc.set_bytes(k,5);enc.set_bytes(n,6);enc.set_bytes(m,7);
    enc.dispatch_threadgroups(MTL::Size((n+cfg.n-1)/cfg.n,(m+cfg.m-1)/cfg.m,1),MTL::Size(32,2,2));
    if(trace_) trace_->dispatches.fetch_add(1,std::memory_order_relaxed);
  }
  std::vector<mx::array> jvp(const std::vector<mx::array>&,const std::vector<mx::array>&,
                            const std::vector<int>&) override { throw std::invalid_argument("inference-only probe"); }
  std::vector<mx::array> vjp(const std::vector<mx::array>&,const std::vector<mx::array>&,
                            const std::vector<int>&,const std::vector<mx::array>&) override { throw std::invalid_argument("inference-only probe"); }
  std::pair<std::vector<mx::array>,std::vector<int>> vmap(const std::vector<mx::array>&,
                            const std::vector<int>&) override { throw std::invalid_argument("inference-only probe"); }
  const char* name() const override {return "IsolatedOmlxClassicAffineProbe";}
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto& b=static_cast<const ProbeQmm&>(other);
    return bits_==b.bits_ && group_==b.group_ && variant_==b.variant_ && trace_==b.trace_;
  }
 private:
  int bits_,group_,variant_;
  std::shared_ptr<ProbeTrace> trace_;
};
mx::array qmm(const mx::array& x,const mx::array& w,const mx::array& s,const mx::array& b,
              int bits,int group,int variant,std::shared_ptr<ProbeTrace> trace) {
  auto cfg=tile(variant);auto stream=mx::to_stream(mx::Device::gpu);
  if((bits!=4 && bits!=8) || (group!=64 && group!=128))
    throw std::invalid_argument("oMLX classic probe supports Q4/Q8 groups64/128 only");
  if(x.ndim()!=2 || w.ndim()!=2 || s.ndim()!=2 || b.ndim()!=2 ||
     (x.dtype()!=mx::float16 && x.dtype()!=mx::bfloat16) || w.dtype()!=mx::uint32 ||
     s.dtype()!=x.dtype() || b.dtype()!=x.dtype()) throw std::invalid_argument("shape/dtype");
  int k=x.shape(1),n=w.shape(0);
  if(x.shape(0)<1 || k<group || k%group || k%cfg.k || n<1 || n%cfg.n ||
      w.shape(1)!=k/(32/bits) || s.shape(0)!=n || s.shape(1)!=k/group || b.shape()!=s.shape())
    throw std::invalid_argument("unsupported packed affine geometry");
  for(const auto* a:{&x,&w,&s,&b}) if(!a->flags().row_contiguous)
    throw std::invalid_argument("strided input unsupported");
  return mx::array({x.shape(0),n},x.dtype(),std::make_shared<ProbeQmm>(stream,bits,group,variant,trace),{x,w,s,b});
}
NB_MODULE(_upstream_probe,m) {
  nb::class_<ProbeTrace>(m,"Trace").def(nb::init<>()).def_prop_ro("dispatches",[](const ProbeTrace& t){return t.dispatches.load();});
  m.def("qmm",&qmm,"x"_a,"weight"_a,"scales"_a,"biases"_a,nb::kw_only(),
        "bits"_a,"group_size"_a,"variant"_a=0,"trace"_a=nb::none());
}
