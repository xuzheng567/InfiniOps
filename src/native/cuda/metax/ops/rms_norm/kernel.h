#ifndef INFINI_OPS_METAX_RMS_NORM_KERNEL_H_
#define INFINI_OPS_METAX_RMS_NORM_KERNEL_H_

#include <utility>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/rms_norm/kernel.h"

namespace infini::ops {

namespace metax {

void LaunchRmsNormNormalizeThenScale(const Tensor input, const Tensor weight,
                                     float eps, Tensor out, void* stream);

}  // namespace metax

template <>
class Operator<RmsNorm, Device::Type::kMetax>
    : public CudaRmsNorm<Runtime<Device::Type::kMetax>> {
 public:
  using Base = CudaRmsNorm<Runtime<Device::Type::kMetax>>;
  using Base::Base;
  using Base::operator();
  using Base::supports;

  static bool supports(const Config& config, const Tensor input,
                       const Tensor weight, float eps, const Tensor out) {
    if (!Base::supports(input, weight, eps, out)) {
      return false;
    }
    switch (RmsNormConfig::ModeFrom(config)) {
      case RmsNormConfig::Mode::Default:
        return true;
      case RmsNormConfig::Mode::NormalizeThenScale:
        return input.dtype() == DataType::kBFloat16 &&
               weight.dtype() == DataType::kBFloat16 && input.IsContiguous() &&
               out.IsContiguous();
    }
    return false;
  }

  static bool supports(const Config& config, const Tensor input,
                       const Tensor weight, const Tensor out) {
    return supports(config, input, weight, 1e-6f, out);
  }

  void operator()(const Tensor input, const Tensor weight, float eps,
                  Tensor out) const override {
    if (config_ptr_ && RmsNormConfig::ModeFrom(*config_ptr_) ==
                           RmsNormConfig::Mode::NormalizeThenScale) {
      metax::LaunchRmsNormNormalizeThenScale(input, weight, eps, out, stream_);
      return;
    }
    Base::operator()(input, weight, eps, out);
  }
};

}  // namespace infini::ops

#endif
