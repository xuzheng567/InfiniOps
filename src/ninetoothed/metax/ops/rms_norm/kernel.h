#pragma once

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/rms_norm/kernel.h"
#include "ninetoothed/metax/norms.h"

namespace infini::ops {

template <>
class Operator<RmsNorm, Device::Type::kMetax, 9>
    : public CudaRmsNorm<Runtime<Device::Type::kMetax>> {
 public:
  using Base = CudaRmsNorm<Runtime<Device::Type::kMetax>>;
  using Base::Base;
  using Base::operator();

  static bool supports(const Tensor input, const Tensor weight, float,
                       const Tensor output) {
    return Base::supports(input, weight, 1e-6f, output);
  }

  static bool supports(const Tensor input, const Tensor weight,
                       const Tensor output) {
    return supports(input, weight, 1e-6f, output);
  }

  void operator()(const Tensor input, const Tensor weight, float epsilon,
                  Tensor output) const override {
    if (!ninetoothed::metax::NormLayout(input, weight, output) ||
        !ninetoothed::metax::LaunchNorm(
            false, const_cast<void*>(input.data()), nullptr, weight.data(),
            epsilon, output.data(), static_cast<int>(input.numel() / 5120),
            stream_)) {
      Base::operator()(input, weight, epsilon, output);
    }
  }
};

}  // namespace infini::ops
