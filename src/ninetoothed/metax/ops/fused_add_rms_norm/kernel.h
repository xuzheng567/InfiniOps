#pragma once

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/fused_add_rms_norm/kernel.h"
#include "ninetoothed/metax/norms.h"

namespace infini::ops {

template <>
class Operator<FusedAddRmsNorm, Device::Type::kMetax, 9>
    : public CudaFusedAddRmsNorm<Runtime<Device::Type::kMetax>> {
 public:
  using Base = CudaFusedAddRmsNorm<Runtime<Device::Type::kMetax>>;
  using Base::Base;
  using Base::operator();

  static bool supports(const Tensor input, const Tensor residual,
                       const std::optional<Tensor> weight, float) {
    if (input.ndim() < 2 || input.size(-1) == 0 ||
        input.shape() != residual.shape() || input.dtype() != residual.dtype() ||
        input.device() != residual.device() || input.stride(-1) != 1 ||
        residual.stride(-1) != 1) return false;
    for (Tensor::Size i = 0; i + 2 < input.ndim(); ++i) {
      if (input.stride(i) != input.size(i + 1) * input.stride(i + 1) ||
          residual.stride(i) != residual.size(i + 1) * residual.stride(i + 1))
        return false;
    }
    return !weight || (weight->ndim() == 1 && weight->size(0) == input.size(-1) &&
                       weight->stride(0) == 1 && weight->dtype() == input.dtype() &&
                       weight->device() == input.device());
  }

  static bool FastLayout(const Tensor input, const Tensor residual,
                         const std::optional<Tensor> weight) {
    return weight && input.shape() == residual.shape() &&
           input.dtype() == residual.dtype() &&
           input.device() == residual.device() &&
           input.device() == weight->device() &&
           residual.IsContiguous() &&
           !ninetoothed::metax::Overlap(input.data(), input.numel() * 2,
                                        residual.data(), residual.numel() * 2) &&
           !ninetoothed::metax::Overlap(weight->data(), 5120 * 2,
                                        residual.data(), residual.numel() * 2) &&
           reinterpret_cast<std::uintptr_t>(residual.data()) % 16 == 0 &&
           ninetoothed::metax::NormLayout(input, *weight, input);
  }

  void operator()(Tensor input, Tensor residual,
                  const std::optional<Tensor> weight, float epsilon) const override {
    if (!FastLayout(input, residual, weight) ||
        !ninetoothed::metax::LaunchNorm(
            true, input.data(), residual.data(), weight->data(), epsilon,
            input.data(), static_cast<int>(input.numel() / 5120), stream_)) {
      Base::operator()(input, residual, weight, epsilon);
    }
  }
};

}  // namespace infini::ops
