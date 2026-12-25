#ifndef INFINI_OPS_METAX_GELU_TANH_MUL_KERNEL_H_
#define INFINI_OPS_METAX_GELU_TANH_MUL_KERNEL_H_

#include "base/gelu_tanh_mul.h"

namespace infini::ops {

template <>
class Operator<GeluTanhMul, Device::Type::kMetax> : public GeluTanhMul {
 public:
  using GeluTanhMul::GeluTanhMul;

  void operator()(Tensor gate, const Tensor up) const override;
};

}  // namespace infini::ops

#endif
