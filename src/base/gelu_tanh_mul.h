#ifndef INFINI_OPS_BASE_GELU_TANH_MUL_H_
#define INFINI_OPS_BASE_GELU_TANH_MUL_H_

#include <cassert>

#include "operator.h"
#include "tensor.h"

namespace infini::ops {

// In place: gate = GELU(gate, approximate="tanh") * up.
// Round the intermediate result to BF16 before the multiplication.
class GeluTanhMul : public Operator<GeluTanhMul> {
 public:
  static bool supports(Tensor gate, const Tensor up) {
    return gate.dtype() == DataType::kBFloat16 && gate.IsContiguous() &&
           up.dtype() == gate.dtype() && up.IsContiguous() &&
           gate.device() == up.device() && gate.shape() == up.shape();
  }

  GeluTanhMul(Tensor gate, const Tensor up) { assert(supports(gate, up)); }

  virtual void operator()(Tensor gate, const Tensor up) const = 0;
};

}  // namespace infini::ops

#endif
