#ifndef INFINI_OPS_BASE_ADD_THEN_SCALE_H_
#define INFINI_OPS_BASE_ADD_THEN_SCALE_H_

#include <cassert>

#include "operator.h"
#include "tensor.h"

namespace infini::ops {

// In place: hidden = (hidden + residual) * scalar scale.
// Round the intermediate result to BF16 before the multiplication.
class AddThenScale : public Operator<AddThenScale> {
 public:
  static bool supports(Tensor hidden, const Tensor residual,
                       const Tensor scale) {
    return hidden.dtype() == DataType::kBFloat16 && hidden.IsContiguous() &&
           residual.dtype() == hidden.dtype() && residual.IsContiguous() &&
           hidden.device() == residual.device() &&
           hidden.shape() == residual.shape() &&
           scale.device() == hidden.device() && scale.IsContiguous() &&
           scale.numel() == 1 && scale.dtype() == DataType::kBFloat16;
  }

  AddThenScale(Tensor hidden, const Tensor residual, const Tensor scale) {
    assert(supports(hidden, residual, scale));
  }

  virtual void operator()(Tensor hidden, const Tensor residual,
                          const Tensor scale) const = 0;
};

}  // namespace infini::ops

#endif
