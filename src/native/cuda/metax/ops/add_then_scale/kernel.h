#ifndef INFINI_OPS_METAX_ADD_THEN_SCALE_KERNEL_H_
#define INFINI_OPS_METAX_ADD_THEN_SCALE_KERNEL_H_

#include "base/add_then_scale.h"

namespace infini::ops {

template <>
class Operator<AddThenScale, Device::Type::kMetax> : public AddThenScale {
 public:
  using AddThenScale::AddThenScale;

  void operator()(Tensor hidden, const Tensor residual,
                  const Tensor scale) const override;
};

}  // namespace infini::ops

#endif
