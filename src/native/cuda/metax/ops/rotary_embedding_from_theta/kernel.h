#ifndef INFINI_OPS_METAX_ROTARY_EMBEDDING_FROM_THETA_KERNEL_H_
#define INFINI_OPS_METAX_ROTARY_EMBEDDING_FROM_THETA_KERNEL_H_

#include "base/rotary_embedding_from_theta.h"

namespace infini::ops {

template <>
class Operator<RotaryEmbeddingFromTheta, Device::Type::kMetax>
    : public RotaryEmbeddingFromTheta {
 public:
  using RotaryEmbeddingFromTheta::RotaryEmbeddingFromTheta;

  void operator()(const Tensor positions, Tensor query, int64_t rotary_dim,
                  float theta) const override;
};

}  // namespace infini::ops

#endif
