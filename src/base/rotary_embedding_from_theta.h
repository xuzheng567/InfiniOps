#ifndef INFINI_OPS_BASE_ROTARY_EMBEDDING_FROM_THETA_H_
#define INFINI_OPS_BASE_ROTARY_EMBEDDING_FROM_THETA_H_

#include <cassert>
#include <cmath>
#include <cstdint>

#include "operator.h"
#include "tensor.h"

namespace infini::ops {

// In-place proportional NeoX rotation with coefficients computed from theta.
// The first rotary_dim / 2 pairs use the full head dimension for their
// frequencies and pair with the second half of the full head.
class RotaryEmbeddingFromTheta : public Operator<RotaryEmbeddingFromTheta> {
 public:
  static bool supports(const Tensor positions, const Tensor query,
                       int64_t rotary_dim, float theta) {
    return positions.ndim() == 1 && positions.dtype() == DataType::kInt64 &&
           positions.IsContiguous() && query.ndim() == 3 &&
           query.dtype() == DataType::kBFloat16 && query.IsContiguous() &&
           query.device() == positions.device() &&
           query.size(0) == positions.size(0) && query.size(1) != 0 &&
           query.size(2) % 2 == 0 && rotary_dim > 0 && rotary_dim % 2 == 0 &&
           static_cast<size_t>(rotary_dim) <= query.size(2) &&
           std::isfinite(theta) && theta > 0.0f;
  }

  RotaryEmbeddingFromTheta(const Tensor positions, Tensor query,
                           int64_t rotary_dim, float theta) {
    assert(supports(positions, query, rotary_dim, theta));
  }

  virtual void operator()(const Tensor positions, Tensor query,
                          int64_t rotary_dim, float theta) const = 0;
};

}  // namespace infini::ops

#endif
