#pragma once

#include <cstddef>
#include <cstdint>

#include "data_type.h"
#include "tensor.h"

namespace infini::ops::ninetoothed::metax {

// Generated native MACA launch; false means a cold graph-capture fallback.
bool LaunchNorm(bool fused, void* input, void* residual, const void* weight,
                float epsilon, void* output, int rows, void* stream);

inline bool Overlap(const void* a, std::size_t as, const void* b, std::size_t bs) {
  const auto ap = reinterpret_cast<std::uintptr_t>(a);
  const auto bp = reinterpret_cast<std::uintptr_t>(b);
  return ap < bp + bs && bp < ap + as;
}

inline bool NormLayout(const Tensor input, const Tensor weight,
                       const Tensor output) {
  const auto aligned = reinterpret_cast<std::uintptr_t>(input.data()) |
                       reinterpret_cast<std::uintptr_t>(weight.data()) |
                       reinterpret_cast<std::uintptr_t>(output.data());
  return input.dtype() == DataType::kBFloat16 &&
         weight.dtype() == DataType::kBFloat16 &&
         output.dtype() == DataType::kBFloat16 &&
         (input.ndim() == 2 || input.ndim() == 3) &&
         input.size(-1) == 5120 && weight.ndim() == 1 &&
         weight.size(0) == 5120 && input.IsContiguous() &&
         weight.IsContiguous() && output.IsContiguous() &&
         // Prefill remains native. Decode is an opt-in qualification domain;
         // numerical tests alone do not establish model token equivalence.
         input.numel() / 5120 == 1 &&
         aligned % 16 == 0 &&
         !Overlap(input.data(), input.numel() * 2, weight.data(), 5120 * 2) &&
         !Overlap(output.data(), output.numel() * 2, weight.data(), 5120 * 2);
}

}  // namespace infini::ops::ninetoothed::metax
