#pragma once
#include <cstddef>

namespace infini::ops::ninetoothed::metax {
struct GdnArgs {
  void *q, *k, *v, *g, *beta, *state, *out, *final_state;
  void *cu, *initial, *dest;
  int tokens, pool, q_stride, k_stride, v_stride;
  bool norm, packed, indexed, write_pool, index64;
};
bool LaunchGdn(const GdnArgs& args, void* scratch, void* stream);
bool LaunchChunkGdn(const GdnArgs& args, void* qn, void* kn, void* scratch, void* stream);
inline std::size_t GdnScratchBytes(std::size_t tokens) {
  const auto base = tokens * 8 * 128 * 2;
  const auto chunk = tokens <= 1024 ? 24 * ((tokens + 31) / 32) * 32 * (1 + 32 + 256 * 2) : 0;
  return (base + chunk) * sizeof(float);
}
}  // namespace infini::ops::ninetoothed::metax
