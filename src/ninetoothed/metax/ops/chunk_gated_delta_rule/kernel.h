#pragma once

#include <climits>
#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/chunk_gated_delta_rule/kernel.h"
#include "ninetoothed/metax/gdn.h"
#include "ninetoothed/metax/norms.h"

namespace infini::ops {
template <>
class Operator<ChunkGatedDeltaRule, Device::Type::kMetax, 9>
    : public CudaChunkGatedDeltaRule<Runtime<Device::Type::kMetax>> {
 public:
  using Base = CudaChunkGatedDeltaRule<Runtime<Device::Type::kMetax>>;
  using Base::operator();
  Operator(const Tensor q, const Tensor k, const Tensor v, const Tensor g,
           const Tensor beta, Tensor state, const std::optional<Tensor> cu,
           const std::optional<Tensor> initial, const std::optional<Tensor> dest,
           Tensor out, std::optional<Tensor> final_state, bool norm, size_t chunk)
      : Base(q, k, v, g, beta, state, cu, initial, dest, out, final_state, norm, chunk) {
    if (Fast(metadata_)) preparation_.Allocate(ninetoothed::metax::GdnScratchBytes(T_));
  }

  void operator()(const Tensor q, const Tensor k, const Tensor v, const Tensor g,
                  const Tensor beta, Tensor state, const std::optional<Tensor> cu,
                  const std::optional<Tensor> initial, const std::optional<Tensor> dest,
                  Tensor out, std::optional<Tensor> final_state, bool norm,
                  size_t chunk) const override {
    const Views views{q, k, v, g, beta, state, cu, initial, dest, out, final_state};
    CheckInvocation(views, norm, chunk);
    if (Fast(views)) {
      auto ptr = [&](size_t i) -> void* {
        return views[i] ? const_cast<void*>(views[i]->data()) : nullptr;
      };
      DataType index_dtype = DataType::kInt32;
      for (size_t i : {size_t{6}, size_t{7}, size_t{8}})
        if (views[i]) index_dtype = views[i]->dtype();
      ninetoothed::metax::GdnArgs args{
          ptr(0), ptr(1), ptr(2), ptr(3), ptr(4), ptr(5), ptr(9), ptr(10),
          ptr(6), ptr(7), ptr(8), static_cast<int>(T_), static_cast<int>(pool_),
          static_cast<int>(q.stride(1)), static_cast<int>(k.stride(1)),
          static_cast<int>(v.stride(1)), norm, bool(cu), bool(initial), bool(dest),
          index_dtype == DataType::kInt64};
      if (ninetoothed::metax::LaunchGdn(args, preparation_.Allocate(ninetoothed::metax::GdnScratchBytes(T_)), stream_)) return;
    }
    Base::operator()(q, k, v, g, beta, state, cu, initial, dest, out, final_state, norm, chunk);
  }

 private:
  static bool Fast(const Views& a) {
    const auto& q = *a[0];
    const auto& k = *a[1];
    const auto& v = *a[2];
    if (q.dtype() != DataType::kBFloat16 || q.size(0) != 1 ||
        q.size(1) < 2 || q.size(1) > 4096 || q.size(2) != 8 ||
        q.size(3) != 128 || v.size(2) != 24 || v.size(3) != 128 ||
        a[3]->dtype() != DataType::kFloat32 ||
        a[5]->size(0) > INT_MAX / (24 * 128 * 128) || (a[6] && a[6]->numel() != 2)) return false;
    for (const auto& x : {q, k, v})
      if (x.stride(2) != 128 || x.stride(3) != 1 ||
          x.stride(1) < x.size(2) * 128 || x.stride(1) > INT_MAX ||
          x.stride(1) % 16 != 0) return false;
    for (const auto& x : {q, k, v})
      if (x.stride(1) > INT_MAX / q.size(1)) return false;
    for (size_t i : {size_t{3}, size_t{4}, size_t{5}, size_t{9}, size_t{10}})
      if (a[i] && !a[i]->IsContiguous()) return false;
    std::optional<DataType> index_dtype;
    for (size_t i : {size_t{6}, size_t{7}, size_t{8}}) {
      if (!a[i]) continue;
      if ((a[i]->dtype() != DataType::kInt32 && a[i]->dtype() != DataType::kInt64) ||
          !a[i]->IsContiguous()) return false;
      if (index_dtype && *index_dtype != a[i]->dtype()) return false;
      index_dtype = a[i]->dtype();
    }
    if (a[7] && a[7]->numel() != 1) return false;
    if (a[8] && a[8]->numel() != 1) return false;
    return !ninetoothed::metax::Overlap(a[5]->data(), a[5]->numel() * 2,
                                        a[9]->data(), a[9]->numel() * 2);
  }
  mutable CudaDeviceBuffer<Runtime<Device::Type::kMetax>> preparation_;
};
}  // namespace infini::ops
