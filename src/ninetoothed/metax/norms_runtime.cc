#include "ninetoothed/metax/norms.h"
#include "ninetoothed/metax/norms_runtime.h"

#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace infini::ops::ninetoothed::metax {

void CheckLaunch(mcError_t error) {
  if (error != mcSuccess)
    throw std::runtime_error(std::string("NineToothed MetaX norm: ") +
                             mcGetErrorString(error));
}

Kernel* GetKernel(bool fused, const void* image, const char* symbol, void* stream) {
  static thread_local std::map<std::pair<int, bool>, std::unique_ptr<Kernel>> cache;
  int device;
  CheckLaunch(mcGetDevice(&device));
  const auto key = std::make_pair(device, fused);
  auto found = cache.find(key);
  if (found != cache.end()) return found->second.get();
  mcStreamCaptureStatus capture;
  CheckLaunch(mcStreamIsCapturing(static_cast<mcStream_t>(stream), &capture));
  if (capture != mcStreamCaptureStatusNone) return nullptr;
  mcDeviceProp_t properties{};
  CheckLaunch(mcGetDeviceProperties(&properties, device));
  if (std::string(properties.name).find("C550") == std::string::npos ||
      properties.warpSize != 64) return nullptr;
  auto kernel = std::make_unique<Kernel>();
  CheckLaunch(mcModuleLoadData(&kernel->module, image));
  CheckLaunch(mcModuleGetFunction(&kernel->function, kernel->module, symbol));
  return cache.emplace(key, std::move(kernel)).first->second.get();
}

bool LaunchRms(void*, void*, const void*, float, void*, int, void*);
bool LaunchFused(void*, void*, const void*, float, void*, int, void*);

bool LaunchNorm(bool fused, void* input, void* residual, const void* weight,
                float epsilon, void* output, int rows, void* stream) {
  // Experimental until model qualification: unset always retains native math.
  // Select one operator for diagnosis, or both with "1".
  const auto* enabled = std::getenv("INFINI_OPS_ENABLE_NINETOOTHED_METAX_NORM");
  if (!enabled) return false;
  const std::string mode(enabled);
  if (mode != "1" && mode != (fused ? "fused" : "rms")) return false;
  // The synchronous A/B harness changes this only between completed requests.
  const auto* disabled = std::getenv("INFINI_OPS_DISABLE_NINETOOTHED_METAX_NORM");
  if (disabled && *disabled && *disabled != '0') return false;
  return (fused ? LaunchFused : LaunchRms)(input, residual, weight, epsilon,
                                          output, rows, stream);
}

}  // namespace infini::ops::ninetoothed::metax
