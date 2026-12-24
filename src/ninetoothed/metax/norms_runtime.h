#pragma once

#include <mcr/mc_runtime_api.h>

namespace infini::ops::ninetoothed::metax {

struct Kernel {
  mcModule_t module{};
  mcFunction_t function{};
  ~Kernel() { if (module) mcModuleUnload(module); }
};

Kernel* GetKernel(bool fused, const void* image, const char* symbol, void* stream);
void CheckLaunch(mcError_t error);

}  // namespace infini::ops::ninetoothed::metax
