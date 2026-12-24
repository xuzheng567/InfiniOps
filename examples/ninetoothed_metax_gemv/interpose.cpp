// Opt-in prototype: retain the mcBLAS ABI and delegate unsupported cases.
#include <mcblas/mcblas.h>
#include <mcr/mc_runtime_api.h>
#include <dlfcn.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <string>
#include <utility>

namespace {
std::atomic<unsigned long long> replaced{0}, delegated{0}, load_failures{0};

struct Kernel {
  mcModule_t module{};
  mcFunction_t function{};
  ~Kernel() { if (module) mcModuleUnload(module); }
};

bool Overlap(const void* a, std::size_t as, const void* b, std::size_t bs) {
  auto ap = reinterpret_cast<std::uintptr_t>(a);
  auto bp = reinterpret_cast<std::uintptr_t>(b);
  return ap < bp + bs && bp < ap + as;
}

Kernel* GetKernel(int device, int k, mcStream_t stream) {
  static thread_local std::map<std::pair<int, int>, std::unique_ptr<Kernel>> cache;
  const auto key = std::make_pair(device, k);
  auto found = cache.find(key);
  if (found != cache.end()) return found->second.get();
  mcStreamCaptureStatus capture;
  auto capture_error = mcStreamIsCapturing(stream, &capture);
  if (capture_error != mcSuccess || capture != mcStreamCaptureStatusNone) return nullptr;
  const char* directory = std::getenv("NINETOOTHED_METAX_GEMV_DIR");
  if (!directory || !*directory) return nullptr;
  mcDeviceProp_t properties{};
  if (mcGetDeviceProperties(&properties, device) != mcSuccess ||
      std::string(properties.name).find("C550") == std::string::npos ||
      properties.warpSize != 64) return nullptr;
  auto kernel = std::make_unique<Kernel>();
  std::string path = std::string(directory) + "/" + std::to_string(k) + "/kernel.mcfatbin";
  std::string symbol = "nt_metax_gemv_bf16_k" + std::to_string(k) + "_kernel";
  if (mcModuleLoad(&kernel->module, path.c_str()) != mcSuccess ||
      mcModuleGetFunction(&kernel->function, kernel->module, symbol.c_str()) != mcSuccess) {
    ++load_failures;
    kernel.reset();
  }
  return cache.emplace(key, std::move(kernel)).first->second.get();
}

bool TryLaunch(mcblasHandle_t handle, mcblasOperation_t ta, mcblasOperation_t tb,
               int m, int n, int k, const void* alpha, const void* matrix,
               macaDataType at, int lda, const void* vector, macaDataType bt,
               int ldb, const void* beta, void* output, macaDataType ct, int ldc,
               int batches, mcblasComputeType_t compute, mcblasGemmAlgo_t algorithm,
               mcblasStatus_t* result) {
  // Test harnesses can switch A/B only between completed synchronous requests.
  const char* disabled = std::getenv("NINETOOTHED_METAX_GEMV_DISABLE");
  if (disabled && *disabled && *disabled != '0') return false;
  if (std::getenv("NINETOOTHED_METAX_GEMV_TRACE") && (m == 1 || n == 1)) {
    static std::atomic<int> traces{0};
    if (traces.fetch_add(1) < 8)
      std::fprintf(stderr, "NT_GEMV_ABI m=%d n=%d k=%d ta=%d tb=%d at=%d bt=%d ct=%d lda=%d ldb=%d ldc=%d batches=%d compute=%d algo=%d\n",
                   m,n,k,int(ta),int(tb),int(at),int(bt),int(ct),lda,ldb,ldc,batches,int(compute),int(algorithm));
  }
  if (n != 1 || m < 16 || m > 5120 || m % 16 ||
      (k != 5120 && k != 8704) || (k == 8704 && m != 5120) ||
      batches != 1 || ta != MCBLAS_OP_T || tb != MCBLAS_OP_N ||
      at != MACA_R_16BF || bt != MACA_R_16BF || ct != MACA_R_16BF ||
      lda != k || ldb != k || ldc != m ||
      compute != MCBLAS_COMPUTE_32F ||
      (algorithm != MCBLAS_GEMM_DEFAULT && algorithm != MCBLAS_GEMM_DEFAULT_TENSOR_OP) ||
      !alpha || !beta || !matrix || !vector || !output) return false;
  const auto alignment = reinterpret_cast<std::uintptr_t>(matrix) |
                         reinterpret_cast<std::uintptr_t>(vector) |
                         reinterpret_cast<std::uintptr_t>(output);
  if (alignment % 16 ||
      Overlap(output, m * sizeof(std::uint16_t), matrix,
              std::size_t(m) * k * sizeof(std::uint16_t)) ||
      Overlap(output, m * sizeof(std::uint16_t), vector,
              k * sizeof(std::uint16_t))) return false;
  mcblasPointerMode_t pointer_mode;
  if (mcblasGetPointerMode(handle, &pointer_mode) != MCBLAS_STATUS_SUCCESS ||
      pointer_mode != MCBLAS_POINTER_MODE_HOST) return false;
  if (*static_cast<const float*>(alpha) != 1.0f ||
      *static_cast<const float*>(beta) != 0.0f) return false;
  int device;
  mcStream_t stream;
  if (mcGetDevice(&device) != mcSuccess ||
      mcblasGetStream(handle, &stream) != MCBLAS_STATUS_SUCCESS) return false;
  auto* kernel = GetKernel(device, k, stream);
  if (!kernel) return false;
  // The exporter validates this specialized ABI: three pointers and three i32s.
  void* arguments[] = {&vector, &matrix, &output, &m, &k, &k};
  auto status = mcModuleLaunchKernel(kernel->function, m, 1, 1, 256, 1, 1,
                                    16, stream, arguments, nullptr);
  *result = status == mcSuccess ? MCBLAS_STATUS_SUCCESS : MCBLAS_STATUS_EXECUTION_FAILED;
  ++replaced;
  return true;
}

__attribute__((destructor)) void Report() {
  std::fprintf(stderr, "NT_METAX_GEMV_COUNTS replaced=%llu delegated=%llu load_failures=%llu\n",
               replaced.load(), delegated.load(), load_failures.load());
}
}  // namespace

extern "C" unsigned long long nt_metax_gemv_replaced() { return replaced.load(); }
extern "C" unsigned long long nt_metax_gemv_delegated() { return delegated.load(); }

extern "C" mcblasStatus_t mcblasGemmStridedBatchedEx(
    mcblasHandle_t h, mcblasOperation_t ta, mcblasOperation_t tb,
    int m, int n, int k, const void* alpha, const void* a, macaDataType at,
    int lda, long long sa, const void* b, macaDataType bt, int ldb, long long sb,
    const void* beta, void* c, macaDataType ct, int ldc, long long sc,
    int batches, mcblasComputeType_t compute, mcblasGemmAlgo_t algorithm) {
  mcblasStatus_t result;
  if (TryLaunch(h, ta, tb, m, n, k, alpha, a, at, lda, b, bt, ldb, beta, c,
                ct, ldc, batches, compute, algorithm, &result)) return result;
  using Function = mcblasStatus_t (*)(mcblasHandle_t, mcblasOperation_t, mcblasOperation_t,
      int,int,int,const void*,const void*,macaDataType,int,long long,
      const void*,macaDataType,int,long long,const void*,void*,macaDataType,int,long long,
      int,mcblasComputeType_t,mcblasGemmAlgo_t);
  static auto real = reinterpret_cast<Function>(dlsym(RTLD_NEXT, "mcblasGemmStridedBatchedEx"));
  ++delegated;
  return real ? real(h, ta, tb, m, n, k, alpha, a, at, lda, sa, b, bt, ldb, sb,
                     beta, c, ct, ldc, sc, batches, compute, algorithm)
              : MCBLAS_STATUS_INTERNAL_ERROR;
}

extern "C" mcblasStatus_t mcblasGemmEx(
    mcblasHandle_t h, mcblasOperation_t ta, mcblasOperation_t tb,
    int m, int n, int k, const void* alpha, const void* a, macaDataType at,
    int lda, const void* b, macaDataType bt, int ldb, const void* beta,
    void* c, macaDataType ct, int ldc, mcblasComputeType_t compute,
    mcblasGemmAlgo_t algorithm) {
  mcblasStatus_t result;
  if (TryLaunch(h, ta, tb, m, n, k, alpha, a, at, lda, b, bt, ldb, beta, c,
                ct, ldc, 1, compute, algorithm, &result)) return result;
  using Function = mcblasStatus_t (*)(mcblasHandle_t, mcblasOperation_t, mcblasOperation_t,
      int,int,int,const void*,const void*,macaDataType,int,const void*,macaDataType,int,
      const void*,void*,macaDataType,int,mcblasComputeType_t,mcblasGemmAlgo_t);
  static auto real = reinterpret_cast<Function>(dlsym(RTLD_NEXT, "mcblasGemmEx"));
  ++delegated;
  return real ? real(h, ta, tb, m, n, k, alpha, a, at, lda, b, bt, ldb,
                     beta, c, ct, ldc, compute, algorithm)
              : MCBLAS_STATUS_INTERNAL_ERROR;
}
