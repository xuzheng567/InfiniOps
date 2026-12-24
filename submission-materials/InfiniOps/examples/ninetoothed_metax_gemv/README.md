# Experimental NineToothed MetaX GEMV

测试卡型：MetaX C550。

This opt-in experiment generates BF16 row reductions with NineToothed and loads
the resulting MACA binaries through a process-local mcBLAS interposer. It targets
single-token dense projections observed in Qwen3.8-27B (checkpoint architecture
`qwen3_5`) on C550. It does not change the InfiniOps public interface or default
implementation. It is not yet an accepted model optimization or a portable
submission implementation.

## Reproduce



## Dispatch and validation

Only contiguous BF16 matrix/vector/output, FP32 accumulation, host scalars
alpha=1/beta=0, one batch, `T,N` column-major GEMM arguments with GEMM n=1,
K=5120 (16 <= rows <= 5120, multiple of 16) or K=8704 (rows=5120), aligned
pointers, and non-overlapping outputs are eligible. The kernel computes each row
using FP32 products and a reduction, then rounds to BF16. All other calls delegate
to the vendor entry point. This changes the summation order and needs model-level
accuracy evaluation. The guard is intentionally conservative.

`check.py` compares BF16 results against FP64 references with rtol=0.01 and
atol=0.02, checks actual dispatch counters, and exercises delegation for batch
size, dimensions, FP32, and alpha/beta. FP32 delegation is compared exactly against
the same vendor baseline to preserve its configured math mode. A strided input
checks numerical results; Torch may materialize it before the mcBLAS call.

The first call loads a module per thread/device/K. A cache miss during graph
capture delegates; warm eligible calls before capture. Timing a graph must use
the current capture stream for every launch. The kernel contains no global
synchronization or model state. Scope `LD_PRELOAD` to the tested child process.
Set `NINETOOTHED_METAX_GEMV_DISABLE=1` to delegate all calls; switch modes only
between completed synchronous requests. Exit statistics report replaced and
delegated calls and module-load failures.

This prototype has only been evaluated on C550. Microbenchmark improvements do
not establish end-to-end speedup or model accuracy. A matching modern InfiniLM
build currently omits the existing linked MetaX FlashAttnVarlenFunc provider
(implementation16, WITH_LINKED); its installed dependency ABI also needs matching.
The inherited legacy model binary is only an exploratory execution target.
