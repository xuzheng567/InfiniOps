"""Check replacement and fallback numerics through the actual mcBLAS entrypoints."""
import ctypes
import os
import torch

process = ctypes.CDLL(None)
replaced = process.nt_metax_gemv_replaced
delegated = process.nt_metax_gemv_delegated
replaced.restype = delegated.restype = ctypes.c_ulonglong
torch.manual_seed(20261203)
print("device", torch.cuda.get_device_properties(0), flush=True)
for n, k, m, dtype, strided in (
    (5120, 5120, 1, torch.bfloat16, False),
    (5120, 8704, 1, torch.bfloat16, False),
    (1024, 5120, 1, torch.bfloat16, False),
    (128, 5120, 2, torch.bfloat16, False),
    (128, 1024, 1, torch.bfloat16, False),
    (128, 5120, 1, torch.float32, False),
    (128, 5120, 1, torch.bfloat16, True),
):
    a = torch.randn((m, k * (2 if strided else 1)), device="cuda", dtype=dtype)
    if strided:
        a = a[:, ::2]
    b = torch.randn((n, k), device="cuda", dtype=dtype)
    # A double-precision reference always delegates, independent of the candidate.
    expected = (a.double() @ b.double().T).to(dtype)
    os.environ["NINETOOTHED_METAX_GEMV_DISABLE"] = "1"
    baseline = a @ b.T
    os.environ["NINETOOTHED_METAX_GEMV_DISABLE"] = "0"
    before = replaced()
    actual = a @ b.T
    torch.cuda.synchronize()
    if dtype == torch.bfloat16:
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=2e-2)
    eligible = dtype == torch.bfloat16 and m == 1 and not strided and k in (5120, 8704)
    if eligible:
        assert replaced() > before, (n, k, "replacement not exercised")
    elif not strided:
        assert replaced() == before, (n, k, "unsupported case was replaced")
        # Check that delegation preserves the vendor result, including its
        # configured FP32 math mode; do not mistake TF32 error for a hook error.
        torch.testing.assert_close(actual, baseline, rtol=0, atol=0)
    print("PASS", n, k, m, str(dtype), "strided", strided, flush=True)
assert delegated() > 0
a = torch.randn((1,5120),device='cuda',dtype=torch.bfloat16)
b = torch.randn((128,5120),device='cuda',dtype=torch.bfloat16)
c = torch.randn((1,128),device='cuda',dtype=torch.bfloat16)
expected=(2*(a.double() @ b.double().T)+0.5*c.double()).to(c.dtype)
before=replaced()
actual=torch.addmm(c,a,b.T,alpha=2,beta=0.5)
torch.testing.assert_close(actual,expected,rtol=1e-2,atol=2e-2)
assert replaced()==before,'non-unit alpha/beta case must delegate'
print('PASS alpha/beta fallback',flush=True)
print("COUNTS", replaced(), delegated(), flush=True)
