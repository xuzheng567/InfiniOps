import infini.ops as ops
import pytest
import torch


def _require_metax_norms():
    if "metax" not in torch.__version__:
        pytest.skip("MetaX NineToothed qualification")
    if 9 not in ops.RmsNorm.active_implementation_indices("metax"):
        pytest.skip("build WITH_NINETOOTHED for MetaX norms")


@pytest.mark.parametrize("rows", (1, 3, 128, 512))
@pytest.mark.parametrize("epsilon", (1e-6, 1e-3))
@pytest.mark.parametrize("fused", (False, True))
def test_metax_ninetoothed_norm(rows, epsilon, fused, monkeypatch):
    _require_metax_norms()
    monkeypatch.setenv("INFINI_OPS_ENABLE_NINETOOTHED_METAX_NORM", "1")
    torch.manual_seed(20261203)
    x = torch.randn((rows, 5120), device="cuda", dtype=torch.bfloat16)
    residual = torch.randn_like(x)
    weight = torch.randn(5120, device="cuda", dtype=x.dtype)
    value = (x.float() + residual.float()).to(x.dtype) if fused else x.clone()
    expected = (value.float() * torch.rsqrt(
        value.float().square().mean(-1, keepdim=True) + epsilon
    ) * weight.float()).to(x.dtype)
    stream = torch.cuda.current_stream().cuda_stream
    if fused:
        ops.fused_add_rms_norm(x, residual, weight, epsilon,
                              stream=stream, implementation_index=9)
        torch.testing.assert_close(residual, value, rtol=0, atol=0)
        actual = x
    else:
        actual = torch.empty_like(x)
        ops.rms_norm(x, weight, epsilon, actual, stream=stream, implementation_index=9)
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=1e-2)


def test_metax_ninetoothed_norm_native_fallback_other_widths(monkeypatch):
    _require_metax_norms()
    monkeypatch.setenv("INFINI_OPS_ENABLE_NINETOOTHED_METAX_NORM", "1")
    x = torch.randn((3, 4096), device="cuda", dtype=torch.bfloat16)
    weight = torch.ones(4096, device="cuda", dtype=x.dtype)
    out = torch.empty_like(x)
    ops.rms_norm(x, weight, 1e-6, out,
                 stream=torch.cuda.current_stream().cuda_stream, implementation_index=9)
    ref = (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)).to(x.dtype)
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=1e-2)
