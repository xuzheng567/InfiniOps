"""Independent FP64 recurrence and production-stride/state-pool qualification."""
import pytest
import itertools
import os
import torch
import infini.ops as ops


@pytest.fixture(params=("1", "chunk"), autouse=True)
def gdn_mode(request, monkeypatch):
    monkeypatch.setenv("INFINI_OPS_ENABLE_NINETOOTHED_METAX_GDN", request.param)


def require_provider(monkeypatch):
    if "metax" not in torch.__version__ or 9 not in ops.ChunkGatedDeltaRule.active_implementation_indices("metax"):
        pytest.skip("requires MetaX GDN implementation9")
    if "INFINI_OPS_ENABLE_NINETOOTHED_METAX_GDN" not in os.environ:
        monkeypatch.setenv("INFINI_OPS_ENABLE_NINETOOTHED_METAX_GDN", "1")


def reference(q, k, v, g, beta, state, norm):
    q = q[0].double().repeat_interleave(3, dim=1)
    k = k[0].double().repeat_interleave(3, dim=1)
    s = state.double().clone()
    result = []
    for t in range(q.size(0)):
        qi, ki = q[t], k[t]
        if norm:
            qi = qi * torch.rsqrt(qi.square().sum(-1, keepdim=True) + 1e-6)
            ki = ki * torch.rsqrt(ki.square().sum(-1, keepdim=True) + 1e-6)
        qi = qi * 128**-.5
        decay = g[0, t].double().exp()
        delta = beta[0, t].double()[:, None] * (v[0, t].double() - decay[:, None] * torch.einsum("hvk,hk->hv", s, ki))
        s = decay[:, None, None] * s + delta[:, :, None] * ki[:, None, :]
        result.append(torch.einsum("hvk,hk->hv", s, qi))
    return torch.stack(result)[None], s


@pytest.mark.parametrize("norm", (False, True))
@pytest.mark.parametrize("index_dtype", (torch.int32, torch.int64))
@pytest.mark.parametrize("strided", (False, True))
@pytest.mark.parametrize("packed_pool", (False, True))
def test_nt_gdn_fp64(norm, index_dtype, strided, packed_pool, monkeypatch):
    require_provider(monkeypatch)
    torch.manual_seed(20261204)
    t = 17
    if strided:
        combined = torch.randn((1, t, 5120), device="cuda", dtype=torch.bfloat16)
        q = combined[..., :1024].view(1, t, 8, 128)
        k = combined[..., 1024:2048].view(1, t, 8, 128)
        v = combined[..., 2048:].view(1, t, 24, 128)
        if not norm: k.mul_(.05)
    else:
        q = torch.randn((1, t, 8, 128), device="cuda", dtype=torch.bfloat16)
        k = torch.randn_like(q) * (1 if norm else .05)
        v = torch.randn((1, t, 24, 128), device="cuda", dtype=q.dtype)
    g = -torch.rand((1, t, 24), device="cuda") * .2
    beta = torch.rand_like(g)
    state = torch.randn((3 if packed_pool else 1, 24, 128, 128), device="cuda", dtype=q.dtype) * .1
    before = state.clone()
    out = torch.full_like(v, 7).contiguous()
    final = torch.empty_like(state[:1])
    cu = torch.tensor([3, 13], device="cuda", dtype=index_dtype) if packed_pool else None
    initial = torch.tensor([2], device="cuda", dtype=index_dtype) if packed_pool else None
    dest = torch.tensor([1], device="cuda", dtype=index_dtype) if packed_pool else None
    lo, hi = (3, 13) if packed_pool else (0, t)
    ref, sf = reference(q[:, lo:hi], k[:, lo:hi], v[:, lo:hi], g[:, lo:hi], beta[:, lo:hi], before[2 if packed_pool else 0], norm)
    ops.chunk_gated_delta_rule(q, k, v, g, beta, state, cu, initial, dest,
        out, None if packed_pool else final, norm, 64,
        stream=torch.cuda.current_stream().cuda_stream, implementation_index=9)
    torch.testing.assert_close(out[:, lo:hi], ref.to(q.dtype), rtol=.02, atol=.005)
    torch.testing.assert_close(state[1] if packed_pool else final[0], sf.to(q.dtype), rtol=.02, atol=.005)
    if packed_pool:
        torch.testing.assert_close(out[:, :lo], torch.full_like(out[:, :lo], 7), rtol=0, atol=0)
        torch.testing.assert_close(out[:, hi:], torch.full_like(out[:, hi:], 7), rtol=0, atol=0)
        torch.testing.assert_close(state[[0, 2]], before[[0, 2]], rtol=0, atol=0)
    else:
        torch.testing.assert_close(state, before, rtol=0, atol=0)


@pytest.mark.parametrize("t", (65, 128))
@pytest.mark.parametrize("strong_gate", (False, True))
def test_correlated_keys(t, strong_gate, monkeypatch):
    """Neumann powers can overflow for correlated keys with a bounded inverse."""
    require_provider(monkeypatch)
    torch.manual_seed(1942)
    q = torch.randn((1, t, 8, 128), device="cuda", dtype=torch.bfloat16)
    k = (torch.randn((1, 1, 8, 128), device="cuda") + .01 * torch.randn(q.shape, device="cuda")).to(q.dtype)
    v = torch.randn((1, t, 24, 128), device="cuda", dtype=q.dtype) * 3
    g = -torch.rand((1, t, 24), device="cuda") * (.02 if not strong_gate else 8.)
    beta = torch.full_like(g, .99)
    state = torch.randn((1, 24, 128, 128), device="cuda", dtype=q.dtype) * .1
    out = torch.empty_like(v)
    final = torch.empty_like(state)
    expected, sf = reference(q, k, v, g, beta, state[0], True)
    ops.chunk_gated_delta_rule(q, k, v, g, beta, state, None, None, None,
        out, final, True, 64, stream=torch.cuda.current_stream().cuda_stream,
        implementation_index=9)
    torch.testing.assert_close(out, expected.to(q.dtype), rtol=.02, atol=.005)
    torch.testing.assert_close(final[0], sf.to(q.dtype), rtol=.02, atol=.005)


@pytest.mark.parametrize("packed,indexed,write_pool", tuple(itertools.product((False, True), repeat=3)))
@pytest.mark.parametrize("index_dtype", (torch.int32, torch.int64))
def test_nt_gdn_index_combinations(packed, indexed, write_pool, index_dtype, monkeypatch):
    require_provider(monkeypatch)
    torch.manual_seed(20261204)
    q = torch.randn((1, 7, 8, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn((1, 7, 24, 128), device="cuda", dtype=q.dtype)
    g = -torch.rand((1, 7, 24), device="cuda") * .2
    beta = torch.rand_like(g)
    state = torch.randn((3, 24, 128, 128), device="cuda", dtype=q.dtype) * .1
    before = state.clone()
    final = torch.empty_like(state[:1])
    out = torch.full_like(v, 7)
    cu = torch.tensor([1, 5], device="cuda", dtype=index_dtype) if packed else None
    initial = torch.tensor([2], device="cuda", dtype=index_dtype) if indexed else None
    dest = torch.tensor([1], device="cuda", dtype=index_dtype) if write_pool else None
    lo, hi = (1, 5) if packed else (0, 7)
    expected, sf = reference(q[:, lo:hi], k[:, lo:hi], v[:, lo:hi], g[:, lo:hi], beta[:, lo:hi], before[2 if indexed else 0], True)
    ops.chunk_gated_delta_rule(q, k, v, g, beta, state, cu, initial, dest,
        out, None if write_pool else final, True, 64,
        stream=torch.cuda.current_stream().cuda_stream, implementation_index=9)
    torch.testing.assert_close(out[:, lo:hi], expected.to(q.dtype), rtol=.02, atol=.005)
    torch.testing.assert_close(state[1] if write_pool else final[0], sf.to(q.dtype), rtol=.02, atol=.005)
    untouched = [0, 2] if write_pool else [0, 1, 2]
    torch.testing.assert_close(state[untouched], before[untouched], rtol=0, atol=0)
