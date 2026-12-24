"""Experimental C550 GDN: NineToothed FP32 q/k preparation + register state.

The recurrence is handwritten Triton, not claimed as NineToothed-generated.
It retains the native FP32 state and avoids rounding normalized q/k to BF16.
Algorithm references and qualification limits are recorded in REFERENCE.md.
"""
import ninetoothed as nt
import ninetoothed.language as ntl
import triton
import triton.language as tl


def prepare_layout(x, scale, out):
    return x.tile((1, 1, 128)), scale, out.tile((1, 1, 128))


def prepare_normalized(x, scale, out):
    value = x.to(ntl.float32)
    out = value * (ntl.rsqrt(ntl.sum(value * value) + 1e-6) * scale)


def prepare_unnormalized(x, scale, out):
    out = x.to(ntl.float32) * scale


def prepare_tensors():
    return (nt.Tensor(3, dtype="bfloat16", other=0),
            nt.Tensor(0, dtype="float32"), nt.Tensor(3, dtype="float32"))


@triton.jit
def register_recurrence(Q, K, V, G, Beta, State, Out, Final, Cu, Initial, Dest,
                        T, Pool, VS, HK: tl.constexpr, HV: tl.constexpr,
                        PACKED: tl.constexpr, INDEXED: tl.constexpr,
                        WRITE_POOL: tl.constexpr, BV: tl.constexpr):
    bh = tl.program_id(0)
    b = bh // HV
    h = bh % HV
    kh = h // (HV // HK)
    vi = tl.program_id(1) * BV + tl.arange(0, BV)
    ki = tl.arange(0, 128)
    begin = 0
    end = T
    tb = b
    if PACKED:
        begin = tl.load(Cu + b)
        end = tl.load(Cu + b + 1)
        tb = 0
    read_slot = b
    if INDEXED:
        read_slot = tl.load(Initial + b)
    write_slot = b
    if WRITE_POOL:
        write_slot = tl.load(Dest + b)
    # Match the native invalid-slot/invalid-packed-range no-write behavior.
    if (read_slot >= 0) & (read_slot < Pool) & (write_slot >= 0) & (write_slot < Pool) & (begin >= 0) & (end >= begin) & (end <= T):
        s = tl.load(State + ((read_slot * HV + h) * 128 + vi[:, None]) * 128 + ki[None, :]).to(tl.float32)
        for t in range(begin, end):
            q = tl.load(Q + ((tb * T + t) * HK + kh) * 128 + ki)
            k = tl.load(K + ((tb * T + t) * HK + kh) * 128 + ki)
            value = tl.load(V + (tb * T + t) * VS + h * 128 + vi).to(tl.float32)
            decay = tl.exp(tl.load(G + (tb * T + t) * HV + h).to(tl.float32))
            beta = tl.load(Beta + (tb * T + t) * HV + h).to(tl.float32)
            projected = tl.sum(s * k[None, :], axis=1)
            delta = beta * (value - decay * projected)
            s = decay * s + delta[:, None] * k[None, :]
            result = tl.sum(s * q[None, :], axis=1)
            tl.store(Out + ((tb * T + t) * HV + h) * 128 + vi, result)
        if WRITE_POOL:
            tl.store(State + ((write_slot * HV + h) * 128 + vi[:, None]) * 128 + ki[None, :], s)
        else:
            tl.store(Final + ((b * HV + h) * 128 + vi[:, None]) * 128 + ki[None, :], s)
