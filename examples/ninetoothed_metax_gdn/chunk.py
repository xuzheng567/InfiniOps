"""Chunk matrices; FP32 intermediates, optional split-FP16 dots.

Independent GDN equations and block-recursive triangular inverse.
State/output stages are handwritten Triton; NT W/U generation is a separate probe.
"""
import triton
import triton.language as tl


@triton.jit
def dot32(a, b, SPLIT: tl.constexpr):
    if SPLIT == 2:
        return tl.dot(a.to(tl.float16), b.to(tl.float16))
    elif SPLIT:
        ah = a.to(tl.float16)
        bh = b.to(tl.float16)
        al = (a - ah.to(tl.float32)).to(tl.float16)
        bl = (b - bh.to(tl.float32)).to(tl.float16)
        result = tl.dot(ah, bh)
        result += tl.dot(ah, bl)
        result += tl.dot(al, bh)
        return result
    else:
        return tl.dot(a, b, input_precision="ieee")


@triton.jit
def chunk_gates(G, Cum, T, NC, BT: tl.constexpr, Cu=None, PACKED: tl.constexpr=False):
    c = tl.program_id(0)
    h = tl.program_id(1)
    row = tl.arange(0, BT)
    begin = 0
    end = T
    if PACKED:
        begin = tl.load(Cu)
        end = tl.load(Cu + 1)
    t = begin + c * BT + row
    gate = tl.load(G + t * 24 + h, mask=(t >= 0) & (t < T) & (t < end), other=0).to(tl.float32)
    tl.store(Cum + (h * NC + c) * BT + row, tl.cumsum(gate))


@triton.jit
def prepare_chunks(K, V, G, Beta, W, U, Cum, Inv, Rhs,
                   T, VS, NC, BT: tl.constexpr,
                   SPLIT: tl.constexpr, FUSED: tl.constexpr, Cu=None, PACKED: tl.constexpr=False):
    c = tl.program_id(0)
    h = tl.program_id(1)
    row = tl.arange(0, BT)
    d = tl.arange(0, 128)
    begin = 0
    end = T
    if PACKED:
        begin = tl.load(Cu)
        end = tl.load(Cu + 1)
    t = begin + c * BT + row
    valid = (t >= 0) & (t < T) & (t < end)
    kk = tl.load(K + (t[:, None] * 8 + h // 3) * 128 + d[None, :], mask=valid[:, None], other=0)
    vv = tl.load(V + t[:, None] * VS + h * 128 + d[None, :], mask=valid[:, None], other=0).to(tl.float32)
    beta = tl.load(Beta + t * 24 + h, mask=valid, other=0).to(tl.float32)
    cg = tl.load(Cum + (h * NC + c) * BT + row)
    lower = row[:, None] > row[None, :]
    decay = tl.exp(tl.where(lower, cg[:, None] - cg[None, :], 0.))
    negative_l = tl.where(lower, -beta[:, None] * dot32(kk, tl.trans(kk), SPLIT) * decay, 0.)
    # Invert disjoint 2x2 blocks, then join adjacent blocks. For
    # [[A,0],[C,D]], the inverse off-diagonal is -inv(D) @ C @ inv(A).
    # Unlike a Neumann expansion, this avoids huge cancelling powers for
    # highly correlated keys, even though the exact inverse is well behaved.
    inverse = tl.cast(row[:, None] == row[None, :], tl.float32) + tl.where(row[:, None] // 2 == row[None, :] // 2, negative_l, 0.)
    for level in tl.static_range(1, 6 if BT == 64 else 5 if BT == 32 else 4):
        width = 1 << level
        cross = (row[:, None] // (2 * width) == row[None, :] // (2 * width)) & (row[:, None] % (2 * width) >= width) & (row[None, :] % (2 * width) < width)
        coupling = tl.where(cross, negative_l, 0.)
        inverse = inverse + dot32(dot32(inverse, coupling, SPLIT), inverse, SPLIT)
    weighted_k = beta[:, None] * tl.exp(cg)[:, None] * kk
    weighted_v = beta[:, None] * vv
    block = h * NC + c
    off = block * BT * 128 + row[:, None] * 128 + d[None, :]
    tl.store(Cum + block * BT + row, cg)
    if FUSED:
        tl.store(W + off, dot32(inverse, weighted_k, SPLIT))
        tl.store(U + off, dot32(inverse, weighted_v, SPLIT))
    else:
        tl.store(Inv + block * BT * BT + row[:, None] * BT + row[None, :], inverse)
        tl.store(Rhs + block * BT * 256 + row[:, None] * 256 + d[None, :], weighted_k)
        tl.store(Rhs + block * BT * 256 + row[:, None] * 256 + 128 + d[None, :], weighted_v)


@triton.jit
def chunk_state_output(Q, K, W, U, Cum, State, Out, Final,
                       T, NC, BT: tl.constexpr, BV: tl.constexpr,
                       SPLIT: tl.constexpr, COMBINED: tl.constexpr, Cu=None, Initial=None, Dest=None, Pool=1,
                       PACKED: tl.constexpr=False, INDEXED: tl.constexpr=False, WRITE_POOL: tl.constexpr=False):
    h = tl.program_id(0)
    vd = tl.program_id(1) * BV + tl.arange(0, BV)
    kd = tl.arange(0, 128)
    row = tl.arange(0, BT)
    # Internal state orientation K,V; external contract V,K.
    begin = 0
    end = T
    if PACKED:
        begin = tl.load(Cu)
        end = tl.load(Cu + 1)
    read_slot = tl.full((), 0, tl.int32)
    write_slot = tl.full((), 0, tl.int32)
    if INDEXED:
        read_slot = tl.load(Initial)
    if WRITE_POOL:
        write_slot = tl.load(Dest)
    valid = (read_slot >= 0) & (read_slot < Pool) & (write_slot >= 0) & (write_slot < Pool) & (begin >= 0) & (end >= begin) & (end <= T)
    read_slot = read_slot.to(tl.int64)
    write_slot = write_slot.to(tl.int64)
    state = tl.trans(tl.load(State + ((read_slot * 24 + h) * 128 + vd[:, None]) * 128 + kd[None, :], mask=valid, other=0)).to(tl.float32)
    for c in range(NC):
        t = begin + c * BT + row
        block = h * NC + c
        mask = valid & (t >= 0) & (t < T) & (t < end)
        q = tl.load(Q + (t[:, None] * 8 + h // 3) * 128 + kd[None, :], mask=mask[:, None], other=0)
        k = tl.load(K + (t[:, None] * 8 + h // 3) * 128 + kd[None, :], mask=mask[:, None], other=0)
        if COMBINED:
            w = tl.load(W + block * BT * 256 + row[:, None] * 256 + kd[None, :])
            u = tl.load(W + block * BT * 256 + row[:, None] * 256 + 128 + vd[None, :])
        else:
            w = tl.load(W + block * BT * 128 + row[:, None] * 128 + kd[None, :])
            u = tl.load(U + block * BT * 128 + row[:, None] * 128 + vd[None, :])
        g = tl.load(Cum + block * BT + row)
        glast = tl.load(Cum + block * BT + BT - 1)
        delta = u - dot32(w, state, SPLIT)
        causal = row[:, None] >= row[None, :]
        score = tl.where(causal, dot32(q, tl.trans(k), SPLIT) * tl.exp(tl.where(causal, g[:, None] - g[None, :], 0.)), 0.)
        out = tl.exp(g)[:, None] * dot32(q, state, SPLIT) + dot32(score, delta, SPLIT)
        tl.store(Out + (t[:, None] * 24 + h) * 128 + vd[None, :], out, mask=mask[:, None])
        decayed_k = k * tl.exp(glast - g)[:, None]
        # Preserve low parts at chunk boundaries: rounding the state-update
        # product once to FP16 accumulates drift for highly correlated keys.
        state = tl.exp(glast) * state + dot32(tl.trans(decayed_k), delta, 1 if SPLIT == 2 else SPLIT)
    if WRITE_POOL:
        tl.store(State + ((write_slot * 24 + h) * 128 + vd[:, None]) * 128 + kd[None, :], tl.trans(state), mask=valid)
    else:
        tl.store(Final + (h * 128 + vd[:, None]) * 128 + kd[None, :], tl.trans(state), mask=valid)
