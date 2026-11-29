"""Triton attention kernels for MAGE denoising forwards.

An entry is one (request, KV head). Its query rows are the G query heads of that KV head at
the B block positions, row r = position * G + g. Keys come from three sources, each split
across programs and written as partial (o, m, l) in base-2 units, then merged by _merge:

  prefix  every prefix token (rows whose request starts a block in a mixed batch)
  sparse  the top-k prefix tokens chosen at the selection forward (the other rows)
  block   the B tokens of the current block

_merge also writes the prefix-only LSE of the selecting rows, which normalizes their ranking.
"""

import triton
import triton.language as tl

LOG2E = 1.4426950408889634

SRC_PREFIX = 0
SRC_SPARSE = 1
SRC_BLOCK = 2


@triton.jit
def _partial_attention(
    Q,
    K,
    V,
    KB,
    VB,
    REQ_TO_TOKEN,
    REQ_POOL_IDX,
    SEQ_LENS,
    SELECT,
    TOPK_IDX,
    O_PART,
    M_PART,
    L_PART,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_kbt,
    stride_kbh,
    stride_r2t,
    stride_ir,
    stride_ih,
    split_base,
    num_splits,
    total_splits,
    qk_scale_log2,
    NUM_KV_HEADS: tl.constexpr,
    G: tl.constexpr,
    B: tl.constexpr,
    R: tl.constexpr,
    D: tl.constexpr,
    TOPK: tl.constexpr,
    SRC: tl.constexpr,
    ALL_SPARSE: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    e = tl.program_id(0)
    rt = tl.program_id(1)
    sp = tl.program_id(2)
    b = e // NUM_KV_HEADS
    h = e % NUM_KV_HEADS

    rows = rt * BLOCK_R + tl.arange(0, BLOCK_R)
    row_ok = rows < R
    pos = rows // G
    head = h * G + rows % G
    dims = tl.arange(0, D)

    prefix_len = tl.maximum(tl.load(SEQ_LENS + b) - B, 0)
    if SRC == 2:
        n_keys = B
    else:
        if ALL_SPARSE:
            sel = 0
        else:
            sel = tl.load(SELECT + b)
        if SRC == 0:
            n_keys = tl.where(sel != 0, prefix_len, 0)
        else:
            n_keys = tl.where(sel != 0, 0, tl.minimum(prefix_len, TOPK))
    chunk = tl.cdiv(tl.cdiv(n_keys, num_splits), BLOCK_N) * BLOCK_N
    start = sp * chunk
    end = tl.minimum(start + chunk, n_keys)

    m = tl.full([BLOCK_R], float("-inf"), tl.float32)
    l = tl.zeros([BLOCK_R], tl.float32)
    acc = tl.zeros([BLOCK_R, D], tl.float32)

    if start < end:
        q = tl.load(
            Q
            + (b * B + pos)[:, None] * stride_qt
            + head[:, None] * stride_qh
            + dims[None, :],
            mask=row_ok[:, None],
            other=0.0,
        )
        req = tl.load(REQ_POOL_IDX + b)
        for n0 in range(start, end, BLOCK_N):
            offs = n0 + tl.arange(0, BLOCK_N)
            ok = offs < end
            if SRC == 2:
                kv = (b * B + offs)[:, None]
                k = tl.load(
                    KB + kv * stride_kbt + h * stride_kbh + dims[None, :],
                    mask=ok[:, None],
                    other=0.0,
                )
                v = tl.load(
                    VB + kv * stride_kbt + h * stride_kbh + dims[None, :],
                    mask=ok[:, None],
                    other=0.0,
                )
            else:
                if SRC == 0:
                    slot = tl.load(
                        REQ_TO_TOKEN + req * stride_r2t + offs, mask=ok, other=0
                    )
                else:
                    slot = tl.load(
                        TOPK_IDX + req * stride_ir + h * stride_ih + offs,
                        mask=ok,
                        other=-1,
                    )
                    ok = ok & (slot >= 0)
                kv = tl.maximum(slot, 0).to(tl.int64)[:, None]
                k = tl.load(
                    K + kv * stride_kt + h * stride_kh + dims[None, :],
                    mask=ok[:, None],
                    other=0.0,
                )
                v = tl.load(
                    V + kv * stride_kt + h * stride_kh + dims[None, :],
                    mask=ok[:, None],
                    other=0.0,
                )
            s = tl.dot(q, tl.trans(k)) * qk_scale_log2
            s = tl.where(ok[None, :], s, float("-inf"))
            m_new = tl.maximum(m, tl.max(s, axis=1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            p = tl.exp2(s - m_safe[:, None])
            alpha = tl.exp2(m - m_safe)
            l = l * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m = m_new

    base = (e * total_splits + split_base + sp) * R + rows
    tl.store(M_PART + base, m, mask=row_ok)
    tl.store(L_PART + base, l, mask=row_ok)
    # _merge reads o only where l > 0, so empty splits skip the store.
    if start < end:
        tl.store(O_PART + base[:, None] * D + dims[None, :], acc, mask=row_ok[:, None])


@triton.jit
def _merge(
    O_PART,
    M_PART,
    L_PART,
    OUT,
    LSE_PREFIX,
    stride_ot,
    stride_oh,
    stride_lt,
    stride_lh,
    total_splits,
    prefix_splits,
    NUM_KV_HEADS: tl.constexpr,
    G: tl.constexpr,
    B: tl.constexpr,
    R: tl.constexpr,
    D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    WRITE_LSE: tl.constexpr,
):
    e = tl.program_id(0)
    rt = tl.program_id(1)
    b = e // NUM_KV_HEADS
    h = e % NUM_KV_HEADS
    rows = rt * BLOCK_R + tl.arange(0, BLOCK_R)
    row_ok = rows < R
    dims = tl.arange(0, D)

    m = tl.full([BLOCK_R], float("-inf"), tl.float32)
    for s in range(0, total_splits):
        m = tl.maximum(
            m,
            tl.load(
                M_PART + (e * total_splits + s) * R + rows,
                mask=row_ok,
                other=float("-inf"),
            ),
        )
    m_safe = tl.where(m == float("-inf"), 0.0, m)

    l = tl.zeros([BLOCK_R], tl.float32)
    l_prefix = tl.zeros([BLOCK_R], tl.float32)
    acc = tl.zeros([BLOCK_R, D], tl.float32)
    for s in range(0, total_splits):
        base = (e * total_splits + s) * R + rows
        ls = tl.load(L_PART + base, mask=row_ok, other=0.0)
        w = tl.where(
            ls > 0,
            tl.exp2(tl.load(M_PART + base, mask=row_ok, other=0.0) - m_safe),
            0.0,
        )
        l += ls * w
        if s < prefix_splits:
            l_prefix += ls * w
        o = tl.load(
            O_PART + base[:, None] * D + dims[None, :],
            mask=row_ok[:, None] & (ls[:, None] > 0),
            other=0.0,
        )
        acc += o * w[:, None]

    out = acc / tl.where(l > 0, l, 1.0)[:, None]
    t = b * B + rows // G
    hq = h * G + rows % G
    tl.store(
        OUT + t[:, None] * stride_ot + hq[:, None] * stride_oh + dims[None, :],
        out.to(OUT.dtype.element_ty),
        mask=row_ok[:, None],
    )
    if WRITE_LSE:
        lse = tl.where(l_prefix > 0, m_safe + tl.log2(l_prefix), float("inf"))
        tl.store(LSE_PREFIX + t * stride_lt + hq * stride_lh, lse, mask=row_ok)
