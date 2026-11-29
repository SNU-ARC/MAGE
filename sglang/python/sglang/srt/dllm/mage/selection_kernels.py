"""Triton kernels for MAGE's top-k selection.

An entry is one (request, KV head). Its query rows are the G query heads of that KV head at
the B block positions, row r = position * G + g.

_importance scores every prefix token of an entry by the attention its rows pay it, using the
prefix-only LSE (base 2) that the selection forward's attention returns, and writes the
top-k row lengths. _commit_selection stores the top-k of each entry.
"""

import triton
import triton.language as tl

LOG2E = 1.4426950408889634


@triton.jit
def _importance(
    Q,
    K,
    REQ_TO_TOKEN,
    REQ_POOL_IDX,
    SEQ_LENS,
    SELECT,
    LSE,
    SCORES,
    LENGTHS,
    ROW_TO_REQ,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_r2t,
    stride_lt,
    stride_lh,
    stride_sc,
    batch_size,
    qk_scale_log2,
    NUM_KV_HEADS: tl.constexpr,
    G: tl.constexpr,
    B: tl.constexpr,
    R: tl.constexpr,
    D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # The key tiles of all selecting entries form one sequence, cut evenly across programs:
    # every program (and so every SM) gets the same work whatever the mix of prefix lengths.
    pid = tl.program_id(0)
    total = tl.zeros([], tl.int64)
    for b in range(0, batch_size):
        n_keys = tl.where(
            tl.load(SELECT + b) != 0, tl.maximum(tl.load(SEQ_LENS + b) - B, 0), 0
        )
        total += tl.cdiv(n_keys, BLOCK_N) * NUM_KV_HEADS
    lo = pid * total // tl.num_programs(0)
    hi = (pid + 1) * total // tl.num_programs(0)

    dims = tl.arange(0, D)
    first = tl.zeros([], tl.int64)
    for e in range(0, batch_size * NUM_KV_HEADS):
        b = e // NUM_KV_HEADS
        h = e % NUM_KV_HEADS
        # Rows that do not select get length 0, so top-k and the commit leave them untouched.
        n_keys = tl.where(
            tl.load(SELECT + b) != 0, tl.maximum(tl.load(SEQ_LENS + b) - B, 0), 0
        )
        req = tl.load(REQ_POOL_IDX + b)
        if pid == 0:
            tl.store(LENGTHS + e, n_keys.to(tl.int32))
            tl.store(ROW_TO_REQ + e, req.to(tl.int32))
        start = tl.maximum(lo - first, 0) * BLOCK_N
        end = tl.minimum((hi - first) * BLOCK_N, n_keys)
        first += tl.cdiv(n_keys, BLOCK_N)
        if start < end:
            if R <= BLOCK_R:
                # All query rows of the entry stay resident across its key tiles.
                rows = tl.arange(0, BLOCK_R)
                row_ok = rows < R
                t = b * B + rows // G
                hq = h * G + rows % G
                q = tl.load(
                    Q
                    + t[:, None] * stride_qt
                    + hq[:, None] * stride_qh
                    + dims[None, :],
                    mask=row_ok[:, None],
                    other=0.0,
                )
                lse = tl.load(
                    LSE + t * stride_lt + hq * stride_lh,
                    mask=row_ok,
                    other=float("inf"),
                )
            for n0 in range(start, end, BLOCK_N):
                offs = n0 + tl.arange(0, BLOCK_N)
                ok = offs < n_keys
                slot = tl.load(
                    REQ_TO_TOKEN + req * stride_r2t + offs, mask=ok, other=0
                ).to(tl.int64)
                k = tl.load(
                    K + slot[:, None] * stride_kt + h * stride_kh + dims[None, :],
                    mask=ok[:, None],
                    other=0.0,
                )
                if R <= BLOCK_R:
                    s = tl.dot(q, tl.trans(k)) * qk_scale_log2
                    imp = tl.sum(tl.exp2(s - lse[:, None]), axis=0)
                else:
                    imp = tl.zeros([BLOCK_N], tl.float32)
                    for r0 in range(0, R, BLOCK_R):
                        rows_t = r0 + tl.arange(0, BLOCK_R)
                        row_ok_t = rows_t < R
                        t_t = b * B + rows_t // G
                        hq_t = h * G + rows_t % G
                        q_t = tl.load(
                            Q
                            + t_t[:, None] * stride_qt
                            + hq_t[:, None] * stride_qh
                            + dims[None, :],
                            mask=row_ok_t[:, None],
                            other=0.0,
                        )
                        lse_t = tl.load(
                            LSE + t_t * stride_lt + hq_t * stride_lh,
                            mask=row_ok_t,
                            other=float("inf"),
                        )
                        s_t = tl.dot(q_t, tl.trans(k)) * qk_scale_log2
                        imp += tl.sum(tl.exp2(s_t - lse_t[:, None]), axis=0)
                tl.store(SCORES + e * stride_sc + offs, imp, mask=ok)


@triton.jit
def _commit_selection(
    SELECTED,
    SELECT,
    REQ_POOL_IDX,
    TOPK_IDX,
    stride_ir,
    stride_ih,
    NUM_KV_HEADS: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    e = tl.program_id(0)
    b = e // NUM_KV_HEADS
    h = e % NUM_KV_HEADS
    if tl.load(SELECT + b) == 0:
        return
    req = tl.load(REQ_POOL_IDX + b)
    for i in range(0, TOPK, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        ok = offs < TOPK
        idx = tl.load(SELECTED + e * TOPK + offs, mask=ok)
        tl.store(TOPK_IDX + req * stride_ir + h * stride_ih + offs, idx, mask=ok)
