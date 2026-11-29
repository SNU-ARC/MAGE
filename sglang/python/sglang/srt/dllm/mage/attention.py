"""MAGE attention: exact selection at the first forward of a block, sparse attention after.

A request's first forward of a block is a selection forward: its queries attend the whole
prefix and the block, and MAGE ranks the prefix tokens of each KV head by the attention the
block's queries pay them (softmax over the prefix, summed over the G query heads and B
positions), keeping the top-k per layer. The ranking reuses the prefix-only LSE of the exact
attention, so it reads the prefix keys once more, and runs on side streams overlapped with
the rest of the forward. The request's other forwards of the block are sparse: they attend
only those k prefix tokens and the block itself.

Each batch runs one of four CUDA graph variants:
  select  every request starts a block: dense FlashInfer attention and the ranking
  dense   prompt blocks (no [MASK]): dense FlashInfer attention, no ranking
  mixed   some requests start a block: Triton attention, dense over the prefix for those
          requests and sparse for the others
  sparse  no request starts a block
"""

from __future__ import annotations

import logging
from typing import Optional, Sequence

import flashinfer
import torch
import triton

from sglang.srt.dllm.mage import attention_kernels as ak
from sglang.srt.dllm.mage import selection_kernels as sk
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.model_executor.runner_utils.capture_mode import (
    get_capture_attention_variant,
)
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)

MAGE_SELECT = "mage_select"
MAGE_MIXED = "mage_mixed"
MAGE_SPARSE = "mage_sparse"
MAGE_DENSE = "mage_dense"

# 64 rows x head_dim 128 fp32 accumulators fit in registers at 4 warps.
_BLOCK_R = 64
_BLOCK_N = 64
# Selection streams; more lets later layers start while earlier ones still run.
_NUM_SLOTS = 4


class MageGraphVariants:
    # Variants that hold more workspace first, as captures share one graph memory pool.
    capture_labels = (MAGE_MIXED, MAGE_SELECT, MAGE_DENSE, MAGE_SPARSE)

    def __init__(self, attention: "MageAttention"):
        self.attention = attention

    def select(self, forward_batch, capture_batch_size: Optional[int] = None) -> str:
        return self.attention.phase()


class MageAttention:
    """Per-layer MAGE attention used by the FlashInfer backend for denoising forwards."""

    def __init__(
        self,
        *,
        block_size: int,
        topk: int,
        dense_layers: Sequence[int],
        token_to_kv_pool,
        req_to_token: torch.Tensor,
        num_q_heads: int,
        max_batch_size: int,
        device: torch.device,
    ):
        if type(token_to_kv_pool) is not MHATokenToKVPool:
            raise ValueError(
                f"MAGE needs a plain MHA KV pool, got {type(token_to_kv_pool).__name__}"
            )
        self.block_size = block_size
        self.topk = topk
        self.dense_layers = frozenset(dense_layers)
        self.pool = token_to_kv_pool
        self.req_to_token = req_to_token
        self.max_batch_size = max_batch_size
        self.device = device
        self.num_sms = torch.cuda.get_device_properties(device).multi_processor_count

        self.select = torch.zeros(max_batch_size, dtype=torch.int32, device=device)
        self._select_host = torch.zeros(
            max_batch_size, dtype=torch.int32, pin_memory=True
        )
        self._phase = MAGE_SELECT
        # Allocated here, outside any graph capture: buffers first touched inside a capture
        # would live in the graph pool, where other captured graphs reuse their memory.
        num_kv_heads = token_to_kv_pool.head_num
        # Selected prefix slots per layer: [request slot, kv head, topk], -1 = empty.
        self.selected = {
            layer_id: torch.full(
                (req_to_token.shape[0], num_kv_heads, topk),
                -1,
                dtype=torch.int32,
                device=device,
            )
            for layer_id in range(
                token_to_kv_pool.start_layer,
                token_to_kv_pool.start_layer + token_to_kv_pool.layer_num,
            )
            if layer_id not in self.dense_layers
        }
        self._workspace = self._alloc_workspace(
            num_kv_heads=num_kv_heads,
            num_q_heads=num_q_heads,
            head_dim=token_to_kv_pool.head_dim,
        )
        # Selections run on a few side streams, round-robin over the layers, and the main
        # stream waits for them once, at the end of the forward. Each stream owns the inputs
        # it reads (copies of q and the LSE) and its scratch, so the main stream never stalls.
        layers = sorted(self.selected)
        self._slot_of = {layer_id: i % _NUM_SLOTS for i, layer_id in enumerate(layers)}
        self._slots = [
            self._alloc_slot(
                num_kv_heads=num_kv_heads,
                num_q_heads=num_q_heads,
                head_dim=token_to_kv_pool.head_dim,
            )
            for _ in range(min(_NUM_SLOTS, len(layers)))
        ]
        self._pending: list = []

    def graph_variants(self) -> MageGraphVariants:
        return MageGraphVariants(self)

    def phase(self) -> str:
        variant = get_capture_attention_variant()
        if variant in (MAGE_SELECT, MAGE_MIXED, MAGE_DENSE, MAGE_SPARSE):
            return variant
        return self._phase

    def uses_mage(self, layer_id: int, forward_batch, num_tokens: int) -> bool:
        return (
            forward_batch.forward_mode.is_dllm_extend()
            and layer_id not in self.dense_layers
            and num_tokens == forward_batch.batch_size * self.block_size
        )

    def needs_flashinfer_plan(self, forward_batch) -> bool:
        """Whether this forward runs FlashInfer attention: selection batches, dense layers,
        and forwards MAGE does not handle (prompt chunks)."""
        return (
            self._phase in (MAGE_SELECT, MAGE_DENSE)
            or bool(self.dense_layers)
            or forward_batch.input_ids.shape[0]
            != forward_batch.batch_size * self.block_size
        )

    def set_selection_rows(self, first: Sequence[bool], masked: Sequence[bool]) -> None:
        """Set the next forward's rows; called before every forward.

        first: the row runs the first forward of its block (dense attention over the prefix);
        masked: its block has [MASK] tokens, so it selects. A first forward without masks is
        a prompt block, which needs dense attention but no selection.
        """
        if all(first):
            rows = masked
            self._phase = MAGE_SELECT if any(masked) else MAGE_DENSE
        else:
            # A batch with denoising rows holds no prompt blocks: first forwards all select.
            rows = first
            self._phase = MAGE_MIXED if any(first) else MAGE_SPARSE
        # Reusing one pinned buffer is safe: every denoising step syncs the host on its
        # unmasking result before the next forward is prepared.
        host = self._select_host
        host.zero_()
        host[: len(rows)] = torch.tensor(rows, dtype=torch.int32)
        self.select.copy_(host, non_blocking=True)

    def forward_triton(
        self, q, k, v, layer, forward_batch, *, mixed: bool
    ) -> torch.Tensor:
        """Sparse forward, or mixed forward that also ranks the prefix of the selecting rows."""
        num_kv_heads = layer.tp_k_head_num
        group = layer.tp_q_head_num // num_kv_heads
        head_dim = layer.head_dim
        rows = group * self.block_size
        entries = forward_batch.batch_size * num_kv_heads
        ws = self._workspace
        topk_idx = self.selected[layer.layer_id]

        q = q.contiguous().view(-1, layer.tp_q_head_num, head_dim)
        k = k.view(-1, num_kv_heads, head_dim)
        v = v.view(-1, num_kv_heads, head_dim)
        key_cache = self.pool.get_key_buffer(layer.layer_id)
        value_cache = self.pool.get_value_buffer(layer.layer_id)

        r_tiles = triton.cdiv(rows, _BLOCK_R)
        prefix_splits = self._prefix_splits(entries * r_tiles) if mixed else 0
        sparse_splits = self._sparse_splits(entries * r_tiles)
        total_splits = prefix_splits + sparse_splits + 1
        n = entries * total_splits * rows
        o_part, m_part, l_part = ws["o"][: n * head_dim], ws["m"][:n], ws["l"][:n]
        common = dict(
            NUM_KV_HEADS=num_kv_heads,
            G=group,
            B=self.block_size,
            R=rows,
            D=head_dim,
            TOPK=self.topk,
            ALL_SPARSE=not mixed,
            BLOCK_R=_BLOCK_R,
            BLOCK_N=_BLOCK_N,
            num_warps=4,
            num_stages=2,
        )
        sources = [
            (ak.SRC_SPARSE, prefix_splits, sparse_splits),
            (ak.SRC_BLOCK, prefix_splits + sparse_splits, 1),
        ]
        if mixed:
            sources.insert(0, (ak.SRC_PREFIX, 0, prefix_splits))
        for src, base, splits in sources:
            ak._partial_attention[(entries, r_tiles, splits)](
                q,
                key_cache,
                value_cache,
                k,
                v,
                self.req_to_token,
                forward_batch.req_pool_indices,
                forward_batch.seq_lens,
                self.select,
                topk_idx,
                o_part,
                m_part,
                l_part,
                q.stride(0),
                q.stride(1),
                key_cache.stride(0),
                key_cache.stride(1),
                k.stride(0),
                k.stride(1),
                self.req_to_token.stride(0),
                topk_idx.stride(0),
                topk_idx.stride(1),
                base,
                splits,
                total_splits,
                layer.scaling * ak.LOG2E,
                SRC=src,
                **common,
            )
        out = torch.empty_like(q)
        lse = ws["lse"][: q.shape[0] * q.shape[1]].view(q.shape[0], q.shape[1])
        ak._merge[(entries, r_tiles)](
            o_part,
            m_part,
            l_part,
            out,
            lse,
            out.stride(0),
            out.stride(1),
            lse.stride(0),
            lse.stride(1),
            total_splits,
            prefix_splits,
            NUM_KV_HEADS=num_kv_heads,
            G=group,
            B=self.block_size,
            R=rows,
            D=head_dim,
            BLOCK_R=_BLOCK_R,
            WRITE_LSE=mixed,
            num_warps=4,
        )
        if mixed:
            self.select_topk(
                q=q, lse_prefix=lse, layer=layer, forward_batch=forward_batch
            )
        return out.view(-1, layer.tp_q_head_num * head_dim)

    def select_topk(self, *, q, lse_prefix, layer, forward_batch) -> None:
        """Rank the prefix of each selecting request and store its top-k for this layer.

        lse_prefix: [num_tokens, num_q_heads] fp32, base-2 LSE of attention over the prefix only.
        """
        slot = self._slots[self._slot_of[layer.layer_id]]
        q_own = slot["q"][: q.shape[0]]
        q_own.copy_(q.view(q_own.shape))
        lse_own = slot["lse"][: lse_prefix.numel()].view(lse_prefix.shape)
        lse_own.copy_(lse_prefix)
        stream = slot["stream"]
        stream.wait_stream(torch.cuda.current_stream())
        # Eager mode only: keep the batch tensors alive until the side stream is done.
        for t in (forward_batch.seq_lens, forward_batch.req_pool_indices):
            t.record_stream(stream)
        with torch.cuda.stream(stream):
            self._select_topk(
                q=q_own,
                lse_prefix=lse_own,
                layer=layer,
                forward_batch=forward_batch,
                slot=slot,
            )
            done = torch.cuda.Event()
            done.record(stream)
        self._pending.append(done)

    def join(self) -> None:
        """Make the main stream wait for every pending selection; ends every model forward,
        since a captured graph must rejoin its side streams."""
        main = torch.cuda.current_stream()
        for event in self._pending:
            main.wait_event(event)
        self._pending = []

    def _select_topk(self, *, q, lse_prefix, layer, forward_batch, slot) -> None:
        num_kv_heads = layer.tp_k_head_num
        group = layer.tp_q_head_num // num_kv_heads
        head_dim = layer.head_dim
        bs = forward_batch.batch_size
        entries = bs * num_kv_heads
        rows = group * self.block_size
        topk_idx = self.selected[layer.layer_id]
        q = q.view(-1, layer.tp_q_head_num, head_dim)
        key_cache = self.pool.get_key_buffer(layer.layer_id)
        scores = slot["scores"][:entries]
        lengths, row_to_req = slot["lengths"][:entries], slot["row_to_req"][:entries]
        # Two programs per SM, each with an equal share of the key tiles. Up to 128 query rows
        # of an entry stay resident in the kernel; more are scored in row tiles.
        sk._importance[(2 * self.num_sms,)](
            q,
            key_cache,
            self.req_to_token,
            forward_batch.req_pool_indices,
            forward_batch.seq_lens,
            self.select,
            lse_prefix,
            scores,
            lengths,
            row_to_req,
            q.stride(0),
            q.stride(1),
            key_cache.stride(0),
            key_cache.stride(1),
            self.req_to_token.stride(0),
            lse_prefix.stride(0),
            lse_prefix.stride(1),
            scores.stride(0),
            bs,
            layer.scaling * sk.LOG2E,
            NUM_KV_HEADS=num_kv_heads,
            G=group,
            B=self.block_size,
            R=rows,
            D=head_dim,
            BLOCK_R=min(128, max(16, triton.next_power_of_2(rows))),
            BLOCK_N=_BLOCK_N,
            num_warps=4,
            num_stages=3,
        )
        selected = slot["selected"][:entries]
        flashinfer.top_k_page_table_transform(
            scores,
            self.req_to_token,
            lengths,
            self.topk,
            row_to_batch=row_to_req,
            dsa_graph_safe=True,
            out=selected,
        )
        sk._commit_selection[(entries,)](
            selected,
            self.select,
            forward_batch.req_pool_indices,
            topk_idx,
            topk_idx.stride(0),
            topk_idx.stride(1),
            NUM_KV_HEADS=num_kv_heads,
            TOPK=self.topk,
            BLOCK=256,
            num_warps=4,
        )

    def _sparse_splits(self, programs_per_split: int) -> int:
        # About two waves of programs; no split gets fewer than BLOCK_N keys.
        return max(
            1,
            min(
                triton.cdiv(self.topk, _BLOCK_N),
                triton.cdiv(2 * self.num_sms, programs_per_split),
            ),
        )

    def _prefix_splits(self, programs_per_split: int) -> int:
        # About four waves of programs for the long dense prefix pass.
        return max(1, min(64, triton.cdiv(4 * self.num_sms, programs_per_split)))

    def _alloc_workspace(self, *, num_kv_heads: int, num_q_heads: int, head_dim: int):
        rows = (num_q_heads // num_kv_heads) * self.block_size
        r_tiles = triton.cdiv(rows, _BLOCK_R)
        parts = rows * max(
            n
            * num_kv_heads
            * (
                self._prefix_splits(n * num_kv_heads * r_tiles)
                + self._sparse_splits(n * num_kv_heads * r_tiles)
                + 1
            )
            for n in range(1, self.max_batch_size + 1)
        )
        return dict(
            lse=torch.empty(
                self.max_batch_size * self.block_size * num_q_heads,
                dtype=torch.float32,
                device=self.device,
            ),
            o=torch.empty(parts * head_dim, dtype=torch.float32, device=self.device),
            m=torch.empty(parts, dtype=torch.float32, device=self.device),
            l=torch.empty(parts, dtype=torch.float32, device=self.device),
        )

    def _alloc_slot(self, *, num_kv_heads: int, num_q_heads: int, head_dim: int):
        tokens = self.max_batch_size * self.block_size
        entries = self.max_batch_size * num_kv_heads
        f32, i32 = torch.float32, torch.int32
        return dict(
            stream=torch.cuda.Stream(self.device),
            q=torch.empty(
                tokens, num_q_heads, head_dim, dtype=self.pool.dtype, device=self.device
            ),
            lse=torch.empty(tokens * num_q_heads, dtype=f32, device=self.device),
            scores=torch.zeros(
                entries, self.req_to_token.shape[1], dtype=f32, device=self.device
            ),
            lengths=torch.zeros(entries, dtype=i32, device=self.device),
            row_to_req=torch.zeros(entries, dtype=i32, device=self.device),
            selected=torch.empty(entries, self.topk, dtype=i32, device=self.device),
        )


# One instance per KV pool: every attention backend over the pool (eager and graph runners)
# must read the same selections, and the denoising algorithm sets the selection rows.
_instances: dict = {}


def get_mage_attention(*, dllm_config, model_runner) -> MageAttention:
    pool = model_runner.token_to_kv_pool
    inst = _instances.get(id(pool))
    if inst is None or inst.pool is not pool:
        cfg = dllm_config.algorithm_config
        req_to_token = model_runner.req_to_token_pool.req_to_token
        inst = MageAttention(
            block_size=dllm_config.block_size,
            topk=dllm_config.mage_topk,
            dense_layers=[int(i) for i in cfg.get("dense_layers", [])],
            token_to_kv_pool=pool,
            req_to_token=req_to_token,
            num_q_heads=model_runner.model_config.get_num_attention_heads(
                get_parallel().tp_size
            ),
            max_batch_size=max(1, model_runner.max_running_requests),
            device=req_to_token.device,
        )
        # A captured graph must rejoin the selection streams before it ends, so every model
        # forward ends with the join.
        forward = model_runner.model.forward

        def forward_then_join(*args, **kwargs):
            out = forward(*args, **kwargs)
            inst.join()
            return out

        model_runner.model.forward = forward_then_join
        _instances[id(pool)] = inst
        logger.info(
            "MAGE: top-%d prefix tokens per KV head, dense layers %s",
            inst.topk,
            sorted(inst.dense_layers) or "none",
        )
    return inst
