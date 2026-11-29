"""Check MAGE's kernels against a PyTorch reference, without loading a model.

For a few requests over a random paged KV cache, runs MageAttention's
  - selection: the selected sets must equal the top-k of the reference importance (softmax
    over the prefix, summed over the G query heads and B positions of each KV head);
  - sparse forward: attention over [selected prefix | block];
  - mixed forward: some requests attend their whole prefix and select again, the others are
    sparse;
and compares the outputs with the reference.

    python tests/test_mage_attention.py
"""

import math
import sys

import torch

from sglang.srt.dllm.mage.attention import MageAttention
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool


class _Mode:
    def is_dllm_extend(self):
        return True


class _Batch:
    def __init__(self, seq_lens, req_pool_indices):
        self.batch_size = len(seq_lens)
        self.seq_lens = seq_lens
        self.req_pool_indices = req_pool_indices
        self.forward_mode = _Mode()


class _Layer:
    def __init__(self, num_q_heads, num_kv_heads, head_dim):
        self.layer_id = 0
        self.tp_q_head_num = num_q_heads
        self.tp_k_head_num = num_kv_heads
        self.tp_v_head_num = num_kv_heads
        self.head_dim = head_dim
        self.scaling = head_dim**-0.5


def _kv_pool(size, num_kv_heads, head_dim):
    """A one-layer MHA pool with random keys and values."""
    pool = MHATokenToKVPool.__new__(MHATokenToKVPool)
    k = torch.randn(size, num_kv_heads, head_dim, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    # A few keys resemble the queries, so the importance has clear winners.
    k[:, :, :8] += 3.0 * (torch.rand(size, num_kv_heads, 1, device="cuda") < 0.05)
    pool.get_key_buffer = lambda layer_id: k
    pool.get_value_buffer = lambda layer_id: v
    pool.start_layer, pool.layer_num = 0, 1
    pool.head_num, pool.head_dim, pool.dtype = num_kv_heads, head_dim, torch.bfloat16
    return pool, k, v


def check(num_q_heads, num_kv_heads, head_dim, block, topk, prefix_lens, seed=0):
    torch.manual_seed(seed)
    group = num_q_heads // num_kv_heads
    bs = len(prefix_lens)
    pool_size = sum(p + block for p in prefix_lens) + 16
    pool, kc, vc = _kv_pool(pool_size, num_kv_heads, head_dim)

    # Requests sit in request slots 2.. with shuffled token slots, as in a busy server.
    req_to_token = torch.zeros(bs + 3, max(prefix_lens) + block + 64, dtype=torch.int32, device="cuda")
    perm = torch.randperm(pool_size - 1, device="cuda").to(torch.int32) + 1
    start = 0
    for i, p in enumerate(prefix_lens):
        req_to_token[2 + i, : p + block] = perm[start : start + p + block]
        start += p + block
    seq_lens = torch.tensor([p + block for p in prefix_lens], dtype=torch.int64, device="cuda")
    batch = _Batch(seq_lens, torch.arange(2, 2 + bs, device="cuda"))
    layer = _Layer(num_q_heads, num_kv_heads, head_dim)
    mage = MageAttention(
        block_size=block, topk=topk, dense_layers=[], token_to_kv_pool=pool,
        req_to_token=req_to_token, num_q_heads=num_q_heads, max_batch_size=bs + 3,
        device=torch.device("cuda"),
    )

    q = torch.randn(bs * block, num_q_heads, head_dim, device="cuda", dtype=torch.bfloat16)
    q[:, :, :8] += 3.0
    block_slots = torch.stack(
        [req_to_token[2 + i, p : p + block] for i, p in enumerate(prefix_lens)]
    ).long().view(-1)
    k, v = kc[block_slots].clone(), vc[block_slots].clone()
    prefix = lambda b: req_to_token[2 + b, : prefix_lens[b]].long()
    rows = lambda b, h: q[b * block : (b + 1) * block, h * group : (h + 1) * group].float()

    def reference(keys_of):
        out = torch.empty(bs * block, num_q_heads, head_dim, device="cuda")
        for b in range(bs):
            for h in range(num_kv_heads):
                slots = keys_of(b, h)
                kk = torch.cat([kc[slots, h].float(), k[b * block : (b + 1) * block, h].float()])
                vv = torch.cat([vc[slots, h].float(), v[b * block : (b + 1) * block, h].float()])
                p_ = torch.softmax(torch.einsum("bgd,nd->bgn", rows(b, h), kk) * layer.scaling, -1)
                out[b * block : (b + 1) * block, h * group : (h + 1) * group] = torch.einsum("bgn,nd->bgd", p_, vv)
        return out

    def recall(selecting):
        selected, worst = mage.selected[0], 1.0
        for b in selecting:
            for h in range(num_kv_heads):
                slots = prefix(b)
                imp = torch.softmax(torch.einsum("bgd,nd->bgn", rows(b, h), kc[slots, h].float()) * layer.scaling, -1).sum((0, 1))
                want = set(slots[imp.topk(min(topk, len(slots))).indices].tolist())
                got = {x for x in selected[2 + b, h].tolist() if x >= 0}
                assert len(got) == min(topk, len(slots)), (b, h, len(got))
                if want:
                    worst = min(worst, len(want & got) / len(want))
        return worst

    # Selection, with the prefix-only LSE (base 2) that FlashInfer's prefix pass returns.
    lse = torch.full((bs * block, num_q_heads), float("inf"), device="cuda")
    for b in range(bs):
        if prefix_lens[b]:
            scores = torch.einsum(
                "bhgd,phd->bhgp",
                q[b * block : (b + 1) * block].float().view(block, num_kv_heads, group, head_dim),
                kc[prefix(b)].float(),
            ) * layer.scaling
            lse[b * block : (b + 1) * block] = (torch.logsumexp(scores, -1) / math.log(2)).view(block, num_q_heads)
    mage.set_selection_rows([True] * bs, [True] * bs)
    mage.select_topk(q=q, lse_prefix=lse, layer=layer, forward_batch=batch)
    mage.join()
    worst_recall = recall(range(bs))

    selected = mage.selected[0]
    sparse_keys = lambda b, h: selected[2 + b, h][selected[2 + b, h] >= 0].long()
    mage.set_selection_rows([False] * bs, [False] * bs)
    out = mage.forward_triton(q, k, v, layer, batch, mixed=False).view_as(q).float()
    err = (out - reference(sparse_keys)).abs().max().item()

    starting = [b % 2 == 0 for b in range(bs)]
    for b in range(bs):
        if starting[b]:
            selected[2 + b].fill_(-1)
    mage.set_selection_rows(starting, starting)
    out = mage.forward_triton(q, k, v, layer, batch, mixed=True).view_as(q).float()
    mage.join()
    ref = reference(lambda b, h: prefix(b) if starting[b] else sparse_keys(b, h))
    err = max(err, (out - ref).abs().max().item())
    worst_recall = min(worst_recall, recall([b for b in range(bs) if starting[b]]))

    ok = err < 0.03 and worst_recall == 1.0
    print(
        f"{'ok  ' if ok else 'FAIL'} heads {num_q_heads}/{num_kv_heads} block {block} k {topk} "
        f"prefixes {prefix_lens}: max error {err:.4f}, top-k recall {worst_recall:.4f}"
    )
    return ok


if __name__ == "__main__":
    cases = [
        (16, 4, 128, 32, 512, [3000, 700, 0, 512, 9000]),  # LLaDA2.0-mini shape
        (32, 8, 128, 4, 512, [5000, 100, 2048]),  # SDAR-8B shape
        (32, 8, 128, 16, 256, [12000, 300]),
    ]
    sys.exit(0 if all([check(*c) for c in cases]) else 1)
