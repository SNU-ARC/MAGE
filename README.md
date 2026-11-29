# MAGE: All-[MASK] Block Already Knows Where to Look in Block Diffusion LLM

<p align="center">
  | <a href="https://arxiv.org/abs/2602.14209">📄 Paper</a> | NeurIPS 2026 |
</p>

MAGE (**[MASK]-Guided Sparse Attention**) is a training-free sparse attention method for
block-diffusion LLMs. All B tokens of a block share one KV subset per layer and KV head.
At the first denoising step of every block, when the block is still all `[MASK]`, MAGE runs
one exact attention pass and keeps the top-k prefix KV entries that the block's queries
attend to. The remaining steps of the block attend only to those k entries and the block
itself.

<p align="center">
  <img src="assets/mage-overview.png" alt="MAGE: exact selection at Step 1, sparse denoising at Steps 2 to T" width="100%">
</p>

This repository contains [SGLang v0.5.23](https://github.com/sgl-project/sglang/tree/v0.5.23)
with MAGE added as a diffusion-LLM algorithm. MAGE needs no change to model code: any
block-diffusion model that SGLang serves with the FlashInfer attention backend can use it.

## Installation

Install the SGLang in this repository from source, as in the
[SGLang installation guide](https://docs.sglang.io/docs/get-started/install):

```bash
git clone https://github.com/SNU-ARC/MAGE.git
cd MAGE/sglang
pip install --upgrade pip
pip install -e "python"
```

SGLang v0.5.23 requires PyTorch 2.14 with CUDA 13. If the build asks for a Rust toolchain,
install one, or skip the optional Rust extensions with `SGLANG_BUILD_RUST_EXTS=none`.

## Usage

Select MAGE with `--dllm-algorithm MAGE`. `--dllm-mage-topk` sets k, the number of prefix KV
entries kept per layer and KV head (default 1024).

```bash
python -m sglang.launch_server \
  --model-path inclusionAI/LLaDA2.0-mini \
  --dllm-algorithm MAGE \
  --dllm-mage-topk 1024 \
  --trust-remote-code \
  --port 30000
```

```bash
curl -X POST http://127.0.0.1:30000/generate \
  -H "Content-Type: application/json" \
  -d '{"text": "<role>HUMAN</role>Write a brief introduction of the Great Wall.<|role_end|><role>ASSISTANT</role>",
       "sampling_params": {"temperature": 0, "max_new_tokens": 256}}'
```

The offline engine takes the same options:

```python
import sglang as sgl

llm = sgl.Engine(
    model_path="inclusionAI/LLaDA2.0-mini",
    dllm_algorithm="MAGE",
    dllm_mage_topk=1024,
    trust_remote_code=True,
)
print(llm.generate(["..."], {"temperature": 0, "max_new_tokens": 256}))
```

See [`examples/`](examples/) for complete scripts.

### Options

| Option | Default | Description |
|---|---|---|
| `--dllm-mage-topk` | 1024 | Prefix KV entries kept per layer and KV head after the first step of a block. |
| `threshold` | 0.95 | Confidence threshold for unmasking, as in SGLang's `LowConfidence`. |
| `dense_layers` | none | Layers that keep exact attention at every step (the paper keeps layers 0 and 1 dense). |

`threshold` and `dense_layers` go in a YAML file passed with `--dllm-algorithm-config`:

```yaml
threshold: 0.95
dense_layers: [0, 1]
```

All other SGLang diffusion-LLM options apply unchanged, including First-Done-First-Out
scheduling (on by default) and CUDA graphs.

### Tested models

| Model | Weights |
|---|---|
| LLaDA2.0-mini | [inclusionAI/LLaDA2.0-mini](https://huggingface.co/inclusionAI/LLaDA2.0-mini) |
| SDAR-8B-Chat | [JetLM/SDAR-8B-Chat](https://huggingface.co/JetLM/SDAR-8B-Chat) |

Tested on one NVIDIA RTX PRO 6000 Blackwell GPU with tensor parallelism 1.

## Implementation notes

- **Step 1 (selection).** The main stream runs exact FlashInfer attention. Its prefix pass
  returns the log-sum-exp (softmax normalizer) of every query row, and a select stream scores
  each prefix token with it and keeps the top-k per layer and KV head. The select streams
  overlap the rest of the forward pass and join once at its end.
- **Steps 2 to T (sparse).** Each KV head attends only its k selected prefix entries and
  the current block, read in place from the paged KV cache.
- **Difference from Algorithm 1 of the paper.** In the paper, the select stream receives
  the queries right after the QKV projection and computes the softmax on its own. Here it
  starts after the main stream's attention and reuses that attention's log-sum-exp, so it
  reads the prefix keys once instead of twice. The selected KV subsets are identical.
- Each scheduling case (all requests starting a block, some starting a block, prompt
  blocks, sparse steps) is captured as its own CUDA graph.

The MAGE code is in [`sglang/python/sglang/srt/dllm/mage/`](sglang/python/sglang/srt/dllm/mage/)
and [`sglang/python/sglang/srt/dllm/algorithm/mage.py`](sglang/python/sglang/srt/dllm/algorithm/mage.py).
The second commit of this repository holds every change to SGLang v0.5.23.

## Citation

```bibtex
@misc{kwon2026mageallmaskblockknows,
      title={MAGE: All-[MASK] Block Already Knows Where to Look in Block Diffusion LLM}, 
      author={Omin Kwon and Yeonjae Kim and Doyeon Kim and Minseo Kim and Yeonhong Park and Jae W. Lee},
      year={2026},
      eprint={2602.14209},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2602.14209}, 
}
```

## License

Apache License 2.0, as SGLang.
