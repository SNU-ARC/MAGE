"""Generate with MAGE from the offline engine and compare against SGLang's dense LowConfidence.

    python offline_generate.py --model inclusionAI/LLaDA2.0-mini --topk 1024
"""
import argparse

import sglang as sgl
from transformers import AutoTokenizer


def passkey_prompt(tokenizer, num_tokens):
    filler = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
    reps = max(1, (num_tokens - 64) // len(tokenizer(filler).input_ids))
    text = filler * (reps // 2) + "The pass key is 71432. Remember it. " + filler * (reps - reps // 2)
    messages = [{"role": "user", "content": text + "What is the pass key?"}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="inclusionAI/LLaDA2.0-mini")
    parser.add_argument("--topk", type=int, default=1024)
    parser.add_argument("--context", type=int, default=16000)
    parser.add_argument("--algorithm", default="MAGE", choices=["MAGE", "LowConfidence"])
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    llm = sgl.Engine(
        model_path=args.model,
        dllm_algorithm=args.algorithm,
        dllm_mage_topk=args.topk,
        context_length=args.context + 4096,
        trust_remote_code=True,
    )
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": "Write a brief introduction of the Great Wall."}],
            tokenize=False,
            add_generation_prompt=True,
        ),
        passkey_prompt(tokenizer, args.context),
    ]
    outputs = llm.generate(prompts, {"temperature": 0, "max_new_tokens": 256})
    for out in outputs:
        print(f"[{out['meta_info']['prompt_tokens']} prompt tokens] {out['text']!r}\n")
    llm.shutdown()


if __name__ == "__main__":
    main()
