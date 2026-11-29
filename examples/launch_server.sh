#!/bin/bash
# Serve LLaDA2.0-mini with MAGE (k = 1024) on port 30000.
python -m sglang.launch_server \
  --model-path inclusionAI/LLaDA2.0-mini \
  --dllm-algorithm MAGE \
  --dllm-mage-topk 1024 \
  --trust-remote-code \
  --port 30000
