#!/usr/bin/env bash
# UNTESTED. Starts two vLLM servers on ONE 24-32 GB NVIDIA GPU, both bound to 127.0.0.1 only.
#   target: Gemma 4 26B-A4B, community AWQ 4-bit build (about 17 GB on disk), port 8000
#   judge : a small instruct model from a DIFFERENT family, port 8001
# Gemma models require accepting Google's license on Hugging Face first:
#   https://huggingface.co/google/gemma-4-26B-A4B-it   then:  hf auth login
# Memory split: tune TARGET_UTIL + JUDGE_UTIL so the sum stays under about 0.95.
set -euo pipefail
TARGET_MODEL="${TARGET_MODEL:-cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit}"
JUDGE_MODEL="${JUDGE_MODEL:-Qwen/Qwen2.5-3B-Instruct-AWQ}"
TARGET_UTIL="${TARGET_UTIL:-0.78}"   # 24 GB card. On a 32 GB card try 0.70 and a bigger judge.
JUDGE_UTIL="${JUDGE_UTIL:-0.15}"
mkdir -p logs
vllm serve "$TARGET_MODEL" --host 127.0.0.1 --port 8000 --served-model-name gemma-4-26b-a4b-awq \
  --quantization awq_marlin --max-model-len 4096 --gpu-memory-utilization "$TARGET_UTIL" \
  --limit-mm-per-prompt '{"image":0,"audio":0}' > logs/vllm-target.log 2>&1 &
echo "target starting (logs/vllm-target.log). Waiting for it before starting the judge..."
until curl -sf http://127.0.0.1:8000/v1/models >/dev/null; do sleep 5; done
vllm serve "$JUDGE_MODEL" --host 127.0.0.1 --port 8001 --served-model-name judge \
  --max-model-len 4096 --gpu-memory-utilization "$JUDGE_UTIL" > logs/vllm-judge.log 2>&1 &
until curl -sf http://127.0.0.1:8001/v1/models >/dev/null; do sleep 5; done
echo "both servers up: target http://127.0.0.1:8000/v1, judge http://127.0.0.1:8001/v1"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
