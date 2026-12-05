# Hardware for the GPU path (Ubuntu + NVIDIA + vLLM)

Everything on this page is a recommendation or an estimate. None of it has been tested on real hardware by the author.

## Target build

| Part | Minimum | Better | Why |
|---|---|---|---|
| GPU | NVIDIA, 24 GB VRAM (RTX 3090 or RTX 4090) | 32 GB (RTX 5090) | The 26B target in 4-bit AWQ is about 17 GB on disk. The rest is KV cache (the memory for concurrent requests) and a small judge. |
| System RAM | 64 GB | 64 to 128 GB | Model loading, Ollama for the evaluation judge, Postgres, the workers. |
| Storage | 2 TB NVMe SSD | 2 TB+ NVMe | Model weights (20 to 60 GB across target and judges), Hugging Face cache, Docker images, results. |
| OS | Ubuntu 22.04 or 24.04 LTS | same | vLLM's main platform. |
| Driver | recent NVIDIA driver, `nvidia-smi` works | same | vLLM wheels bundle CUDA libraries; the driver must support them. |

A used 24 GB card (RTX 3090) in a basic desktop is usually the best value.

## Models that fit (sizes from public model pages; fit is an estimate)

| Role | 24 GB card | 32 GB card |
|---|---|---|
| Target | `cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit` (community AWQ build, about 17 GB) | same, with more room for concurrent requests; Blackwell cards can also try the NVFP4 builds listed on the vLLM recipes page |
| Search judge | a small instruct model from another family, e.g. `Qwen/Qwen2.5-3B-Instruct-AWQ` | a 7B to 9B judge |
| Evaluation judge | a third family through Ollama, e.g. `llama3.1:8b` (can run partly on CPU) | same |

The full-precision Gemma 4 26B checkpoint is about 49 GB and will not fit on either card. FP8 is about 27 GB and does not fit on 24 GB.

Gemma weights require accepting Google's license on Hugging Face before download.

## Memory split on one GPU

`scripts/serve_vllm.sh` starts two vLLM servers on the same GPU using `--gpu-memory-utilization` (fractions of total VRAM): about 0.78 for the target and 0.15 for the judge on a 24 GB card. If the target fails to start, lower `--max-model-len` (4096 is plenty for these short prompts) before lowering the target share. Watch `nvidia-smi`.

## Throughput (estimate, untested)

vLLM batches requests from several workers together, which is the main reason a GPU PC beats a Mac here. Rough expectation: about 2,000 to 8,000 attempts per hour with 4 to 8 workers, versus about 500 to 1,200 on a 32 GB Apple Silicon Mac. Measure it: the `run` command prints prompts per hour. Try `workers: 4`, then `8`, and keep the smallest number past which speed stops rising.

## Network rules on this PC

- Bind every model server to `127.0.0.1` (the script does). Do not expose ports 8000, 8001 or 11434 to your LAN or the internet.
- If you later add a second machine, only the results store (Postgres) crosses the network, over SSH tunnel or a private VPN, with a password. Each machine keeps its own local model server. See docs/ARCHITECTURE.md.
