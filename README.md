# ByteDance HLLM-1B — Google Colab Demo

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/weichenxu923/bytedance-hllm-colab-demo/blob/main/ByteDance_HLLM_Colab_Demo.ipynb)

Ready-to-run Google Colab notebook for **[ByteDance HLLM](https://github.com/bytedance/HLLM)** (`HLLM-1B` trained on Amazon Books) using ByteDance's official Hugging Face checkpoints and datasets ([`ByteDance/HLLM`](https://huggingface.co/ByteDance/HLLM)).

## Highlights
- **Runs on Free Colab T4 (15 GB VRAM / 12.7 GB RAM)** as well as **L4** and **A100** GPUs.
- Uses PyTorch native **SDPA** with left-padded batches and exact HLLM shifted `position_ids` — no `flash-attn` compilation or `deepspeed` required.
- Uses **memory-mapped (`mmap=True`) weight loading** directly to GPU (`fp16` on T4, `bf16` on L4/A100), keeping peak GPU VRAM at ~4.5–6.0 GB and CPU RAM low.
- Includes 3 end-to-end demos:
  1. **Next-Book Prediction & Recall@K / NDCG@K** on real Amazon Books users
  2. **Interactive Zero-Shot Reading History Recommender** (try presets or your own custom books)
  3. **Item-LLM Semantic Nearest Neighbors Explorer**

## Quick Start
1. Click the **Open in Colab** badge above.
2. Select a GPU runtime: **Runtime → Change runtime type → T4 GPU** (or L4 / A100).
3. Click **Runtime → Run all**.
