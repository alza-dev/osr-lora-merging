# Multi-Task & Continual LoRA Model Merging on CLIP ViT-B/32

A reproducible PyTorch research implementation for **Multi-Task** and **Continual (Sequential) LoRA Model Merging** on `openai/clip-vit-base-patch32`, designed to run cleanly on a single 8 GB VRAM GPU and 16 GB system RAM.

---

## 1. Architecture & Method Overview

### Zero-Head Vision-Only LoRA Architecture
- **Backbone:** `openai/clip-vit-base-patch32` (`CLIPModel`, `CLIPProcessor`).
- **Frozen Text Space:** The entire `text_model`, `text_projection`, and `logit_scale` are frozen. L2-normalized class prototypes are pre-computed using `"a photo of a {class_name}"`.
- **Vision-Only LoRA (`peft`):** Low-rank adapters (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`) are attached exclusively to the 48 attention projections (`q_proj`, `k_proj`, `v_proj`, `out_proj`) across the 12 ViT encoder layers (**1,179,648** trainable parameters, `0.77%` of CLIP).
- **Zero-Head Classification:** Images are classified via scaled cosine similarity:
  $$\text{logits} = \exp(\text{logit\_scale}) \cdot \hat{z}_{\text{img}} \hat{z}_{\text{text}}^\top$$
  Because there are no task-specific linear heads, merging only the vision LoRA deltas $\Delta W_t = \frac{\alpha}{r} B_t A_t$ produces a unified single multi-task model.

### Merging Algorithms Implemented (`merging_methods.py`)
1. **Simple Averaging:** $\Delta W = \frac{1}{T} \sum_{t=1}^T \Delta W_t$
2. **Task Arithmetic:** $\Delta W = \lambda \sum_{t=1}^T \Delta W_t$ ($\lambda \in [0.3, 0.5, 0.7, 1.0]$ tuned on validation)
3. **TIES-Merging:** Global top-$20\%$ magnitude trimming, sign election by total magnitude, disjoint mean of aligned parameters, scaled by validation-tuned $\lambda$.
4. **DARE-TIES:** Random drop ($p = 0.5$) with $1 / (1 - p)$ rescaling, followed by TIES sign election, disjoint mean, and validation-tuned $\lambda$.
5. **OSR-Merge (Proposed — Orthogonal Subspace & Headroom-Weighted Residual Merging):**
   - Computes residual-anchored headroom weights from zero-shot validation accuracy:
     $$w_t = (1 - \beta)\frac{1}{T} + \beta \frac{1 - \text{Acc}_{\text{zs}, t}}{\sum_{j=1}^T (1 - \text{Acc}_{\text{zs}, j})}, \qquad \beta = 0.20$$
     prioritizing tasks where zero-shot CLIP is weaker (e.g., SVHN `18.40%` val $\rightarrow w = 0.3092$) without starving strong zero-shot tasks (e.g., CIFAR10 `89.20%` val $\rightarrow w = 0.2145$).
   - Applies truncated SVD ($\text{rank} = r = 16$) per target layer and performs orthogonal subspace projection across the output singular subspaces $U_t$ via symmetric polar whitening (multi-task) or stateful sequential Gram-Schmidt (`OSRContinualMerger` for continual merging without data replay), while preserving the shared input subspace $V_t$ (~96.8% cross-task overlap). Orthogonalizing $U_t$ ensures $\langle \Delta_i^{\text{OSR}}, \Delta_j^{\text{OSR}} \rangle_F = 0$.
   - Scales the merged residual by a single global $\lambda$ tuned on the 500-sample validation split.

---

## 2. Project Structure

```text
lora_model_merging/
├── requirements.txt        # Python dependencies
├── config.py               # Hyperparameters, seed=42, device, dataset sizes, grids
├── datasets_utils.py       # Stratified deterministic splits, transforms, text embeddings
├── train_loras.py          # Trains & saves 4 task vision LoRA adapters (5 epochs, bf16/fp16)
├── merging_methods.py      # Averaging, TA, TIES, DARE-TIES, OSR-Merge, diagnostics
├── evaluate_and_plot.py    # Multi-task, Continual, Interference, Ablation, Lambda Sensitivity
├── run_all.py              # End-to-end training + evaluation runner
├── checkpoints/            # Saved task LoRA adapters (cifar10, svhn, fashion_mnist, oxford_pet)
└── results/                # CSV result tables and 300-DPI publication plots
```

---

## 3. Environment Setup & Reproduction

### Datasets (`seed=42`, stratified splits)
- `CIFAR10` (10 classes): 4,000 train / 500 val / 1,500 test
- `SVHN` (10 street-view digits `"digit 0"`–`"digit 9"`): 4,000 train / 500 val / 1,500 test
- `FashionMNIST` (10 RGB-converted clothing classes): 4,000 train / 500 val / 1,500 test
- `OxfordIIITPet` (37 pet breeds via `.classes`): 3,180 train / 500 val / 1,500 test

### Installation & Running
```bash
# 1. Install PyTorch with CUDA support first (example for CUDA 12.6)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# 2. Install remaining dependencies
pip install -r requirements.txt

# 3. Run full end-to-end training + all evaluations & plots
python run_all.py

# Optional: run full dataset splits instead of 4000/500/1500 subsets
python run_all.py --full

# Re-run all evaluations, ablations, sensitivity sweeps, and plots using saved checkpoints
python evaluate_and_plot.py
```

Verified hardware & runtime environment: **NVIDIA GeForce RTX 3050 (8.00 GB VRAM)**, PyTorch `2.14.1+cu126`, `transformers 5.26.0`, `peft 0.22.0` (~2.1 GB peak training VRAM in `bfloat16`).

---

## 4. Results Summary

### Multi-Task Merging (`results/summary_multitask.csv`)
| Method | CIFAR10 | SVHN | FashionMNIST | OxfordIIITPet | Average Accuracy (%) | Normalized Accuracy (%) | Best $\lambda$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Zero-Shot Base CLIP | 88.20 | 17.40 | 59.73 | 84.73 | 62.52 | 67.12 | - |
| Single-Task LoRA Experts | 96.60 | 93.53 | 89.67 | 92.13 | 92.98 | 100.00 | - |
| Simple Averaging | 94.40 | 59.80 | 79.20 | 89.20 | 80.65 | 86.70 | - |
| Task Arithmetic | 93.80 | 87.27 | 87.27 | 92.33 | 90.17 | 96.99 | 0.70 |
| TIES-Merging | 92.87 | 88.33 | 84.47 | 91.60 | 89.32 | 96.05 | 1.50 |
| DARE-TIES | 92.80 | 86.13 | 85.20 | 90.60 | 88.68 | 95.38 | 1.20 |
| **OSR-Merge (Proposed)** | 93.07 | **91.40** | 86.40 | 92.27 | **90.78** | **97.64** | 3.00 |

### Component Ablation Study (`results/summary_ablation.csv`)
| Variant | Orthogonal SVD | Headroom Weights | CIFAR10 | SVHN | FashionMNIST | OxfordIIITPet | Average Accuracy (%) | Normalized Accuracy (%) | Best $\lambda$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Task Arithmetic (Baseline) | No | No | 93.80 | 87.27 | 87.27 | 92.33 | 90.17 | 96.99 | 0.70 |
| Headroom-Only | No | Yes | 92.40 | 90.20 | 85.93 | 91.73 | 90.07 | 96.87 | 3.00 |
| Orthogonal-Only | Yes | No | 93.60 | 88.73 | 87.73 | 91.53 | 90.40 | 97.24 | 3.50 |
| **Full OSR-Merge** | Yes | Yes | 93.07 | **91.40** | 86.40 | 92.27 | **90.78** | **97.64** | 3.00 |

### Continual (Sequential) Merging: `1 -> 2 -> 3 -> 4` (`results/summary_continual.csv`)
| Step | Task Added | Method | CIFAR10 | SVHN | FashionMNIST | OxfordIIITPet | Average Accuracy (%) | Average Forgetting (%) | Best $\lambda$ |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | CIFAR10 | Simple Averaging | 96.60 | - | - | - | 96.60 | 0.00 | - |
| 1 | CIFAR10 | TIES-Merging | 96.73 | - | - | - | 96.73 | 0.00 | 1.20 |
| 1 | CIFAR10 | OSR-Merge (Proposed) | 96.60 | - | - | - | 96.60 | 0.00 | 1.00 |
| 2 | SVHN | Simple Averaging | 95.27 | 86.33 | - | - | 90.80 | 1.33 | - |
| 2 | SVHN | TIES-Merging | 94.87 | 92.33 | - | - | 93.60 | 1.87 | 1.20 |
| 2 | SVHN | OSR-Merge (Proposed) | 94.40 | 92.67 | - | - | 93.53 | 2.20 | 1.50 |
| 3 | FashionMNIST | Simple Averaging | 94.93 | 72.60 | 82.20 | - | 83.24 | 7.70 | - |
| 3 | FashionMNIST | TIES-Merging | 94.67 | 90.00 | 83.67 | - | 89.44 | 2.20 | 1.20 |
| 3 | FashionMNIST | OSR-Merge (Proposed) | 91.80 | 90.67 | 85.93 | - | 89.47 | 3.40 | 3.00 |
| 4 | OxfordIIITPet | Simple Averaging | 94.40 | 59.80 | 79.20 | 89.20 | 80.65 | 10.58 | - |
| 4 | OxfordIIITPet | TIES-Merging | 92.87 | 88.33 | 84.47 | 91.60 | 89.32 | 2.62 | 1.50 |
| 4 | OxfordIIITPet | **OSR-Merge (Proposed)** | 92.80 | **91.60** | **86.13** | **92.47** | **90.75** | **1.62** | 3.00 |

### Lambda Sensitivity Analysis (`results/lambda_sensitivity.csv`)
Average Test Accuracy (%) across scaling factor $\lambda$:

| Method | $\lambda=0.3$ | $\lambda=0.5$ | $\lambda=0.7$ | $\lambda=1.0$ | $\lambda=1.5$ | $\lambda=2.0$ | $\lambda=3.0$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Task Arithmetic | 83.05 | 88.65 | **90.17** | 88.78 | 80.48 | 63.33 | 25.95 |
| TIES-Merging | 75.87 | 82.88 | 86.72 | 88.87 | **89.32** | 87.00 | 72.65 |
| DARE-TIES | 77.28 | 84.32 | 87.62 | **88.85** | 87.42 | 81.45 | 53.02 |
| **OSR-Merge (Proposed)** | 70.28 | 74.15 | 77.68 | 83.00 | 87.73 | 89.58 | **90.78** |

### Layer-Wise Interference Diagnostics (`results/interference_stats.csv`)
- **Mean `|Cosine Similarity|` across all 12 ViT layers:** `0.019019` (before OSR) $\rightarrow$ `0.000009` (after OSR).
- **Output Subspace Overlap ($U$):** `0.175`–`0.285` (before OSR) $\rightarrow$ `0.000148`–`0.000154` (after OSR).
- **Mean Pairwise Sign Conflict Ratio:** `49.74%` (before OSR) $\rightarrow$ `49.97%` (after OSR).

### Generated Plots (`results/`, 300 DPI)
- `results/plot_multitask_comparison.png`
- `results/plot_ablation.png`
- `results/plot_lambda_sensitivity.png`
- `results/plot_continual_merging.png`
- `results/plot_layerwise_interference.png`
