# Empirical Study of LoRA Adapter Merging & Layer-Wise Feature Calibration (`FeatCal`) on Multi-Task CLIP

A controlled empirical benchmark comparing **data-free**, **data-assisted (Fisher / HR-Merge)**, and **unlabeled layer-wise feature calibration (`FeatCal`)** methods for merging independently trained LoRA adapters on `openai/clip-vit-base-patch32` across six heterogeneous vision benchmarks (**69,701** official test images).

> **Key Takeaway:** Under a fair validation-tuned scaling protocol on **independently initialized** LoRA adapters (`cos(lora_A) = 0.0002`), data-free weight-space methods plateau around **86.12%â€“86.67%** (`Orthogonal-Only` leads data-free at `+0.56 pp` over Task Arithmetic, while `TIES`, `DARE-TIES`, `Iso-C`, `Iso-CTS`, and `WUDI` underperform tuned Task Arithmetic). Applying sequential layer-wise `FeatCal` with only **64 unlabeled train-split images per task** (384 total) lifts accuracy to **90.73%** (`+4.61 pp`), reaching **90.95%â€“90.99%** at `N=256` (**98.7% of the 92.09% single-task expert ceiling**).

---

## 1. Benchmarks & Experimental Setup

- **Backbone:** `openai/clip-vit-base-patch32` (frozen text encoder; 152,456,961 total parameters).
- **LoRA Configuration:** Applied to all 4 attention projections (`q_proj`, `k_proj`, `v_proj`, `out_proj`) across 12 vision transformer blocks (`r=16`, `Î±=32`, `dropout=0.05`, `1,179,648` trainable parameters = `0.77%`).
- **Training:** `AdamW` (`lr=3e-4`, `weight_decay=0.01`, `batch_size=64`, `5` epochs, `bfloat16`).
- **Evaluation:** Deterministic `float32` (no autocast) on the **full official test splits** (**69,701 images**). All reported averages are **unweighted macro-averages** across the 6 datasets. No Task Router is used for adapter selection; standard CLIP per-dataset text class prompts (`text_embs[t]`) are used during evaluation.
- **Fair Hyperparameter Tuning (Zero Test Leakage):**
  - V2 $\gamma$ grid (`study_v2.py`): **14 points** on Validation (`0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0, 1.1, 1.25, 1.4`).
  - V3 $\gamma$ grid (`run_v3_sota.py`): **12 points** on Validation (`0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.4`).
  - `FeatCal` ridge ratio (`Î»_ratio = 0.05`) tuned on Validation; calibration images are unlabeled samples drawn from the **Train Split** of each dataset (zero Val/Test leakage).
- **Statistical Testing:** **10,000-iteration paired bootstrap** 95% confidence intervals (measuring test-sample uncertainty for the independent-seed adapter set) + pooled McNemar tests (`advanced_merging.py`).
- **Hardware:** NVIDIA GeForce RTX 3050 (8 GB VRAM), 64 GB DDR5 RAM (5200 MHz).

| Dataset | Domain | Classes | Train | Val | Official Test | Zero-Shot CLIP | LoRA Expert |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CIFAR-10** | Natural Objects | 10 | 4,000 | 500 | 10,000 | 88.79% | 96.38% |
| **SVHN** | Street View Digits | 10 | 4,000 | 500 | 26,032 | 18.62% | 92.54% |
| **Fashion-MNIST** | Grayscale Apparel | 10 | 4,000 | 500 | 10,000 | 61.48% | 91.09% |
| **Oxford-IIIT Pet** | Fine-Grained Breeds | 37 | 3,180 | 500 | 3,669 | 84.46% | 92.67% |
| **MNIST** | Handwritten Digits | 10 | 4,000 | 500 | 10,000 | 37.14% | 98.83% |
| **CIFAR-100** | 100-Class Objects | 100 | 4,000 | 500 | 10,000 | 61.72% | 81.03% |
| **Total / Macro Avg** | **6 Diverse Domains** | **177** | **23,180** | **3,000** | **69,701** | **58.70%** | **92.09%** |

> *Note: `LoRA Experts (92.09%)` represents the ceiling of six separate single-task experts evaluated individually on their own tasks, not a single unified multi-task model.*

---

## 2. Main Results (Independent `lora_A` Adapters â€” `checkpoints_seed`)

All numbers below are directly taken from `results_v2_6tasks_seed/multitask_v2.csv`, `results_v3_sota_seed/summary_v3_sota.csv`, and `results_v3_sota_seed/featcal_sample_ablation.csv`.

### A. Multi-Task Merging Comparison (69,701 Official Test Images)

| Method | Data Regime | Î³ (Val) | Macro Avg (%) | Norm (%) | Worst Norm (%) | Î” vs. TA [95% CI] |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Zero-Shot CLIP | Pretrained Base | â€” | 58.70 | 64.11 | 20.12 | -27.42 pp |
| LoRA Experts (Ceiling) | 6 Separate Experts | â€” | 92.09 | 100.00 | 100.00 | +5.97 pp |
| Simple Averaging | Data-Free | â€” | 76.49 | 83.17 | 57.08 | -9.62 [-9.89, -9.35] |
| DARE-TIES | Data-Free | 0.80 | 85.21 | 92.33 | 85.40 | -0.91 [-1.06, -0.75] |
| TIES | Data-Free | 0.70 | 85.58 | 92.71 | 85.38 | -0.53 [-0.68, -0.38] |
| Iso-CTS | Data-Free | 0.90 | 85.79 | 92.98 | 83.42 | -0.33 [-0.53, -0.12] |
| Headroom-Only | Data-Free | 0.50 | 85.87 | 93.00 | 85.74 | -0.25 [-0.36, -0.14] |
| WUDI-Merging (tuned) | Data-Free | 0.60 | 85.87 | 93.02 | 86.68 | -0.24 [-0.35, -0.13] |
| Iso-C | Data-Free | 0.90 | 85.91 | 93.12 | 83.30 | -0.20 [-0.40, -0.01] |
| **Task Arithmetic (Ref)** | **Data-Free** | **0.50** | **86.12** | **93.32** | **87.66** | **0.00 (Ref)** |
| OSR-Merge (candidate) | Data-Free | 0.60 | 86.32 | 93.49 | 85.93 | +0.21 [+0.08, +0.33] |
| **Orthogonal-Only** | **Best Data-Free** | **0.60** | **86.67** | **93.92** | **88.37** | **+0.56 [+0.44, +0.67]** |
| Task Arithmetic + HR | Validation | 0.50 | 86.21 | 93.46 | 88.89 | +0.10 [-0.01, +0.21] |
| Fisher Merging | 512 Labeled/Task | 0.50 | 86.74 | 94.00 | 88.55 | +0.62 [+0.44, +0.81] |
| Fisher + HR | Labeled + Val | 0.50 | 87.12 | 94.44 | 89.42 | +1.01 [+0.83, +1.18] |
| **TA + FeatCal (N=64)** | **Unlabeled (384)** | **0.50** | **90.73** | **98.44** | **95.27** | **+4.61 [+4.38, +4.84]** |
| Fisher + FeatCal (N=256) | Unlabeled (1,536) | 0.50 | 90.93 | 98.67 | 96.03 | +4.82 [+4.59, +5.05] |
| WUDI + FeatCal (N=256) | Unlabeled (1,536) | 0.60 | 90.95 | 98.69 | 95.93 | +4.83 [+4.61, +5.06] |
| **TA + FeatCal (N=256)** | **Unlabeled (1,536)** | **0.50** | **90.95** | **98.69** | **95.98** | **+4.83 [+4.61, +5.05]** |
| **Iso-C + FeatCal (N=256)** | **Unlabeled (1,536)** | **0.90** | **90.99** | **98.73** | **96.00** | **+4.87 [+4.64, +5.10]** |

*Implementation notes:*
- `Orthogonal-Only` and `OSR-Merge` orthogonalize left singular vectors `U` via polar whitening (`OSR_ORTHO_V=False` in `merging_methods.py`).
- `FeatCal` calibrates the 4 linear attention projections (`q_proj`, `k_proj`, `v_proj`, `out_proj`) sequentially (`Q,K,V â†’ Out`) using closed-form `float64` Ridge regression without bias/LayerNorm affine updates.

### B. `FeatCal` Sample Efficiency (`Task Arithmetic Î³=0.50`, `Î»_ratio=0.05`)

| Unlabeled Images / Task (`N`) | Total Images | Macro Avg (%) | Worst Norm (%) | Î” vs. `N=0` [95% CI] |
| :---: | :---: | :---: | :---: | :---: |
| `0` (Baseline TA) | 0 | 86.12 | 87.66 | 0.00 |
| `16` | 96 | 89.64 | 93.94 | +3.52 [+3.28, +3.75] |
| `32` | 192 | 90.28 | 94.24 | +4.17 [+3.94, +4.39] |
| **`64` (Trade-off Point)** | **384** | **90.73** | **95.27** | **+4.61 [+4.38, +4.84]** |
| `128` | 768 | 90.86 | 95.58 | +4.75 [+4.52, +4.97] |
| `256` | 1,536 | 90.95 | 95.98 | +4.83 [+4.61, +5.05] |

---

## 3. Repository Structure

```text
lora_model_merging/
â”œâ”€â”€ config.py                     # Core hyperparameters & task lists (TASKS / PAPER_TASKS)
â”œâ”€â”€ datasets_utils.py             # Official dataset loaders & deterministic Train/Val/Test splits
â”œâ”€â”€ train_loras.py                # Single-task LoRA training helper (shared-seed baseline)
â”œâ”€â”€ train_variant.py              # Independent-seed & OSRM-initialized LoRA training
â”œâ”€â”€ merging_methods.py            # Task Arithmetic, TIES, DARE-TIES, Orthogonal-Only, OSR-Merge
â”œâ”€â”€ advanced_merging.py           # Fisher Merging, HR-Merge, 10,000-iter Paired Bootstrap & McNemar
â”œâ”€â”€ study_v2.py                   # V2 fair 14-point Î³-grid benchmark & continual merging logic
â”œâ”€â”€ run_v2.py                     # CLI entry point for V2 multi-task & continual benchmarks
â”œâ”€â”€ run_v3_sota.py                # V3 benchmark: Iso-C, Iso-CTS, WUDI-Merging, FeatCal (N=256)
â”œâ”€â”€ run_featcal_ablation.py       # FeatCal unlabeled sample-size ablation (N âˆˆ {0..256})
â”œâ”€â”€ test_study.py                 # Unit tests for merging and statistical utilities
â”œâ”€â”€ results_v2_6tasks_seed/       # Primary Independent-A V2 CSVs & plots
â”œâ”€â”€ results_v3_sota_seed/         # Primary Independent-A V3 & FeatCal ablation CSVs & plots
â”œâ”€â”€ results_v2_6tasks/            # Shared-A (cos=0.9612) comparison CSVs & plots
â”œâ”€â”€ legacy/                       # Archived V1 4-task scripts & early results
â”œâ”€â”€ requirements.txt
â””â”€â”€ README.md
```

---

## 4. Reproducing the Experiments

### Installation
```bash
pip install -r requirements.txt
```

### Step 1 â€” Train 6 Independent LoRA Adapters (`checkpoints_seed/`)
```bash
python train_variant.py --init seed --tasks cifar10 svhn fashion_mnist oxford_pet mnist cifar100
```

### Step 2 â€” Run V2 Multi-Task & Continual Benchmark (`results_v2_6tasks_seed/`)
```bash
python run_v2.py --ckpt-dir checkpoints_seed --tasks cifar10 svhn fashion_mnist oxford_pet mnist cifar100 --full-test --no-test-sweep --out results_v2_6tasks_seed
```

### Step 3 â€” Run V3 SOTA & `FeatCal` (`results_v3_sota_seed/`)
```bash
python run_v3_sota.py
python run_featcal_ablation.py
```

### Step 4 â€” Run Unit Tests
```bash
python test_study.py
```

### Pretrained Checkpoints & Raw Prediction Arrays
Heavy artifacts (`checkpoints_seed/` and `results_v3_sota_seed/test_predictions_correct.npz`) are excluded from Git via `.gitignore` and archived externally for fast reproduction without retraining:
- **Google Drive Archive (Checkpoints + `.npz`):** `[Insert Google Drive Link Here]`

---

## 5. Limitations & Planned Thesis Extensions

1. **Single Independent Seed:** Current independent-adapter results rely on one training seed sequence (`seed = 1000 + idx`). Multi-seed training (at least 3 independent seed bases) is planned for the thesis phase.
2. **Additional Baselines:** Direct comparison with `TSV-M` (joint `U+V` orthogonalization) and `RegMean`, plus multi-order continual merging (3 task permutations).
3. **Rank-Constrained `FeatCal`:** Current `FeatCal` produces dense updates on 48 attention matrices. Formulating an exact closed-form Reduced-Rank Ridge calibration ($\Delta_k = \operatorname{SVD}_k(\Delta^\ast G^{1/2}) G^{-1/2}$) to preserve compact LoRA adapter structure is the main algorithmic target for the thesis phase.
