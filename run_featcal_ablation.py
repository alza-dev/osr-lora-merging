"""Ablation of unlabeled calibration sample count N per task for Task Arithmetic + FeatCal.

Evaluates ``Task Arithmetic (gamma=0.50) + FeatCal (lambda_ratio=0.05)`` on ``checkpoints_seed/``
across ``N in [0, 16, 32, 64, 128, 256]`` unlabeled training images per task (where N=0 is
uncalibrated Task Arithmetic at gamma=0.50), using the exact float32 full-official-test
evaluation protocol (69,701 test images) and paired bootstrap 95% CI vs N=0.

Outputs saved to ``results_v3_sota_seed/``:
  - featcal_sample_ablation.csv
  - plot_featcal_sample_ablation.png
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import config  # sets HF_HOME / MPLCONFIGDIR before importing heavy libraries

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import advanced_merging as am
from datasets_utils import (
    compute_clip_logits,
    compute_text_embeddings,
    load_clip_model,
    load_clip_processor,
    load_task_data,
)
from merging_methods import (
    TaskDeltas,
    apply_deltas_to_vision_model,
    extract_lora_deltas_from_checkpoint,
    get_base_target_weights,
    task_arithmetic_merge,
)
import run_v3_sota as v3

TASKS: Tuple[str, ...] = v3.TASKS
CKPT_DIR: Path = v3.CKPT_DIR
OUT_DIR: Path = v3.OUT_DIR
TA_GAMMA: float = 0.50
FEATCAL_LAMBDA_RATIO: float = 0.05
SAMPLE_COUNTS: List[int] = [0, 16, 32, 64, 128, 256]


def plot_sample_ablation(
    df: pd.DataFrame,
    expert_avg_pct: float,
    output_path: Path,
) -> None:
    """Create a clean 300-DPI 2-panel plot of accuracy and paired bootstrap gain vs N=0."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "grid.alpha": 0.3,
        }
    )

    n_vals = df["N"].tolist()
    x_pos = np.arange(len(n_vals))
    avg_acc = df["Average (%)"].to_numpy(dtype=float)
    ta_baseline = float(df.loc[df["N"] == 0, "Average (%)"].iloc[0])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.0))

    # Panel A: Overall Average Test Accuracy (%)
    ax1.axhline(
        expert_avg_pct,
        color="#2c3e50",
        linestyle="--",
        linewidth=1.6,
        label=f"Single-Task Experts Ceiling ({expert_avg_pct:.2f}%)",
    )
    ax1.axhline(
        ta_baseline,
        color="#e67e22",
        linestyle=":",
        linewidth=1.8,
        label=f"Uncalibrated Task Arithmetic, N=0 ({ta_baseline:.2f}%)",
    )
    ax1.plot(
        x_pos,
        avg_acc,
        color="#16a085",
        marker="D",
        markersize=7.5,
        linewidth=2.5,
        label="Task Arithmetic + FeatCal",
        zorder=4,
    )

    for xi, yi in zip(x_pos, avg_acc):
        ax1.annotate(
            f"{yi:.2f}%",
            xy=(xi, yi),
            xytext=(0, -16 if xi == 0 else 9),
            textcoords="offset points",
            ha="center",
            va="top" if xi == 0 else "bottom",
            fontsize=8.6,
            fontweight="bold",
            color="#0e6655",
        )

    y_min = min(ta_baseline, float(avg_acc.min())) - 1.2
    y_max = max(expert_avg_pct, float(avg_acc.max())) + 1.1
    ax1.set_ylim(y_min, y_max)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([f"{n}\n({n * len(TASKS)})" for n in n_vals], fontsize=9.3)
    ax1.set_xlabel("Unlabeled Calibration Samples per Task N (Total 6N)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Average Full-Test Accuracy (%)", fontsize=10.5, fontweight="bold")
    ax1.set_title("Accuracy Recovery vs. Calibration Sample Size", fontsize=11.5, fontweight="bold", pad=10)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower right", fontsize=8.5, frameon=True)

    # Panel B: Paired Bootstrap Gain vs N=0 (+pp with 95% CI)
    sub = df[df["N"] > 0].copy()
    sub_x = np.arange(len(sub))
    gains = sub["vs N=0 (pp)"].to_numpy(dtype=float)
    err_lo = gains - sub["CI95 low"].to_numpy(dtype=float)
    err_hi = sub["CI95 high"].to_numpy(dtype=float) - gains

    ax2.axhline(0.0, color="#555555", linestyle="--", linewidth=1.0)
    bars = ax2.bar(
        sub_x,
        gains,
        width=0.56,
        color="#16a085",
        alpha=0.88,
        edgecolor="#0e6655",
        linewidth=0.8,
        zorder=3,
    )
    ax2.errorbar(
        sub_x,
        gains,
        yerr=[err_lo, err_hi],
        fmt="none",
        ecolor="#1f2d3d",
        elinewidth=1.5,
        capsize=4.5,
        zorder=5,
    )

    for bar, g_val, hi_err in zip(bars, gains, err_hi):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            g_val + hi_err + 0.12,
            f"+{g_val:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#0e6655",
        )

    ax2.set_ylim(0.0, max(gains + err_hi) + 0.85)
    ax2.set_xticks(sub_x)
    ax2.set_xticklabels([f"{int(n)}\n({int(n) * len(TASKS)})" for n in sub["N"]], fontsize=9.3)
    ax2.set_xlabel("Unlabeled Calibration Samples per Task N (Total 6N)", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Gain vs. Uncalibrated N=0 (pp, 95% CI)", fontsize=10.5, fontweight="bold")
    ax2.set_title("Paired Bootstrap Gain Over Task Arithmetic", fontsize=11.5, fontweight="bold", pad=10)
    ax2.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "FeatCal Calibration Data Efficiency on CLIP ViT-B/32 (6 Tasks, 69,701 Test Images)",
        fontsize=12.8,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    config.set_seed(config.SEED)
    device = config.DEVICE
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tasks = list(TASKS)
    num_tasks = len(tasks)
    display = {t: config.TASK_DISPLAY_NAMES[t] for t in tasks}

    print("=" * 88)
    print("FEATCAL SAMPLE-SIZE ABLATION (TA gamma=0.50 + FeatCal lambda_ratio=0.05)")
    print("=" * 88)
    print(f"Device       : {device}")
    if torch.cuda.is_available():
        print(f"GPU          : {torch.cuda.get_device_name(0)}")
    print(f"Checkpoints  : {CKPT_DIR}")
    print(f"Sample Grid  : {SAMPLE_COUNTS} per task")
    print(f"Output Dir   : {OUT_DIR}")
    print("=" * 88)

    processor = load_clip_processor()
    clip = load_clip_model()
    for p in clip.parameters():
        p.requires_grad = False
    clip.to(device).eval()

    data: Dict[str, Dict[str, object]] = {"val": {}, "test": {}}
    text_embs: Dict[str, torch.Tensor] = {}
    for t in tasks:
        bundle = load_task_data(
            t,
            processor,
            full=True,
            include_train=False,
            persistent_workers=True,
        )
        data["val"][t] = list(bundle.val_loader)
        data["test"][t] = bundle.test_loader
        text_embs[t] = compute_text_embeddings(clip, processor, bundle.prompts, device)
        print(f"  Loaded {display[t]:<14} | val={bundle.num_val} | full_test={bundle.num_test:,}")

    deltas: List[TaskDeltas] = []
    for t in tasks:
        d, _ = extract_lora_deltas_from_checkpoint(CKPT_DIR / t)
        deltas.append(d)
    base_weights = get_base_target_weights(clip.vision_model, list(deltas[0].keys()))
    plain_sum = am.weighted_sum(deltas, [1.0] * num_tasks)
    delta_ta = am.match_norm(task_arithmetic_merge(deltas, 1.0), plain_sum, TA_GAMMA)

    @torch.no_grad()
    def evaluate(merged: Optional[TaskDeltas], split: str, names: Sequence[str]) -> Dict[str, np.ndarray]:
        apply_deltas_to_vision_model(clip.vision_model, base_weights, merged)
        out: Dict[str, np.ndarray] = {}
        for t in names:
            flags = []
            for images, labels in data[split][t]:
                logits = compute_clip_logits(
                    clip.vision_model,
                    clip.visual_projection,
                    clip.logit_scale,
                    images.to(device).float(),
                    text_embs[t],
                )
                flags.append((logits.argmax(-1).cpu() == labels).numpy())
            out[t] = np.concatenate(flags)
        return out

    def mean_acc(correct: Dict[str, np.ndarray]) -> float:
        return float(np.mean([v.mean() for v in correct.values()]))

    # Load or compute LoRA Expert full-test accuracies for Normalized (%) / Worst task norm (%)
    v3_npz_path = OUT_DIR / "test_predictions_correct.npz"
    expert_test_acc: Dict[str, float] = {}
    if v3_npz_path.exists():
        v3_npz = np.load(v3_npz_path)
        if all(f"LoRA Experts|{t}" in v3_npz for t in tasks):
            expert_test_acc = {t: float(v3_npz[f"LoRA Experts|{t}"].mean()) for t in tasks}
            print("  Loaded Single-Task LoRA Expert accuracies from test_predictions_correct.npz")
    if not expert_test_acc:
        for idx, t in enumerate(tasks):
            expert_test_acc[t] = float(evaluate(deltas[idx], "test", [t])[t].mean())

    max_n = max(SAMPLE_COUNTS)
    h0_full = v3._collect_unlabeled_calibration_embeddings(
        clip,
        processor,
        base_weights=base_weights,
        tasks=tasks,
        device=device,
        n_samples=max_n,
        batch_size=v3.FEATCAL_BATCH_SIZE,
        seed=config.SEED,
    )

    test_by_n: Dict[int, Dict[str, np.ndarray]] = {}
    val_by_n: Dict[int, float] = {}

    for n_samples in SAMPLE_COUNTS:
        if n_samples == 0:
            merged_deltas = delta_ta
        else:
            h0_sub = {t: h0_full[t][:n_samples] for t in tasks}
            merged_deltas = v3.featcal_calibrate(
                clip,
                base_weights=base_weights,
                init_deltas=delta_ta,
                expert_deltas=deltas,
                h0_by_task=h0_sub,
                tasks=tasks,
                lambda_ratio=FEATCAL_LAMBDA_RATIO,
                device=device,
                batch_size=v3.FEATCAL_BATCH_SIZE,
            )

        val_score = mean_acc(evaluate(merged_deltas, "val", tasks))
        test_corr = evaluate(merged_deltas, "test", tasks)
        val_by_n[n_samples] = val_score
        test_by_n[n_samples] = test_corr
        print(
            f"  [N={n_samples:<3} | total={n_samples * num_tasks:<4}] "
            f"val={100.0 * val_score:.2f}% | test={100.0 * mean_acc(test_corr):.2f}%"
        )

        if n_samples != 0:
            del merged_deltas
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del h0_full
    apply_deltas_to_vision_model(clip.vision_model, base_weights, None)

    ref_zero = test_by_n[0]
    rows: List[Dict[str, object]] = []
    for n_samples in SAMPLE_COUNTS:
        corr = test_by_n[n_samples]
        acc = am.accuracies(corr)
        row: Dict[str, object] = {
            "N": n_samples,
            "Total Unlabeled": n_samples * num_tasks,
        }
        for t in tasks:
            row[display[t]] = round(100.0 * acc[t], 2)
        row["Average (%)"] = round(100.0 * float(np.mean(list(acc.values()))), 2)
        row["Normalized (%)"] = round(
            100.0 * float(np.mean([acc[t] / expert_test_acc[t] for t in tasks])), 2
        )
        row["Worst task norm (%)"] = round(
            100.0 * float(min(acc[t] / expert_test_acc[t] for t in tasks)), 2
        )
        row["Val Avg (%)"] = round(100.0 * val_by_n[n_samples], 2)
        if n_samples == 0:
            row["vs N=0 (pp)"] = np.nan
            row["CI95 low"] = np.nan
            row["CI95 high"] = np.nan
        else:
            diff, lo, hi = am.paired_bootstrap(corr, ref_zero, n_boot=10000, seed=config.SEED)
            row["vs N=0 (pp)"] = round(diff, 2)
            row["CI95 low"] = round(lo, 2)
            row["CI95 high"] = round(hi, 2)
        rows.append(row)

    df_ablation = pd.DataFrame(rows)
    csv_path = OUT_DIR / "featcal_sample_ablation.csv"
    df_ablation.to_csv(csv_path, index=False)

    expert_avg_pct = 100.0 * float(np.mean(list(expert_test_acc.values())))
    plot_path = OUT_DIR / "plot_featcal_sample_ablation.png"
    plot_sample_ablation(df_ablation, expert_avg_pct=expert_avg_pct, output_path=plot_path)

    print("\n" + "=" * 88)
    print("FEATCAL SAMPLE ABLATION SUMMARY (featcal_sample_ablation.csv)")
    print("=" * 88)
    print(df_ablation.to_string(index=False))
    print(f"\nSaved CSV  : {csv_path}")
    print(f"Saved Plot : {plot_path}")


if __name__ == "__main__":
    main()
