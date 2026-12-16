"""Conference-paper-scale 6-task LoRA merging experiments on CLIP ViT-B/32 (results_paper/)."""

from __future__ import annotations

import gc
from itertools import combinations
from pathlib import Path
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import config

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch

from datasets_utils import (
    TaskDataBundle,
    compute_text_embeddings,
    load_clip_model,
    load_clip_processor,
    load_task_data,
)
from evaluate_and_plot import (
    _build_metric_row,
    _configure_plot_style,
    _evaluate_tasks,
    _tune_lambda_on_validation,
)
from merging_methods import (
    OSRContinualMerger,
    TaskDeltas,
    _truncated_svd,
    apply_deltas_to_vision_model,
    compute_headroom_weights,
    compute_osr_orthogonalized_deltas,
    compute_pairwise_interference,
    dare_ties_merge,
    extract_lora_deltas_from_checkpoint,
    get_base_target_weights,
    osr_merge,
    simple_average_merge,
    task_arithmetic_merge,
    ties_merge,
    weighted_sum_merge,
)
from train_loras import train_single_task

NEW_TASKS: Tuple[str, ...] = ("mnist", "cifar100")

CONTINUAL_ORDERS: Dict[str, List[str]] = {
    "Order 1": ["cifar10", "svhn", "fashion_mnist", "oxford_pet", "mnist", "cifar100"],
    "Order 2": ["cifar100", "mnist", "oxford_pet", "fashion_mnist", "svhn", "cifar10"],
    "Order 3": ["svhn", "cifar100", "cifar10", "mnist", "oxford_pet", "fashion_mnist"],
}


def clear_memory() -> None:
    """Release temporary CPU/GPU memory cleanly between stages."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def ensure_new_task_checkpoints(processor, seed: int = config.SEED) -> None:
    """Train LoRA adapters ONLY for newly added tasks (mnist, cifar100) if missing."""
    print("\n=== Step 0: Checking / Training New Task LoRA Checkpoints (MNIST, CIFAR100) ===")
    for task_name in NEW_TASKS:
        ckpt_dir = config.CHECKPOINT_DIR / task_name
        if (ckpt_dir / "adapter_config.json").exists() and (ckpt_dir / "training_meta.json").exists():
            print(f"[{config.TASK_DISPLAY_NAMES[task_name]}] Checkpoint already exists at {ckpt_dir}, skipping.")
            continue
        train_single_task(
            task_name=task_name,
            processor=processor,
            full=False,
            epochs=config.EPOCHS,
            batch_size=config.BATCH_SIZE,
            lr=config.LEARNING_RATE,
            seed=seed,
        )
        clear_memory()


def run_multitask_6tasks(
    clip_model,
    base_weights: Dict[str, torch.Tensor],
    bundles: Dict[str, TaskDataBundle],
    val_caches: Dict[str, List[Tuple[torch.Tensor, torch.Tensor]]],
    text_embs: Dict[str, torch.Tensor],
    task_deltas: Dict[str, TaskDeltas],
    lora_rank: int,
    device: str,
    amp_dtype: torch.dtype,
    seed: int = config.SEED,
) -> Tuple[pd.DataFrame, Dict[str, float], Dict[str, float], Dict[str, object]]:
    """Run all 7 setups across 6 tasks on full official test sets."""
    tasks = config.PAPER_TASKS
    print("\n=== Experiment 1: 6-Task Multi-Task Model Merging (Full Official Test Sets) ===")

    zs_val_accs = _evaluate_tasks(
        clip_model, base_weights, None, val_caches, text_embs, tasks, "val", device, amp_dtype
    )
    zs_test_accs = _evaluate_tasks(
        clip_model, base_weights, None, bundles, text_embs, tasks, "test", device, amp_dtype
    )

    headroom_weights = compute_headroom_weights(
        [zs_val_accs[t] for t in tasks], beta=config.OSR_HEADROOM_BETA
    )
    print("6-Task Headroom weights (from zero-shot val):")
    for t, w in zip(tasks, headroom_weights):
        print(
            f"  {config.TASK_DISPLAY_NAMES[t]:<15} zs_val={zs_val_accs[t] * 100:5.2f}% -> weight={w:.4f}"
        )

    expert_test_accs: Dict[str, float] = {}
    for t in tasks:
        res = _evaluate_tasks(
            clip_model, base_weights, task_deltas[t], bundles, text_embs, [t], "test", device, amp_dtype
        )
        expert_test_accs[t] = res[t]

    ordered_deltas = [task_deltas[t] for t in tasks]
    ordered_zs_val = [zs_val_accs[t] for t in tasks]

    # Simple Averaging
    simple_deltas = simple_average_merge(ordered_deltas)
    simple_test_accs = _evaluate_tasks(
        clip_model, base_weights, simple_deltas, bundles, text_embs, tasks, "test", device, amp_dtype
    )

    # Task Arithmetic
    ta_unscaled = task_arithmetic_merge(ordered_deltas, scaling=1.0)
    ta_lam, ta_deltas, _ = _tune_lambda_on_validation(
        method_label="Task Arithmetic (6-Task)",
        lambdas=config.TASK_ARITHMETIC_LAMBDAS,
        build_deltas_fn=lambda lam: {k: lam * v for k, v in ta_unscaled.items()},
        clip_model=clip_model,
        base_weights=base_weights,
        eval_sources=val_caches,
        text_embs=text_embs,
        task_names=tasks,
        device=device,
        amp_dtype=amp_dtype,
    )
    ta_test_accs = _evaluate_tasks(
        clip_model, base_weights, ta_deltas, bundles, text_embs, tasks, "test", device, amp_dtype
    )

    # TIES-Merging
    ties_unscaled = ties_merge(ordered_deltas, topk_percent=config.TIES_TOPK_PERCENT, scaling=1.0)
    ties_lam, ties_deltas, _ = _tune_lambda_on_validation(
        method_label="TIES-Merging (6-Task)",
        lambdas=config.TIES_LAMBDAS,
        build_deltas_fn=lambda lam: {k: lam * v for k, v in ties_unscaled.items()},
        clip_model=clip_model,
        base_weights=base_weights,
        eval_sources=val_caches,
        text_embs=text_embs,
        task_names=tasks,
        device=device,
        amp_dtype=amp_dtype,
    )
    ties_test_accs = _evaluate_tasks(
        clip_model, base_weights, ties_deltas, bundles, text_embs, tasks, "test", device, amp_dtype
    )

    # DARE-TIES
    dare_unscaled = dare_ties_merge(
        ordered_deltas, drop_rate=config.DARE_DROP_RATE, scaling=1.0, seed=seed
    )
    dare_lam, dare_deltas, _ = _tune_lambda_on_validation(
        method_label="DARE-TIES (6-Task)",
        lambdas=config.DARE_TIES_LAMBDAS,
        build_deltas_fn=lambda lam: {k: lam * v for k, v in dare_unscaled.items()},
        clip_model=clip_model,
        base_weights=base_weights,
        eval_sources=val_caches,
        text_embs=text_embs,
        task_names=tasks,
        device=device,
        amp_dtype=amp_dtype,
    )
    dare_test_accs = _evaluate_tasks(
        clip_model, base_weights, dare_deltas, bundles, text_embs, tasks, "test", device, amp_dtype
    )

    # OSR-Merge (Proposed)
    osr_unscaled, _ = osr_merge(
        deltas_list=ordered_deltas,
        zeroshot_accs=ordered_zs_val,
        rank=lora_rank,
        scaling=1.0,
        ortho_mode="whitening",
        headroom_beta=config.OSR_HEADROOM_BETA,
        ortho_v=config.OSR_ORTHO_V,
        svd_device=device,
    )
    osr_lam, osr_deltas, _ = _tune_lambda_on_validation(
        method_label="OSR-Merge (6-Task)",
        lambdas=config.PAPER_OSR_LAMBDAS,
        build_deltas_fn=lambda lam: {k: lam * v for k, v in osr_unscaled.items()},
        clip_model=clip_model,
        base_weights=base_weights,
        eval_sources=val_caches,
        text_embs=text_embs,
        task_names=tasks,
        device=device,
        amp_dtype=amp_dtype,
    )
    osr_test_accs = _evaluate_tasks(
        clip_model, base_weights, osr_deltas, bundles, text_embs, tasks, "test", device, amp_dtype
    )

    def _row(method_name: str, accs: Dict[str, float], lam_str: str) -> Dict[str, object]:
        row = _build_metric_row("Method", method_name, accs, expert_test_accs, tasks)
        row["Best Lambda"] = lam_str
        return row

    rows = [
        _row("Zero-Shot Base CLIP", zs_test_accs, "-"),
        _row("Single-Task LoRA Experts", expert_test_accs, "-"),
        _row("Simple Averaging", simple_test_accs, "-"),
        _row("Task Arithmetic", ta_test_accs, f"{ta_lam:.2f}"),
        _row("TIES-Merging", ties_test_accs, f"{ties_lam:.2f}"),
        _row("DARE-TIES", dare_test_accs, f"{dare_lam:.2f}"),
        _row("OSR-Merge (Proposed)", osr_test_accs, f"{osr_lam:.2f}"),
    ]

    artifacts = {
        "headroom_weights": headroom_weights,
        "unscaled_bases": {
            "Task Arithmetic": ta_unscaled,
            "TIES-Merging": ties_unscaled,
            "DARE-TIES": dare_unscaled,
            "OSR-Merge (Proposed)": osr_unscaled,
        },
        "precomputed_test": {
            ("Task Arithmetic", round(ta_lam, 4)): ta_test_accs,
            ("TIES-Merging", round(ties_lam, 4)): ties_test_accs,
            ("DARE-TIES", round(dare_lam, 4)): dare_test_accs,
            ("OSR-Merge (Proposed)", round(osr_lam, 4)): osr_test_accs,
        },
        "simple_test_accs": simple_test_accs,
        "ties_lam": ties_lam,
        "ties_test_accs": ties_test_accs,
        "dare_lam": dare_lam,
        "dare_test_accs": dare_test_accs,
        "ta_lam": ta_lam,
        "ta_test_accs": ta_test_accs,
        "osr_lam": osr_lam,
        "osr_test_accs": osr_test_accs,
    }
    return pd.DataFrame(rows), zs_val_accs, expert_test_accs, artifacts


def run_ablation_6tasks(
    clip_model,
    base_weights: Dict[str, torch.Tensor],
    bundles: Dict[str, TaskDataBundle],
    val_caches: Dict[str, List[Tuple[torch.Tensor, torch.Tensor]]],
    text_embs: Dict[str, torch.Tensor],
    task_deltas: Dict[str, TaskDeltas],
    zs_val_accs: Dict[str, float],
    expert_test_accs: Dict[str, float],
    artifacts: Dict[str, object],
    lora_rank: int,
    device: str,
    amp_dtype: torch.dtype,
) -> pd.DataFrame:
    """Run 6-task component ablation study on full official test sets."""
    print("\n=== Experiment 2: 6-Task Component Ablation Study ===")
    tasks = config.PAPER_TASKS
    ordered_deltas = [task_deltas[t] for t in tasks]
    ordered_zs_val = [zs_val_accs[t] for t in tasks]
    headroom_weights: List[float] = artifacts["headroom_weights"]  # type: ignore[assignment]

    ta_lam = float(artifacts["ta_lam"])  # type: ignore[arg-type]
    ta_test_accs: Dict[str, float] = artifacts["ta_test_accs"]  # type: ignore[assignment]

    # Headroom-Only
    hr_unscaled = weighted_sum_merge(ordered_deltas, headroom_weights, scaling=1.0)
    hr_lam, hr_deltas, _ = _tune_lambda_on_validation(
        method_label="Ablation: Headroom-Only (6-Task)",
        lambdas=config.PAPER_OSR_LAMBDAS,
        build_deltas_fn=lambda lam: {k: lam * v for k, v in hr_unscaled.items()},
        clip_model=clip_model,
        base_weights=base_weights,
        eval_sources=val_caches,
        text_embs=text_embs,
        task_names=tasks,
        device=device,
        amp_dtype=amp_dtype,
    )
    hr_test_accs = _evaluate_tasks(
        clip_model, base_weights, hr_deltas, bundles, text_embs, tasks, "test", device, amp_dtype
    )

    # Orthogonal-Only
    ortho_unscaled, _ = osr_merge(
        deltas_list=ordered_deltas,
        zeroshot_accs=ordered_zs_val,
        rank=lora_rank,
        scaling=1.0,
        ortho_mode="whitening",
        headroom_beta=0.0,
        ortho_v=config.OSR_ORTHO_V,
        svd_device=device,
    )
    ortho_lam, ortho_deltas, _ = _tune_lambda_on_validation(
        method_label="Ablation: Orthogonal-Only (6-Task)",
        lambdas=config.PAPER_OSR_LAMBDAS,
        build_deltas_fn=lambda lam: {k: lam * v for k, v in ortho_unscaled.items()},
        clip_model=clip_model,
        base_weights=base_weights,
        eval_sources=val_caches,
        text_embs=text_embs,
        task_names=tasks,
        device=device,
        amp_dtype=amp_dtype,
    )
    ortho_test_accs = _evaluate_tasks(
        clip_model, base_weights, ortho_deltas, bundles, text_embs, tasks, "test", device, amp_dtype
    )

    osr_lam = float(artifacts["osr_lam"])  # type: ignore[arg-type]
    osr_test_accs: Dict[str, float] = artifacts["osr_test_accs"]  # type: ignore[assignment]

    specs = [
        ("Task Arithmetic (Baseline)", "No", "No", ta_test_accs, ta_lam),
        ("Headroom-Only", "No", "Yes", hr_test_accs, hr_lam),
        ("Orthogonal-Only", "Yes", "No", ortho_test_accs, ortho_lam),
        ("Full OSR-Merge", "Yes", "Yes", osr_test_accs, osr_lam),
    ]
    rows = [
        {
            **_build_metric_row(
                "Variant",
                variant,
                accs,
                expert_test_accs,
                tasks,
                extra_fields={"Orthogonal SVD": use_ortho, "Headroom Weights": use_hr},
            ),
            "Best Lambda": f"{lam:.2f}",
        }
        for variant, use_ortho, use_hr, accs, lam in specs
    ]
    return pd.DataFrame(rows)


def run_continual_multiorder(
    clip_model,
    base_weights: Dict[str, torch.Tensor],
    bundles: Dict[str, TaskDataBundle],
    val_caches: Dict[str, List[Tuple[torch.Tensor, torch.Tensor]]],
    text_embs: Dict[str, torch.Tensor],
    task_deltas: Dict[str, TaskDeltas],
    zs_val_accs: Dict[str, float],
    artifacts: Dict[str, object],
    lora_rank: int,
    device: str,
    amp_dtype: torch.dtype,
    seed: int = config.SEED,
) -> pd.DataFrame:
    """Run sequential merging (Steps 1 -> 6) across 3 task orders and compute Mean +/- Std."""
    print("\n=== Experiment 3: Multi-Order Continual Merging (3 Task Orders x 6 Steps) ===")
    methods = ["Simple Averaging", "TIES-Merging", "DARE-TIES", "OSR-Merge (Proposed)"]

    # Order-invariant cache for Simple Averaging and TIES-Merging (keyed by frozenset of seen tasks)
    set_cache: Dict[Tuple[str, frozenset], Tuple[Dict[str, float], str]] = {
        ("Simple Averaging", frozenset(config.PAPER_TASKS)): (
            artifacts["simple_test_accs"],  # type: ignore[dict-item]
            "-",
        ),
        ("TIES-Merging", frozenset(config.PAPER_TASKS)): (
            artifacts["ties_test_accs"],  # type: ignore[dict-item]
            f"{float(artifacts['ties_lam']):.2f}",  # type: ignore[arg-type]
        ),
    }
    # Order-dependent cache for DARE-TIES keyed by exact sequence tuple
    seq_cache: Dict[Tuple[str, Tuple[str, ...]], Tuple[Dict[str, float], str]] = {
        ("DARE-TIES", tuple(CONTINUAL_ORDERS["Order 1"])): (
            artifacts["dare_test_accs"],  # type: ignore[dict-item]
            f"{float(artifacts['dare_lam']):.2f}",  # type: ignore[arg-type]
        ),
    }

    # Store per-(method, step, order_name) -> (avg_acc_pct, avg_forgetting_pct)
    metrics_by_method_step: Dict[Tuple[str, int], Dict[str, Tuple[float, float]]] = {}

    for order_name, order_tasks in CONTINUAL_ORDERS.items():
        print(f"  Running {order_name}: {' -> '.join(config.TASK_DISPLAY_NAMES[t] for t in order_tasks)}")
        acc_history: Dict[str, List[Dict[str, float]]] = {m: [] for m in methods}
        osr_continual = OSRContinualMerger(
            rank=lora_rank,
            headroom_beta=config.OSR_HEADROOM_BETA,
            ortho_v=config.OSR_ORTHO_V,
            svd_device=device,
        )

        for step_idx in range(1, len(order_tasks) + 1):
            seen_tasks = order_tasks[:step_idx]
            seen_set = frozenset(seen_tasks)
            seen_tuple = tuple(seen_tasks)
            added_task = order_tasks[step_idx - 1]
            seen_deltas = [task_deltas[t] for t in seen_tasks]

            osr_continual.add_task(task_deltas[added_task], zs_val_accs[added_task])

            # 1) Simple Averaging
            avg_key = ("Simple Averaging", seen_set)
            if avg_key in set_cache:
                avg_test, _ = set_cache[avg_key]
            else:
                avg_deltas = simple_average_merge(seen_deltas)
                avg_test = _evaluate_tasks(
                    clip_model, base_weights, avg_deltas, bundles, text_embs, seen_tasks, "test", device, amp_dtype
                )
                set_cache[avg_key] = (avg_test, "-")

            # 2) TIES-Merging
            ties_key = ("TIES-Merging", seen_set)
            if ties_key in set_cache:
                ties_test, ties_lam_str = set_cache[ties_key]
            else:
                ties_unscaled = ties_merge(
                    seen_deltas, topk_percent=config.TIES_TOPK_PERCENT, scaling=1.0
                )
                ties_lam, ties_deltas, _ = _tune_lambda_on_validation(
                    method_label=f"{order_name} TIES Step {step_idx}",
                    lambdas=config.TIES_LAMBDAS,
                    build_deltas_fn=lambda lam: {k: lam * v for k, v in ties_unscaled.items()},
                    clip_model=clip_model,
                    base_weights=base_weights,
                    eval_sources=val_caches,
                    text_embs=text_embs,
                    task_names=seen_tasks,
                    device=device,
                    amp_dtype=amp_dtype,
                    verbose=False,
                )
                ties_test = _evaluate_tasks(
                    clip_model, base_weights, ties_deltas, bundles, text_embs, seen_tasks, "test", device, amp_dtype
                )
                ties_lam_str = f"{ties_lam:.2f}"
                set_cache[ties_key] = (ties_test, ties_lam_str)

            # 3) DARE-TIES
            dare_key = ("DARE-TIES", seen_tuple)
            if dare_key in seq_cache:
                dare_test, dare_lam_str = seq_cache[dare_key]
            else:
                dare_unscaled = dare_ties_merge(
                    seen_deltas, drop_rate=config.DARE_DROP_RATE, scaling=1.0, seed=seed
                )
                dare_lam, dare_deltas, _ = _tune_lambda_on_validation(
                    method_label=f"{order_name} DARE-TIES Step {step_idx}",
                    lambdas=config.DARE_TIES_LAMBDAS,
                    build_deltas_fn=lambda lam: {k: lam * v for k, v in dare_unscaled.items()},
                    clip_model=clip_model,
                    base_weights=base_weights,
                    eval_sources=val_caches,
                    text_embs=text_embs,
                    task_names=seen_tasks,
                    device=device,
                    amp_dtype=amp_dtype,
                    verbose=False,
                )
                dare_test = _evaluate_tasks(
                    clip_model, base_weights, dare_deltas, bundles, text_embs, seen_tasks, "test", device, amp_dtype
                )
                dare_lam_str = f"{dare_lam:.2f}"
                seq_cache[dare_key] = (dare_test, dare_lam_str)

            # 4) OSR-Merge (always order-dependent sequential Gram-Schmidt)
            osr_lam, osr_deltas, _ = _tune_lambda_on_validation(
                method_label=f"{order_name} OSR Step {step_idx}",
                lambdas=config.PAPER_OSR_LAMBDAS,
                build_deltas_fn=lambda lam: osr_continual.get_merged_deltas(scaling=lam),
                clip_model=clip_model,
                base_weights=base_weights,
                eval_sources=val_caches,
                text_embs=text_embs,
                task_names=seen_tasks,
                device=device,
                amp_dtype=amp_dtype,
                verbose=False,
            )
            osr_test = _evaluate_tasks(
                clip_model, base_weights, osr_deltas, bundles, text_embs, seen_tasks, "test", device, amp_dtype
            )

            step_results = {
                "Simple Averaging": avg_test,
                "TIES-Merging": ties_test,
                "DARE-TIES": dare_test,
                "OSR-Merge (Proposed)": osr_test,
            }

            for m_name in methods:
                test_accs = step_results[m_name]
                acc_history[m_name].append(test_accs)
                avg_acc = float(np.mean([test_accs[t] for t in seen_tasks])) * 100.0
                if step_idx == 1:
                    avg_forgetting = 0.0
                else:
                    forgetting_vals: List[float] = []
                    for prev_idx, prev_task in enumerate(seen_tasks[:-1]):
                        peak_prev = max(
                            acc_history[m_name][s][prev_task]
                            for s in range(prev_idx, step_idx - 1)
                        )
                        forgetting_vals.append(max(0.0, peak_prev - test_accs[prev_task]) * 100.0)
                    avg_forgetting = float(np.mean(forgetting_vals))

                metrics_by_method_step.setdefault((m_name, step_idx), {})[order_name] = (
                    avg_acc,
                    avg_forgetting,
                )

    rows: List[Dict[str, object]] = []
    for step_idx in range(1, len(config.PAPER_TASKS) + 1):
        for m_name in methods:
            per_order = metrics_by_method_step[(m_name, step_idx)]
            accs = [per_order[o][0] for o in ("Order 1", "Order 2", "Order 3")]
            forgets = [per_order[o][1] for o in ("Order 1", "Order 2", "Order 3")]
            rows.append(
                {
                    "Step": step_idx,
                    "Method": m_name,
                    "Order1_AvgAcc": round(accs[0], 2),
                    "Order2_AvgAcc": round(accs[1], 2),
                    "Order3_AvgAcc": round(accs[2], 2),
                    "Avg_Accuracy_Mean": round(float(np.mean(accs)), 2),
                    "Avg_Accuracy_Std": round(float(np.std(accs, ddof=0)), 2),
                    "Order1_Forgetting": round(forgets[0], 2),
                    "Order2_Forgetting": round(forgets[1], 2),
                    "Order3_Forgetting": round(forgets[2], 2),
                    "Avg_Forgetting_Mean": round(float(np.mean(forgets)), 2),
                    "Avg_Forgetting_Std": round(float(np.std(forgets, ddof=0)), 2),
                }
            )
    return pd.DataFrame(rows)


def run_lambda_sensitivity_6tasks(
    clip_model,
    base_weights: Dict[str, torch.Tensor],
    bundles: Dict[str, TaskDataBundle],
    text_embs: Dict[str, torch.Tensor],
    expert_test_accs: Dict[str, float],
    artifacts: Dict[str, object],
    device: str,
    amp_dtype: torch.dtype,
) -> pd.DataFrame:
    """Evaluate 6-task full test accuracy across PAPER_LAMBDA_SENSITIVITY_GRID."""
    print("\n=== Experiment 4A: 6-Task Lambda Sensitivity Analysis ===")
    tasks = config.PAPER_TASKS
    unscaled_bases: Dict[str, TaskDeltas] = artifacts["unscaled_bases"]  # type: ignore[assignment]
    precomputed_test: Dict[Tuple[str, float], Dict[str, float]] = artifacts["precomputed_test"]  # type: ignore[assignment]
    methods = ["Task Arithmetic", "TIES-Merging", "DARE-TIES", "OSR-Merge (Proposed)"]

    rows: List[Dict[str, object]] = []
    for method in methods:
        base_delta = unscaled_bases[method]
        for lam in config.PAPER_LAMBDA_SENSITIVITY_GRID:
            cache_key = (method, round(float(lam), 4))
            if cache_key in precomputed_test:
                test_accs = precomputed_test[cache_key]
            else:
                scaled = {k: float(lam) * v for k, v in base_delta.items()}
                test_accs = _evaluate_tasks(
                    clip_model, base_weights, scaled, bundles, text_embs, tasks, "test", device, amp_dtype
                )
            row = _build_metric_row(
                "Method",
                method,
                test_accs,
                expert_test_accs,
                tasks,
                extra_fields={"Lambda": float(lam)},
            )
            print(
                f"  [{method:<20}] lambda={lam:.1f} -> test_avg={row['Average Accuracy (%)']:.2f}%"
            )
            rows.append(row)

    return pd.DataFrame(rows)


def run_interference_diagnostics_6tasks(
    task_deltas: Dict[str, TaskDeltas],
    zs_val_accs: Dict[str, float],
    lora_rank: int,
    device: str,
) -> pd.DataFrame:
    """Compute layer-wise pairwise |CosSim|, subspace overlap (U), and sign conflict across 6 tasks."""
    print("\n=== Experiment 4B: 6-Task Layer-Wise Interference Diagnostics ===")
    tasks = config.PAPER_TASKS
    ordered_deltas = [task_deltas[t] for t in tasks]
    ordered_zs_val = [zs_val_accs[t] for t in tasks]

    ortho_deltas, _ = compute_osr_orthogonalized_deltas(
        deltas_list=ordered_deltas,
        zeroshot_accs=ordered_zs_val,
        rank=lora_rank,
        ortho_mode="whitening",
        headroom_beta=config.OSR_HEADROOM_BETA,
        ortho_v=config.OSR_ORTHO_V,
        svd_device=device,
    )

    num_layers = 12
    proj_names = config.LORA_TARGET_MODULES
    task_pairs = list(combinations(range(len(tasks)), 2))

    rows: List[Dict[str, object]] = []
    for layer_idx in range(num_layers):
        cos_before_list: List[float] = []
        abs_cos_before_list: List[float] = []
        sign_before_list: List[float] = []
        ov_u_before_list: List[float] = []

        cos_after_list: List[float] = []
        abs_cos_after_list: List[float] = []
        sign_after_list: List[float] = []
        ov_u_after_list: List[float] = []

        for proj in proj_names:
            key = f"encoder.layers.{layer_idx}.self_attn.{proj}"
            u_before = [_truncated_svd(ordered_deltas[t][key], lora_rank, device)[0] for t in range(len(tasks))]
            u_after = [_truncated_svd(ortho_deltas[t][key], lora_rank, device)[0] for t in range(len(tasks))]
            for i, j in task_pairs:
                c_b, s_b = compute_pairwise_interference(ordered_deltas[i][key], ordered_deltas[j][key])
                c_a, s_a = compute_pairwise_interference(ortho_deltas[i][key], ortho_deltas[j][key])
                ov_b = float(torch.linalg.matrix_norm(u_before[i].T @ u_before[j]).item() / np.sqrt(lora_rank))
                ov_a = float(torch.linalg.matrix_norm(u_after[i].T @ u_after[j]).item() / np.sqrt(lora_rank))

                cos_before_list.append(c_b)
                abs_cos_before_list.append(abs(c_b))
                sign_before_list.append(s_b)
                ov_u_before_list.append(ov_b)

                cos_after_list.append(c_a)
                abs_cos_after_list.append(abs(c_a))
                sign_after_list.append(s_a)
                ov_u_after_list.append(ov_a)

        rows.append(
            {
                "Layer": layer_idx,
                "cos_sim_before": round(float(np.mean(cos_before_list)), 6),
                "abs_cos_sim_before": round(float(np.mean(abs_cos_before_list)), 6),
                "subspace_overlap_u_before": round(float(np.mean(ov_u_before_list)), 6),
                "sign_conflict_pct_before": round(float(np.mean(sign_before_list)), 3),
                "cos_sim_after": round(float(np.mean(cos_after_list)), 6),
                "abs_cos_sim_after": round(float(np.mean(abs_cos_after_list)), 6),
                "subspace_overlap_u_after": round(float(np.mean(ov_u_after_list)), 6),
                "sign_conflict_pct_after": round(float(np.mean(sign_after_list)), 3),
            }
        )

    return pd.DataFrame(rows)


def plot_multitask_6tasks(df: pd.DataFrame, output_path: Path) -> None:
    """Create 300-DPI grouped bar chart across all 6 datasets + Average."""
    _configure_plot_style()
    categories = [config.TASK_DISPLAY_NAMES[t] for t in config.PAPER_TASKS] + ["Average Accuracy (%)"]
    category_labels = [config.TASK_DISPLAY_NAMES[t] for t in config.PAPER_TASKS] + ["Average"]

    methods = df["Method"].tolist()
    palette = ["#7f8c8d", "#2c3e50", "#3498db", "#e67e22", "#9b59b6", "#e74c3c", "#16a085"]

    fig, ax = plt.subplots(figsize=(15.8, 6.0))
    x = np.arange(len(categories))
    total_width = 0.84
    bar_width = total_width / len(methods)

    for idx, method in enumerate(methods):
        row = df[df["Method"] == method].iloc[0]
        vals = [float(row[c]) for c in categories]
        offsets = x - total_width / 2.0 + (idx + 0.5) * bar_width
        bars = ax.bar(
            offsets,
            vals,
            width=bar_width * 0.94,
            label=method,
            color=palette[idx % len(palette)],
            edgecolor="white",
            linewidth=0.5,
        )
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=5.8,
                rotation=90,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(category_labels, fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Test Accuracy (%)", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.set_title(
        "6-Task Multi-Task LoRA Model Merging on CLIP ViT-B/32 (Full Official Test Sets, N=69,701)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.11),
        ncol=4,
        frameon=True,
        fontsize=9.2,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_6tasks(df: pd.DataFrame, output_path: Path) -> None:
    """Create 300-DPI 2-panel ablation chart across all 6 full official test sets."""
    _configure_plot_style()
    task_cols = [config.TASK_DISPLAY_NAMES[t] for t in config.PAPER_TASKS]
    variants = df["Variant"].tolist()
    palette = ["#e67e22", "#3498db", "#9b59b6", "#16a085"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.2, 5.4), gridspec_kw={"width_ratios": [1.55, 1.0]}
    )

    x = np.arange(len(task_cols))
    total_width = 0.80
    bar_width = total_width / len(variants)
    for idx, variant in enumerate(variants):
        row = df[df["Variant"] == variant].iloc[0]
        vals = [float(row[c]) for c in task_cols]
        offsets = x - total_width / 2.0 + (idx + 0.5) * bar_width
        bars = ax1.bar(
            offsets,
            vals,
            width=bar_width * 0.92,
            label=variant,
            color=palette[idx % len(palette)],
            edgecolor="white",
            linewidth=0.6,
        )
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=6.5,
                rotation=90,
            )

    min_task_val = float(df[task_cols].min().min())
    ax1.set_ylim(max(0.0, min_task_val - 6.0), 103.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(task_cols, fontsize=9.8, fontweight="bold")
    ax1.set_ylabel("Test Accuracy (%)", fontsize=10.5, fontweight="bold")
    ax1.set_title("Per-Dataset Test Accuracy by Component", fontsize=11.5, fontweight="bold")
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=2,
        fontsize=8.5,
        frameon=True,
    )

    x2 = np.arange(len(variants))
    avg_vals = df["Average Accuracy (%)"].astype(float).tolist()
    norm_vals = df["Normalized Accuracy (%)"].astype(float).tolist()
    w2 = 0.36
    bars_avg = ax2.bar(
        x2 - w2 / 2.0, avg_vals, width=w2, label="Average Accuracy (%)", color="#2c3e50", edgecolor="white"
    )
    bars_norm = ax2.bar(
        x2 + w2 / 2.0, norm_vals, width=w2, label="Normalized Accuracy (%)", color="#16a085", edgecolor="white"
    )
    for bars in (bars_avg, bars_norm):
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
            )

    min_summary_val = min(min(avg_vals), min(norm_vals))
    ax2.set_ylim(max(0.0, min_summary_val - 5.0), 102.0)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([v.replace(" (", "\n(") for v in variants], fontsize=8.4, fontweight="bold")
    ax2.set_ylabel("Score (%)", fontsize=10.5, fontweight="bold")
    ax2.set_title("Overall Average & Normalized Accuracy", fontsize=11.5, fontweight="bold")
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=2,
        fontsize=8.5,
        frameon=True,
    )

    fig.suptitle(
        "6-Task Ablation Study: Orthogonal Subspace Projection & Headroom Weighting",
        fontsize=12.8,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_continual_multiorder(df: pd.DataFrame, output_path: Path) -> None:
    """Create 300-DPI Mean +/- Std line plots across 3 task orders and 6 continual steps."""
    _configure_plot_style()
    methods = ["Simple Averaging", "TIES-Merging", "DARE-TIES", "OSR-Merge (Proposed)"]
    styles = {
        "Simple Averaging": {"color": "#3498db", "marker": "o", "linestyle": "--"},
        "TIES-Merging": {"color": "#9b59b6", "marker": "s", "linestyle": "-."},
        "DARE-TIES": {"color": "#e74c3c", "marker": "^", "linestyle": ":"},
        "OSR-Merge (Proposed)": {"color": "#16a085", "marker": "D", "linestyle": "-"},
    }

    steps = sorted(df["Step"].unique().tolist())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))

    for method in methods:
        sub = df[df["Method"] == method].sort_values("Step")
        st = styles[method]
        x = sub["Step"].to_numpy(dtype=float)

        acc_mean = sub["Avg_Accuracy_Mean"].to_numpy(dtype=float)
        acc_std = sub["Avg_Accuracy_Std"].to_numpy(dtype=float)
        ax1.plot(x, acc_mean, label=method, linewidth=2.3, markersize=7, **st)
        ax1.fill_between(x, acc_mean - acc_std, acc_mean + acc_std, color=st["color"], alpha=0.16)

        f_mean = sub["Avg_Forgetting_Mean"].to_numpy(dtype=float)
        f_std = sub["Avg_Forgetting_Std"].to_numpy(dtype=float)
        ax2.plot(x, f_mean, label=method, linewidth=2.3, markersize=7, **st)
        ax2.fill_between(x, np.maximum(0.0, f_mean - f_std), f_mean + f_std, color=st["color"], alpha=0.16)

    ax1.set_title("Multi-Order Continual Average Accuracy (Mean ± Std)", fontsize=11.5, fontweight="bold")
    ax1.set_xticks(steps)
    ax1.set_xticklabels([f"Step {s}" for s in steps], fontsize=9.8, fontweight="bold")
    ax1.set_xlabel("Continual Task Sequence Step (1 → 6)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Average Test Accuracy (%)", fontsize=10.5, fontweight="bold")
    min_acc = float((df["Avg_Accuracy_Mean"] - df["Avg_Accuracy_Std"]).min())
    ax1.set_ylim(max(0.0, min_acc - 8.0), 102.0)
    ax1.legend(loc="lower left", fontsize=8.8, frameon=True)

    ax2.set_title("Multi-Order Continual Forgetting (Mean ± Std)", fontsize=11.5, fontweight="bold")
    ax2.set_xticks(steps)
    ax2.set_xticklabels([f"Step {s}" for s in steps], fontsize=9.8, fontweight="bold")
    ax2.set_xlabel("Continual Task Sequence Step (1 → 6)", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Average Forgetting (%)", fontsize=10.5, fontweight="bold")
    max_f = float((df["Avg_Forgetting_Mean"] + df["Avg_Forgetting_Std"]).max())
    ax2.set_ylim(-0.5, max(5.0, max_f * 1.15))
    ax2.legend(loc="upper left", fontsize=8.8, frameon=True)

    fig.suptitle(
        "Multi-Order Continual LoRA Merging Across 3 Diverse Task Permutations (6 Tasks, Full Test)",
        fontsize=12.8,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_lambda_sensitivity_6tasks(df: pd.DataFrame, output_path: Path) -> None:
    """Create 300-DPI line plot across lambda in [0.3..4.0] on 6 full test sets."""
    _configure_plot_style()
    methods = ["Task Arithmetic", "TIES-Merging", "DARE-TIES", "OSR-Merge (Proposed)"]
    styles = {
        "Task Arithmetic": {"color": "#e67e22", "marker": "o", "linestyle": "--"},
        "TIES-Merging": {"color": "#9b59b6", "marker": "s", "linestyle": "-."},
        "DARE-TIES": {"color": "#e74c3c", "marker": "^", "linestyle": ":"},
        "OSR-Merge (Proposed)": {"color": "#16a085", "marker": "D", "linestyle": "-"},
    }

    lambdas = sorted(df["Lambda"].unique().tolist())
    fig, ax = plt.subplots(figsize=(10.2, 5.4))

    peak_records = []
    for method in methods:
        sub = df[df["Method"] == method].sort_values("Lambda")
        st = styles[method]
        ax.plot(
            sub["Lambda"],
            sub["Average Accuracy (%)"],
            label=method,
            linewidth=2.4,
            markersize=7.5,
            **st,
        )
        peak_row = sub.loc[sub["Average Accuracy (%)"].idxmax()]
        peak_records.append(
            (
                method,
                float(peak_row["Lambda"]),
                float(peak_row["Average Accuracy (%)"]),
                st["color"],
            )
        )

    # Offset peak labels that collide horizontally/vertically (e.g., same optimal lambda)
    placed_offsets = {}
    for idx, (method, px, py, color) in enumerate(peak_records):
        collisions = [
            j
            for j, (_, ox, oy, _) in enumerate(peak_records)
            if abs(px - ox) < 0.25 and abs(py - oy) < 4.0
        ]
        if len(collisions) <= 1:
            offset = (0, 9)
            arrow = None
        else:
            rank = collisions.index(idx)
            # Stagger colliding labels symmetrically above the shared peak with thin leaders
            dx = -26 if rank % 2 == 0 else 26
            dy = 13 + (rank // 2) * 14
            offset = (dx, dy)
            arrow = dict(arrowstyle="-", color=color, lw=0.9, alpha=0.75)
        placed_offsets[method] = (offset, arrow)

    for method, px, py, color in peak_records:
        offset, arrow = placed_offsets[method]
        ax.annotate(
            f"{py:.2f}%",
            xy=(px, py),
            xytext=offset,
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=color,
            arrowprops=arrow,
        )

    ax.set_xticks(lambdas)
    ax.set_xticklabels([f"{l:.1f}" for l in lambdas], fontsize=9.8)
    ax.set_xlabel("Merging Scaling Factor (λ)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Average Full-Test Accuracy (%)", fontsize=11, fontweight="bold")
    min_acc = float(df["Average Accuracy (%)"].min())
    max_acc = float(df["Average Accuracy (%)"].max())
    ax.set_ylim(max(0.0, min_acc - 6.0), min(102.0, max_acc + 7.5))
    ax.set_title(
        "6-Task Lambda Sensitivity Analysis Across LoRA Merging Methods",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.legend(loc="best", fontsize=9.5, frameon=True)
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_interference_6tasks(df: pd.DataFrame, output_path: Path) -> None:
    """Create 300-DPI 3-panel plot: |CosSim|, Subspace Overlap U, and Sign Conflict (%)."""
    _configure_plot_style()
    layers = df["Layer"].tolist()

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.0, 4.6))

    panels = [
        (
            ax1,
            "abs_cos_sim_before",
            "abs_cos_sim_after",
            "Pairwise |Cosine Similarity|",
            "Mean |Cosine Similarity|",
            False,
        ),
        (
            ax2,
            "subspace_overlap_u_before",
            "subspace_overlap_u_after",
            "Output Subspace Overlap (U)",
            "Normalized Overlap ||U_i^T U_j||_F / sqrt(r)",
            False,
        ),
        (
            ax3,
            "sign_conflict_pct_before",
            "sign_conflict_pct_after",
            "Pairwise Sign Conflict Ratio (%)",
            "Sign Conflict Ratio (%)",
            True,
        ),
    ]

    for ax, col_b, col_a, title, ylabel, add_50_line in panels:
        ax.plot(
            layers,
            df[col_b],
            label="Before OSR (Raw LoRAs)",
            color="#e74c3c",
            marker="o",
            linewidth=2.1,
        )
        ax.plot(
            layers,
            df[col_a],
            label="After OSR (Orthogonalized)",
            color="#16a085",
            marker="D",
            linewidth=2.1,
        )
        if add_50_line:
            ax.axhline(50.0, color="#7f8c8d", linestyle=":", linewidth=1.2, label="50% Orthogonal Baseline")
        ax.set_title(title, fontsize=11.2, fontweight="bold")
        ax.set_xlabel("ViT Transformer Layer Index", fontsize=10, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=10, fontweight="bold")
        ax.set_xticks(layers)
        ax.legend(loc="best", fontsize=8.3, frameon=True)

    fig.suptitle(
        "6-Task Cross-Task Interference Diagnostics Across CLIP ViT-B/32 Vision Layers (15 Task Pairs)",
        fontsize=12.8,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    config.ensure_dirs()
    config.RESULTS_PAPER_DIR.mkdir(parents=True, exist_ok=True)
    config.set_seed(config.SEED)

    device = config.DEVICE
    amp_dtype = config.get_amp_dtype()
    if device == "cuda":
        torch.set_float32_matmul_precision("high")

    print("=" * 84)
    print("6-TASK CONFERENCE-SCALE LORA MERGING EVALUATION ON CLIP ViT-B/32")
    print("=" * 84)
    print(f"Device       : {device}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU          : {props.name} ({props.total_memory / (1024 ** 3):.2f} GB VRAM)")
    print(f"Infer Dtype  : {amp_dtype} (batch_size=128, num_workers={config.NUM_WORKERS})")
    print(f"Output Dir   : {config.RESULTS_PAPER_DIR}")
    print("=" * 84)

    processor = load_clip_processor(config.MODEL_NAME, config.CACHE_DIR)

    # Train ONLY the 2 new tasks (mnist, cifar100); keep the 4 existing checkpoints untouched
    ensure_new_task_checkpoints(processor=processor, seed=config.SEED)
    clear_memory()

    clip_model = load_clip_model(config.MODEL_NAME, config.CACHE_DIR)
    for param in clip_model.parameters():
        param.requires_grad = False
    clip_model.to(device)
    clip_model.eval()

    # Load all 6 tasks with 500-sample validation caches and FULL official test sets
    bundles: Dict[str, TaskDataBundle] = {}
    val_caches: Dict[str, List[Tuple[torch.Tensor, torch.Tensor]]] = {}
    text_embs: Dict[str, torch.Tensor] = {}
    total_test_images = 0
    for task_name in config.PAPER_TASKS:
        bundle = load_task_data(
            task_name=task_name,
            processor=processor,
            full=False,
            full_test=True,
            seed=config.SEED,
            eval_batch_size=128,
            num_workers=config.NUM_WORKERS,
            pin_memory=config.PIN_MEMORY,
            include_train=False,
            persistent_workers=True,
        )
        bundles[task_name] = bundle
        val_caches[task_name] = [(imgs, lbls) for imgs, lbls in bundle.val_loader]
        text_embs[task_name] = compute_text_embeddings(
            clip_model=clip_model,
            processor=processor,
            prompts=bundle.prompts,
            device=device,
        )
        total_test_images += bundle.num_test
        print(
            f"  Loaded {bundle.display_name:<14} | val={bundle.num_val} | "
            f"full_test={bundle.num_test:,} | classes={len(bundle.class_names)}"
        )
    print(f"  Total Official Test Images: {total_test_images:,}")

    # Extract LoRA delta weights for all 6 tasks
    task_deltas: Dict[str, TaskDeltas] = {}
    lora_rank = config.LORA_R
    for task_name in config.PAPER_TASKS:
        deltas, r = extract_lora_deltas_from_checkpoint(config.CHECKPOINT_DIR / task_name)
        task_deltas[task_name] = deltas
        lora_rank = r

    target_layer_names = list(task_deltas[config.PAPER_TASKS[0]].keys())
    base_weights = get_base_target_weights(clip_model.vision_model, target_layer_names)

    # Experiment 1: 6-Task Multi-Task Merging
    df_multitask, zs_val_accs, expert_test_accs, artifacts = run_multitask_6tasks(
        clip_model=clip_model,
        base_weights=base_weights,
        bundles=bundles,
        val_caches=val_caches,
        text_embs=text_embs,
        task_deltas=task_deltas,
        lora_rank=lora_rank,
        device=device,
        amp_dtype=amp_dtype,
        seed=config.SEED,
    )
    df_multitask.to_csv(config.RESULTS_PAPER_DIR / "summary_multitask_6tasks.csv", index=False)
    plot_multitask_6tasks(df_multitask, config.RESULTS_PAPER_DIR / "plot_multitask_6tasks.png")
    clear_memory()

    # Experiment 2: 6-Task Component Ablation Study
    df_ablation = run_ablation_6tasks(
        clip_model=clip_model,
        base_weights=base_weights,
        bundles=bundles,
        val_caches=val_caches,
        text_embs=text_embs,
        task_deltas=task_deltas,
        zs_val_accs=zs_val_accs,
        expert_test_accs=expert_test_accs,
        artifacts=artifacts,
        lora_rank=lora_rank,
        device=device,
        amp_dtype=amp_dtype,
    )
    df_ablation.to_csv(config.RESULTS_PAPER_DIR / "summary_ablation_6tasks.csv", index=False)
    plot_ablation_6tasks(df_ablation, config.RESULTS_PAPER_DIR / "plot_ablation_6tasks.png")
    clear_memory()

    # Experiment 3: Multi-Order Continual Merging (3 Task Orders)
    df_continual = run_continual_multiorder(
        clip_model=clip_model,
        base_weights=base_weights,
        bundles=bundles,
        val_caches=val_caches,
        text_embs=text_embs,
        task_deltas=task_deltas,
        zs_val_accs=zs_val_accs,
        artifacts=artifacts,
        lora_rank=lora_rank,
        device=device,
        amp_dtype=amp_dtype,
        seed=config.SEED,
    )
    df_continual.to_csv(config.RESULTS_PAPER_DIR / "summary_continual_multiorder.csv", index=False)
    plot_continual_multiorder(df_continual, config.RESULTS_PAPER_DIR / "plot_continual_multiorder.png")
    clear_memory()

    # Experiment 4A: 6-Task Lambda Sensitivity Analysis
    df_lambda = run_lambda_sensitivity_6tasks(
        clip_model=clip_model,
        base_weights=base_weights,
        bundles=bundles,
        text_embs=text_embs,
        expert_test_accs=expert_test_accs,
        artifacts=artifacts,
        device=device,
        amp_dtype=amp_dtype,
    )
    df_lambda.to_csv(config.RESULTS_PAPER_DIR / "lambda_sensitivity_6tasks.csv", index=False)
    plot_lambda_sensitivity_6tasks(
        df_lambda, config.RESULTS_PAPER_DIR / "plot_lambda_sensitivity_6tasks.png"
    )
    clear_memory()

    # Experiment 4B: 6-Task Layer-Wise Interference Diagnostics
    df_interference = run_interference_diagnostics_6tasks(
        task_deltas=task_deltas,
        zs_val_accs=zs_val_accs,
        lora_rank=lora_rank,
        device=device,
    )
    df_interference.to_csv(config.RESULTS_PAPER_DIR / "interference_stats_6tasks.csv", index=False)
    plot_interference_6tasks(
        df_interference, config.RESULTS_PAPER_DIR / "plot_interference_6tasks.png"
    )

    # Release all resources
    apply_deltas_to_vision_model(clip_model.vision_model, base_weights, None)
    del clip_model, base_weights, text_embs, bundles, val_caches, task_deltas, artifacts
    clear_memory()

    # Verify no NaNs across any generated DataFrame
    for name, df_check in (
        ("summary_multitask_6tasks", df_multitask),
        ("summary_ablation_6tasks", df_ablation),
        ("summary_continual_multiorder", df_continual),
        ("lambda_sensitivity_6tasks", df_lambda),
        ("interference_stats_6tasks", df_interference),
    ):
        if df_check.isna().any().any():
            raise RuntimeError(f"NaN detected in {name}!")

    print("\n" + "=" * 84)
    print("SUMMARY 1: 6-TASK MULTI-TASK MERGING (FULL OFFICIAL TEST SETS, %)")
    print("=" * 84)
    print(df_multitask.to_string(index=False))

    print("\n" + "=" * 84)
    print("SUMMARY 2: 6-TASK COMPONENT ABLATION STUDY (%)")
    print("=" * 84)
    print(df_ablation.to_string(index=False))

    print("\n" + "=" * 84)
    print("SUMMARY 3: MULTI-ORDER CONTINUAL MERGING (3 ORDERS, MEAN +/- STD %)")
    print("=" * 84)
    print(df_continual.to_string(index=False))

    print("\n" + "=" * 84)
    print("SUMMARY 4A: 6-TASK LAMBDA SENSITIVITY ANALYSIS (AVERAGE FULL-TEST ACCURACY %)")
    print("=" * 84)
    print(df_lambda.pivot(index="Method", columns="Lambda", values="Average Accuracy (%)").to_string())

    print("\n" + "=" * 84)
    print("SUMMARY 4B: 6-TASK LAYER-WISE INTERFERENCE STATS (15 TASK PAIRS)")
    print("=" * 84)
    print(df_interference.to_string(index=False))
    print(
        f"\nMean |CosSim| Before: {df_interference['abs_cos_sim_before'].mean():.6f} -> "
        f"After OSR: {df_interference['abs_cos_sim_after'].mean():.6f}"
    )
    print(
        f"Mean Subspace Overlap (U) Before: {df_interference['subspace_overlap_u_before'].mean():.6f} -> "
        f"After OSR: {df_interference['subspace_overlap_u_after'].mean():.6f}"
    )
    print(
        f"Mean Sign Conflict Before: {df_interference['sign_conflict_pct_before'].mean():.2f}% -> "
        f"After OSR: {df_interference['sign_conflict_pct_after'].mean():.2f}%"
    )
    elapsed = (time.perf_counter() - t0) / 60.0
    print(f"\nAll 6-task CSVs and 300-DPI plots saved to: {config.RESULTS_PAPER_DIR}")
    print(f"Completed 6-task conference pipeline in {elapsed:.2f} minutes.")


if __name__ == "__main__":
    main()
