"""Evaluation, hyperparameter validation tuning, continual merging, interference diagnostics, and plotting."""

from __future__ import annotations

import argparse
import gc
from itertools import combinations
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import config

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from transformers import CLIPModel, CLIPProcessor

from datasets_utils import (
    TaskDataBundle,
    compute_text_embeddings,
    load_clip_model,
    load_clip_processor,
    load_task_data,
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
from train_loras import evaluate_loader


def _evaluate_tasks(
    clip_model: CLIPModel,
    base_weights: Dict[str, torch.Tensor],
    deltas: Optional[TaskDeltas],
    eval_sources: Dict[str, object],
    text_embs: Dict[str, torch.Tensor],
    task_names: Sequence[str],
    split: str,
    device: str,
    amp_dtype: torch.dtype,
) -> Dict[str, float]:
    """Apply deltas once and evaluate accuracy (in [0, 1]) on split ('val' or 'test') for task_names."""
    apply_deltas_to_vision_model(clip_model.vision_model, base_weights, deltas)
    accs: Dict[str, float] = {}
    for task_name in task_names:
        src = eval_sources[task_name]
        if isinstance(src, TaskDataBundle):
            loader = src.val_loader if split == "val" else src.test_loader
        else:
            loader = src
        acc = evaluate_loader(
            vision_model=clip_model.vision_model,
            visual_projection=clip_model.visual_projection,
            logit_scale=clip_model.logit_scale,
            text_emb=text_embs[task_name],
            loader=loader,
            device=device,
            amp_dtype=amp_dtype,
        )
        accs[task_name] = acc
    return accs


def _tune_lambda_on_validation(
    method_label: str,
    lambdas: Sequence[float],
    build_deltas_fn: Callable[[float], TaskDeltas],
    clip_model: CLIPModel,
    base_weights: Dict[str, torch.Tensor],
    eval_sources: Dict[str, object],
    text_embs: Dict[str, torch.Tensor],
    task_names: Sequence[str],
    device: str,
    amp_dtype: torch.dtype,
    verbose: bool = True,
) -> Tuple[float, TaskDeltas, float]:
    """Sweep lambda values on validation split and return (best_lambda, best_deltas, best_val_avg)."""
    best_lam = float(lambdas[0])
    best_val_avg = -1.0
    best_deltas: Optional[TaskDeltas] = None

    for lam in lambdas:
        deltas = build_deltas_fn(float(lam))
        val_accs = _evaluate_tasks(
            clip_model=clip_model,
            base_weights=base_weights,
            deltas=deltas,
            eval_sources=eval_sources,
            text_embs=text_embs,
            task_names=task_names,
            split="val",
            device=device,
            amp_dtype=amp_dtype,
        )
        val_avg = float(np.mean([val_accs[t] for t in task_names]))
        if verbose:
            print(f"  [Val Tuning | {method_label}] lambda={lam:.2f} -> val_avg={val_avg * 100:.2f}%")
        if val_avg > best_val_avg:
            best_val_avg = val_avg
            best_lam = float(lam)
            best_deltas = deltas

    assert best_deltas is not None
    return best_lam, best_deltas, best_val_avg


def _build_metric_row(
    label_col: str,
    label_val: str,
    accs: Dict[str, float],
    expert_test_accs: Dict[str, float],
    tasks: Sequence[str],
    extra_fields: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Format a standardized per-task + average + normalized accuracy summary row."""
    row: Dict[str, object] = {label_col: label_val}
    if extra_fields:
        row.update(extra_fields)
    for t in tasks:
        row[config.TASK_DISPLAY_NAMES[t]] = round(accs[t] * 100.0, 2)
    avg_acc = float(np.mean([accs[t] for t in tasks])) * 100.0
    norm_acc = float(np.mean([accs[t] / max(expert_test_accs[t], 1e-8) for t in tasks])) * 100.0
    row["Average Accuracy (%)"] = round(avg_acc, 2)
    row["Normalized Accuracy (%)"] = round(norm_acc, 2)
    return row


def run_multitask_experiment(
    clip_model: CLIPModel,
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
    """Run all 7 multi-task setups (including DARE-TIES) and build summary_multitask.csv."""
    tasks = config.TASKS
    print("\n=== Experiment 1: Multi-Task Model Merging ===")

    # 1. Zero-Shot Base CLIP (evaluated on both val and test)
    zs_val_accs = _evaluate_tasks(
        clip_model, base_weights, None, val_caches, text_embs, tasks, "val", device, amp_dtype
    )
    zs_test_accs = _evaluate_tasks(
        clip_model, base_weights, None, bundles, text_embs, tasks, "test", device, amp_dtype
    )

    headroom_weights = compute_headroom_weights(
        [zs_val_accs[t] for t in tasks], beta=config.OSR_HEADROOM_BETA
    )
    print("Headroom weights (from zero-shot val):")
    for t, w in zip(tasks, headroom_weights):
        print(
            f"  {config.TASK_DISPLAY_NAMES[t]:<15} zs_val={zs_val_accs[t] * 100:5.2f}% -> weight={w:.4f}"
        )

    # 2. Single-Task LoRA Experts (upper bound)
    expert_test_accs: Dict[str, float] = {}
    for t in tasks:
        res = _evaluate_tasks(
            clip_model, base_weights, task_deltas[t], bundles, text_embs, [t], "test", device, amp_dtype
        )
        expert_test_accs[t] = res[t]

    ordered_deltas = [task_deltas[t] for t in tasks]
    ordered_zs_val = [zs_val_accs[t] for t in tasks]

    # 3. Simple Averaging
    simple_deltas = simple_average_merge(ordered_deltas)
    simple_test_accs = _evaluate_tasks(
        clip_model, base_weights, simple_deltas, bundles, text_embs, tasks, "test", device, amp_dtype
    )

    # 4. Task Arithmetic (tune lambda in [0.3, 0.5, 0.7, 1.0] on validation)
    ta_unscaled = task_arithmetic_merge(ordered_deltas, scaling=1.0)
    ta_lam, ta_deltas, _ = _tune_lambda_on_validation(
        method_label="Task Arithmetic",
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

    # 5. TIES-Merging (top-20% trim, sign election, disjoint mean, lambda tuned on validation)
    ties_unscaled = ties_merge(
        ordered_deltas, topk_percent=config.TIES_TOPK_PERCENT, scaling=1.0
    )
    ties_lam, ties_deltas, _ = _tune_lambda_on_validation(
        method_label="TIES-Merging",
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

    # 6. DARE-TIES (random drop p=0.5, rescale 1/(1-p), TIES election/disjoint mean, val lambda)
    dare_ties_unscaled = dare_ties_merge(
        ordered_deltas, drop_rate=config.DARE_DROP_RATE, scaling=1.0, seed=seed
    )
    dare_lam, dare_deltas, _ = _tune_lambda_on_validation(
        method_label="DARE-TIES",
        lambdas=config.DARE_TIES_LAMBDAS,
        build_deltas_fn=lambda lam: {k: lam * v for k, v in dare_ties_unscaled.items()},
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

    # 7. Proposed Method: OSR-Merge (precompute unscaled orthogonalized sum once, sweep lambda)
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
        method_label="OSR-Merge",
        lambdas=config.OSR_LAMBDAS,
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
    df = pd.DataFrame(rows)

    artifacts = {
        "headroom_weights": headroom_weights,
        "unscaled_bases": {
            "Task Arithmetic": ta_unscaled,
            "TIES-Merging": ties_unscaled,
            "DARE-TIES": dare_ties_unscaled,
            "OSR-Merge (Proposed)": osr_unscaled,
        },
        "precomputed_test": {
            ("Task Arithmetic", round(ta_lam, 4)): ta_test_accs,
            ("TIES-Merging", round(ties_lam, 4)): ties_test_accs,
            ("DARE-TIES", round(dare_lam, 4)): dare_test_accs,
            ("OSR-Merge (Proposed)", round(osr_lam, 4)): osr_test_accs,
        },
        "ta_lam": ta_lam,
        "ta_test_accs": ta_test_accs,
        "osr_lam": osr_lam,
        "osr_test_accs": osr_test_accs,
    }
    return df, zs_val_accs, expert_test_accs, artifacts


def run_continual_experiment(
    clip_model: CLIPModel,
    base_weights: Dict[str, torch.Tensor],
    bundles: Dict[str, TaskDataBundle],
    val_caches: Dict[str, List[Tuple[torch.Tensor, torch.Tensor]]],
    text_embs: Dict[str, torch.Tensor],
    task_deltas: Dict[str, TaskDeltas],
    zs_val_accs: Dict[str, float],
    lora_rank: int,
    device: str,
    amp_dtype: torch.dtype,
) -> pd.DataFrame:
    """Sequential merging 1 -> 2 -> 3 -> 4 comparing Simple Averaging, TIES, and OSR-Merge."""
    print("\n=== Experiment 2: Continual (Sequential) Merging ===")
    tasks = config.TASKS
    methods = ["Simple Averaging", "TIES-Merging", "OSR-Merge (Proposed)"]

    # Track per-method accuracy history matrix a[method][step][task] for Forgetting calculation
    acc_history: Dict[str, List[Dict[str, float]]] = {m: [] for m in methods}
    osr_continual = OSRContinualMerger(
        rank=lora_rank,
        headroom_beta=config.OSR_HEADROOM_BETA,
        ortho_v=config.OSR_ORTHO_V,
        svd_device=device,
    )
    rows: List[Dict[str, object]] = []

    for step_idx in range(1, len(tasks) + 1):
        seen_tasks = tasks[:step_idx]
        added_task = tasks[step_idx - 1]
        added_disp = config.TASK_DISPLAY_NAMES[added_task]
        seen_deltas = [task_deltas[t] for t in seen_tasks]

        # Incrementally update stateful OSRContinualMerger with ONLY the newly arriving task
        osr_continual.add_task(task_deltas[added_task], zs_val_accs[added_task])

        # 1) Simple Averaging
        avg_deltas = simple_average_merge(seen_deltas)
        avg_test = _evaluate_tasks(
            clip_model, base_weights, avg_deltas, bundles, text_embs, seen_tasks, "test", device, amp_dtype
        )

        # 2) TIES-Merging (compute unscaled disjoint mean once per step, then sweep lambda)
        ties_unscaled = ties_merge(
            seen_deltas, topk_percent=config.TIES_TOPK_PERCENT, scaling=1.0
        )
        ties_lam, ties_deltas, _ = _tune_lambda_on_validation(
            method_label=f"Continual TIES Step {step_idx}",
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

        # 3) OSR-Merge (stateful sequential Gram-Schmidt + headroom weighting)
        osr_lam, osr_deltas, _ = _tune_lambda_on_validation(
            method_label=f"Continual OSR Step {step_idx}",
            lambdas=config.OSR_LAMBDAS,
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
            "Simple Averaging": (avg_test, "-"),
            "TIES-Merging": (ties_test, f"{ties_lam:.2f}"),
            "OSR-Merge (Proposed)": (osr_test, f"{osr_lam:.2f}"),
        }

        for m_name in methods:
            test_accs, lam_str = step_results[m_name]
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
                    forgetting = max(0.0, peak_prev - test_accs[prev_task]) * 100.0
                    forgetting_vals.append(forgetting)
                avg_forgetting = float(np.mean(forgetting_vals))

            row: Dict[str, object] = {
                "Step": step_idx,
                "Task Added": added_disp,
                "Method": m_name,
            }
            for t in tasks:
                disp = config.TASK_DISPLAY_NAMES[t]
                row[disp] = round(test_accs[t] * 100.0, 2) if t in test_accs else np.nan
            row["Average Accuracy (%)"] = round(avg_acc, 2)
            row["Average Forgetting (%)"] = round(avg_forgetting, 2)
            row["Best Lambda"] = lam_str
            rows.append(row)

    return pd.DataFrame(rows)


def run_interference_diagnostics(
    task_deltas: Dict[str, TaskDeltas],
    zs_val_accs: Dict[str, float],
    lora_rank: int,
    device: str,
) -> pd.DataFrame:
    """Compute layer-wise pairwise cosine similarity and sign conflict (%) before vs after OSR."""
    print("\n=== Experiment 3: Layer-Wise Interference Diagnostics ===")
    tasks = config.TASKS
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


def run_ablation_experiment(
    clip_model: CLIPModel,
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
    """Run controlled ablation comparing Baseline, Headroom-Only, Orthogonal-Only, and Full OSR."""
    print("\n=== Experiment 4: OSR-Merge Component Ablation Study ===")
    tasks = config.TASKS
    ordered_deltas = [task_deltas[t] for t in tasks]
    ordered_zs_val = [zs_val_accs[t] for t in tasks]
    headroom_weights: List[float] = artifacts["headroom_weights"]  # type: ignore[assignment]

    # 1. Task Arithmetic (Baseline) - reuse validated run
    ta_lam = float(artifacts["ta_lam"])  # type: ignore[arg-type]
    ta_test_accs: Dict[str, float] = artifacts["ta_test_accs"]  # type: ignore[assignment]

    # 2. Headroom-Only (headroom weighting without orthogonal SVD projection)
    hr_only_unscaled = weighted_sum_merge(ordered_deltas, headroom_weights, scaling=1.0)
    hr_lam, hr_deltas, _ = _tune_lambda_on_validation(
        method_label="Ablation: Headroom-Only",
        lambdas=config.OSR_LAMBDAS,
        build_deltas_fn=lambda lam: {k: lam * v for k, v in hr_only_unscaled.items()},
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

    # 3. Orthogonal-Only (SVD orthogonal subspace projection with uniform 1/T weights)
    ortho_only_unscaled, _ = osr_merge(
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
        method_label="Ablation: Orthogonal-Only",
        lambdas=config.OSR_LAMBDAS,
        build_deltas_fn=lambda lam: {k: lam * v for k, v in ortho_only_unscaled.items()},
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

    # 4. Full OSR-Merge - reuse validated run
    osr_lam = float(artifacts["osr_lam"])  # type: ignore[arg-type]
    osr_test_accs: Dict[str, float] = artifacts["osr_test_accs"]  # type: ignore[assignment]

    ablation_specs = [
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
        for variant, use_ortho, use_hr, accs, lam in ablation_specs
    ]
    return pd.DataFrame(rows)


def run_lambda_sensitivity_experiment(
    clip_model: CLIPModel,
    base_weights: Dict[str, torch.Tensor],
    bundles: Dict[str, TaskDataBundle],
    text_embs: Dict[str, torch.Tensor],
    expert_test_accs: Dict[str, float],
    artifacts: Dict[str, object],
    device: str,
    amp_dtype: torch.dtype,
) -> pd.DataFrame:
    """Evaluate test accuracy across lambda grid for TA, TIES, DARE-TIES, and OSR-Merge."""
    print("\n=== Experiment 5: Lambda Sensitivity Analysis ===")
    tasks = config.TASKS
    unscaled_bases: Dict[str, TaskDeltas] = artifacts["unscaled_bases"]  # type: ignore[assignment]
    precomputed_test: Dict[Tuple[str, float], Dict[str, float]] = artifacts["precomputed_test"]  # type: ignore[assignment]
    methods = ["Task Arithmetic", "TIES-Merging", "DARE-TIES", "OSR-Merge (Proposed)"]

    rows: List[Dict[str, object]] = []
    for method in methods:
        base_delta = unscaled_bases[method]
        for lam in config.LAMBDA_SENSITIVITY_GRID:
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


def _configure_plot_style() -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "font.family": "DejaVu Sans",
        }
    )


def plot_multitask_comparison(df: pd.DataFrame, output_path: Path) -> None:
    """Create 300-DPI grouped bar chart of test accuracies across datasets and methods."""
    _configure_plot_style()
    categories = [config.TASK_DISPLAY_NAMES[t] for t in config.TASKS] + ["Average Accuracy (%)"]
    category_labels = [config.TASK_DISPLAY_NAMES[t] for t in config.TASKS] + ["Average"]

    methods = df["Method"].tolist()
    palette = ["#7f8c8d", "#2c3e50", "#3498db", "#e67e22", "#9b59b6", "#e74c3c", "#16a085"]

    fig, ax = plt.subplots(figsize=(13.6, 5.8))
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
            linewidth=0.6,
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
                fontsize=6.2,
                rotation=90,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(category_labels, fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Test Accuracy (%)", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.set_title(
        "Multi-Task LoRA Model Merging on CLIP ViT-B/32 (Zero-Head Architecture)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=4,
        frameon=True,
        fontsize=9.2,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_continual_merging(df: pd.DataFrame, output_path: Path) -> None:
    """Create 300-DPI line charts of Average Accuracy and Average Forgetting across steps 1->4."""
    _configure_plot_style()
    methods = ["Simple Averaging", "TIES-Merging", "OSR-Merge (Proposed)"]
    styles = {
        "Simple Averaging": {"color": "#3498db", "marker": "o", "linestyle": "--"},
        "TIES-Merging": {"color": "#9b59b6", "marker": "s", "linestyle": "-."},
        "OSR-Merge (Proposed)": {"color": "#16a085", "marker": "D", "linestyle": "-"},
    }

    steps = sorted(df["Step"].unique().tolist())
    step_labels = [
        f"Step {s}\n(+{df[df['Step'] == s]['Task Added'].iloc[0]})" for s in steps
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    for method in methods:
        sub = df[df["Method"] == method].sort_values("Step")
        st = styles[method]
        ax1.plot(
            sub["Step"],
            sub["Average Accuracy (%)"],
            label=method,
            linewidth=2.3,
            markersize=7,
            **st,
        )
        ax2.plot(
            sub["Step"],
            sub["Average Forgetting (%)"],
            label=method,
            linewidth=2.3,
            markersize=7,
            **st,
        )

    ax1.set_title("Continual Average Accuracy (Higher is Better)", fontsize=11.5, fontweight="bold")
    ax1.set_xticks(steps)
    ax1.set_xticklabels(step_labels, fontsize=9)
    ax1.set_ylabel("Average Test Accuracy (%)", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0, 105)
    ax1.legend(loc="lower left", fontsize=9, frameon=True)

    ax2.set_title("Continual Average Forgetting (Lower is Better)", fontsize=11.5, fontweight="bold")
    ax2.set_xticks(steps)
    ax2.set_xticklabels(step_labels, fontsize=9)
    ax2.set_ylabel("Average Forgetting (%)", fontsize=10.5, fontweight="bold")
    max_f = max(float(df["Average Forgetting (%)"].max()), 5.0)
    ax2.set_ylim(-0.5, max_f * 1.2)
    ax2.legend(loc="upper left", fontsize=9, frameon=True)

    fig.suptitle(
        "Continual (Sequential) LoRA Model Merging Without Data Replay",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_layerwise_interference(df: pd.DataFrame, output_path: Path) -> None:
    """Create 300-DPI layer-wise Cosine Similarity & Sign Conflict Ratio (%) plot."""
    _configure_plot_style()
    layers = df["Layer"].tolist()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.8))

    # Left panel: Pairwise |Cosine Similarity| before vs after OSR
    ax1.plot(
        layers,
        df["abs_cos_sim_before"],
        label="Before OSR (Raw LoRA Deltas)",
        color="#e74c3c",
        marker="o",
        linewidth=2.2,
    )
    ax1.plot(
        layers,
        df["abs_cos_sim_after"],
        label="After OSR (Orthogonalized Subspaces)",
        color="#16a085",
        marker="D",
        linewidth=2.2,
    )
    ax1.set_title("Layer-Wise Pairwise |Cosine Similarity|", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("ViT Transformer Layer Index", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Mean |Cosine Similarity|", fontsize=10.5, fontweight="bold")
    ax1.set_xticks(layers)
    ax1.legend(loc="best", fontsize=9, frameon=True)

    # Right panel: Pairwise Sign Conflict Ratio (%) before vs after OSR
    ax2.plot(
        layers,
        df["sign_conflict_pct_before"],
        label="Before OSR (Raw LoRA Deltas)",
        color="#e74c3c",
        marker="o",
        linewidth=2.2,
    )
    ax2.plot(
        layers,
        df["sign_conflict_pct_after"],
        label="After OSR (Orthogonalized Subspaces)",
        color="#16a085",
        marker="D",
        linewidth=2.2,
    )
    ax2.axhline(50.0, color="#7f8c8d", linestyle=":", linewidth=1.2, label="50% Orthogonal Baseline")
    ax2.set_title("Layer-Wise Pairwise Sign Conflict Ratio (%)", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("ViT Transformer Layer Index", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Sign Conflict Ratio (%)", fontsize=10.5, fontweight="bold")
    ax2.set_xticks(layers)
    ax2.legend(loc="best", fontsize=9, frameon=True)

    fig.suptitle(
        "Cross-Task LoRA Delta Interference Across CLIP ViT-B/32 Vision Layers",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_ablation(df: pd.DataFrame, output_path: Path) -> None:
    """Create 300-DPI 2-panel ablation chart across per-task and overall average accuracy."""
    _configure_plot_style()
    task_cols = [config.TASK_DISPLAY_NAMES[t] for t in config.TASKS]
    variants = df["Variant"].tolist()
    palette = ["#e67e22", "#3498db", "#9b59b6", "#16a085"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.0), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left panel: Per-task test accuracy grouped bars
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
                fontsize=7.0,
                rotation=90,
            )

    min_task_val = float(df[task_cols].min().min())
    ax1.set_ylim(max(0.0, min_task_val - 6.0), 101.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(task_cols, fontsize=10, fontweight="bold")
    ax1.set_ylabel("Test Accuracy (%)", fontsize=10.5, fontweight="bold")
    ax1.set_title("Per-Dataset Test Accuracy by Component", fontsize=11.5, fontweight="bold")
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=2,
        fontsize=8.5,
        frameon=True,
    )

    # Right panel: Average and Normalized Accuracy comparison
    x2 = np.arange(len(variants))
    avg_vals = df["Average Accuracy (%)"].astype(float).tolist()
    norm_vals = df["Normalized Accuracy (%)"].astype(float).tolist()
    w2 = 0.36
    bars_avg = ax2.bar(x2 - w2 / 2.0, avg_vals, width=w2, label="Average Accuracy (%)", color="#2c3e50", edgecolor="white")
    bars_norm = ax2.bar(x2 + w2 / 2.0, norm_vals, width=w2, label="Normalized Accuracy (%)", color="#16a085", edgecolor="white")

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
                fontsize=7.5,
                fontweight="bold",
            )

    min_summary_val = min(min(avg_vals), min(norm_vals))
    ax2.set_ylim(max(0.0, min_summary_val - 4.0), 101.5)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(
        [v.replace(" (", "\n(") for v in variants],
        fontsize=8.5,
        fontweight="bold",
    )
    ax2.set_ylabel("Score (%)", fontsize=10.5, fontweight="bold")
    ax2.set_title("Overall Average & Normalized Accuracy", fontsize=11.5, fontweight="bold")
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=2,
        fontsize=8.5,
        frameon=True,
    )

    fig.suptitle(
        "Ablation Study: Contribution of Orthogonal Subspace Projection & Headroom Weighting",
        fontsize=12.8,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_lambda_sensitivity(df: pd.DataFrame, output_path: Path) -> None:
    """Create 300-DPI line plot of Average Test Accuracy across lambda scaling values."""
    _configure_plot_style()
    methods = ["Task Arithmetic", "TIES-Merging", "DARE-TIES", "OSR-Merge (Proposed)"]
    styles = {
        "Task Arithmetic": {"color": "#e67e22", "marker": "o", "linestyle": "--"},
        "TIES-Merging": {"color": "#9b59b6", "marker": "s", "linestyle": "-."},
        "DARE-TIES": {"color": "#e74c3c", "marker": "^", "linestyle": ":"},
        "OSR-Merge (Proposed)": {"color": "#16a085", "marker": "D", "linestyle": "-"},
    }

    lambdas = sorted(df["Lambda"].unique().tolist())
    fig, ax = plt.subplots(figsize=(9.5, 5.2))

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
        # Annotate peak point for each method
        peak_row = sub.loc[sub["Average Accuracy (%)"].idxmax()]
        ax.annotate(
            f"{peak_row['Average Accuracy (%)']:.2f}%",
            xy=(float(peak_row["Lambda"]), float(peak_row["Average Accuracy (%)"])),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=8.2,
            fontweight="bold",
            color=st["color"],
        )

    ax.set_xticks(lambdas)
    ax.set_xticklabels([f"{l:.1f}" for l in lambdas], fontsize=10)
    ax.set_xlabel("Merging Scaling Factor (λ)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Average Test Accuracy (%)", fontsize=11, fontweight="bold")
    min_acc = float(df["Average Accuracy (%)"].min())
    max_acc = float(df["Average Accuracy (%)"].max())
    ax.set_ylim(max(0.0, min_acc - 6.0), min(102.0, max_acc + 4.5))
    ax.set_title(
        "Lambda Sensitivity Analysis Across Multi-Task LoRA Merging Methods",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.legend(loc="best", fontsize=9.8, frameon=True)
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def evaluate_and_plot_all(
    full: bool = False,
    seed: int = config.SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run all merging evaluations, diagnostics, CSV exports, and 300-DPI plot exports."""
    config.ensure_dirs()
    config.set_seed(seed)
    device = config.DEVICE
    if device == "cuda":
        torch.set_float32_matmul_precision("high")
    # Evaluate merged dense weights in fp32 so small LoRA deltas are not quantized by bf16/fp16 mantissa
    amp_dtype = torch.float32

    processor = load_clip_processor(config.MODEL_NAME, config.CACHE_DIR)
    clip_model = load_clip_model(config.MODEL_NAME, config.CACHE_DIR)
    for param in clip_model.parameters():
        param.requires_grad = False
    clip_model.to(device)
    clip_model.eval()

    # Load all datasets (without train loaders) and precompute frozen normalized text embeddings
    bundles: Dict[str, TaskDataBundle] = {}
    val_caches: Dict[str, List[Tuple[torch.Tensor, torch.Tensor]]] = {}
    text_embs: Dict[str, torch.Tensor] = {}
    for task_name in config.TASKS:
        bundle = load_task_data(
            task_name=task_name,
            processor=processor,
            full=full,
            seed=seed,
            include_train=False,
            persistent_workers=True,
        )
        bundles[task_name] = bundle
        # Materialize 500-sample validation batches once so lambda sweeps avoid Windows worker respawn
        val_caches[task_name] = [(imgs, lbls) for imgs, lbls in bundle.val_loader]
        text_embs[task_name] = compute_text_embeddings(
            clip_model=clip_model,
            processor=processor,
            prompts=bundle.prompts,
            device=device,
        )

    # Extract trained vision LoRA delta weights Delta W = (alpha/r) * B @ A
    task_deltas: Dict[str, TaskDeltas] = {}
    lora_rank = config.LORA_R
    for task_name in config.TASKS:
        ckpt_dir = config.CHECKPOINT_DIR / task_name
        deltas, r = extract_lora_deltas_from_checkpoint(ckpt_dir)
        task_deltas[task_name] = deltas
        lora_rank = r

    target_layer_names = list(task_deltas[config.TASKS[0]].keys())
    base_weights = get_base_target_weights(clip_model.vision_model, target_layer_names)

    # Experiment 1: Multi-Task Merging
    df_multitask, zs_val_accs, expert_test_accs, artifacts = run_multitask_experiment(
        clip_model=clip_model,
        base_weights=base_weights,
        bundles=bundles,
        val_caches=val_caches,
        text_embs=text_embs,
        task_deltas=task_deltas,
        lora_rank=lora_rank,
        device=device,
        amp_dtype=amp_dtype,
        seed=seed,
    )
    multitask_csv = config.RESULTS_DIR / "summary_multitask.csv"
    df_multitask.to_csv(multitask_csv, index=False)

    # Experiment 2: Continual (Sequential) Merging
    df_continual = run_continual_experiment(
        clip_model=clip_model,
        base_weights=base_weights,
        bundles=bundles,
        val_caches=val_caches,
        text_embs=text_embs,
        task_deltas=task_deltas,
        zs_val_accs=zs_val_accs,
        lora_rank=lora_rank,
        device=device,
        amp_dtype=amp_dtype,
    )
    continual_csv = config.RESULTS_DIR / "summary_continual.csv"
    df_continual.to_csv(continual_csv, index=False)

    # Experiment 3: Interference Diagnostics
    df_interference = run_interference_diagnostics(
        task_deltas=task_deltas,
        zs_val_accs=zs_val_accs,
        lora_rank=lora_rank,
        device=device,
    )
    interference_csv = config.RESULTS_DIR / "interference_stats.csv"
    df_interference.to_csv(interference_csv, index=False)

    # Experiment 4: Component Ablation Study
    df_ablation = run_ablation_experiment(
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
    ablation_csv = config.RESULTS_DIR / "summary_ablation.csv"
    df_ablation.to_csv(ablation_csv, index=False)

    # Experiment 5: Lambda Sensitivity Analysis
    df_lambda = run_lambda_sensitivity_experiment(
        clip_model=clip_model,
        base_weights=base_weights,
        bundles=bundles,
        text_embs=text_embs,
        expert_test_accs=expert_test_accs,
        artifacts=artifacts,
        device=device,
        amp_dtype=amp_dtype,
    )
    lambda_csv = config.RESULTS_DIR / "lambda_sensitivity.csv"
    df_lambda.to_csv(lambda_csv, index=False)

    # Generate 300-DPI Plots
    plot_multitask_comparison(df_multitask, config.RESULTS_DIR / "plot_multitask_comparison.png")
    plot_continual_merging(df_continual, config.RESULTS_DIR / "plot_continual_merging.png")
    plot_layerwise_interference(df_interference, config.RESULTS_DIR / "plot_layerwise_interference.png")
    plot_ablation(df_ablation, config.RESULTS_DIR / "plot_ablation.png")
    plot_lambda_sensitivity(df_lambda, config.RESULTS_DIR / "plot_lambda_sensitivity.png")

    # Clean up GPU & CPU memory
    apply_deltas_to_vision_model(clip_model.vision_model, base_weights, None)
    del clip_model, base_weights, text_embs, bundles, val_caches, task_deltas, artifacts
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("\n" + "=" * 80)
    print("SUMMARY: MULTI-TASK MODEL MERGING (TEST ACCURACY %)")
    print("=" * 80)
    print(df_multitask.to_string(index=False))

    print("\n" + "=" * 80)
    print("SUMMARY: OSR-MERGE COMPONENT ABLATION STUDY (TEST ACCURACY %)")
    print("=" * 80)
    print(df_ablation.to_string(index=False))

    print("\n" + "=" * 80)
    print("SUMMARY: LAMBDA SENSITIVITY ANALYSIS (AVERAGE TEST ACCURACY %)")
    print("=" * 80)
    pivot_lam = df_lambda.pivot(index="Method", columns="Lambda", values="Average Accuracy (%)")
    print(pivot_lam.to_string())

    print("\n" + "=" * 80)
    print("SUMMARY: CONTINUAL (SEQUENTIAL) MERGING (1 -> 2 -> 3 -> 4)")
    print("=" * 80)
    print(df_continual.to_string(index=False))

    print("\n" + "=" * 80)
    print("SUMMARY: LAYER-WISE INTERFERENCE STATS (MEAN ACROSS 12 ViT LAYERS)")
    print("=" * 80)
    print(df_interference.to_string(index=False))
    print(
        f"\nMean |CosSim| Before: {df_interference['abs_cos_sim_before'].mean():.6f} -> "
        f"After OSR: {df_interference['abs_cos_sim_after'].mean():.6f}"
    )
    print(
        f"Mean Sign Conflict Before: {df_interference['sign_conflict_pct_before'].mean():.2f}% -> "
        f"After OSR: {df_interference['sign_conflict_pct_after'].mean():.2f}%"
    )
    print(f"\nAll CSVs and 300-DPI plots saved to: {config.RESULTS_DIR}")

    return df_multitask, df_continual, df_interference, df_ablation, df_lambda


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate merged LoRAs and generate plots.")
    parser.add_argument("--full", action="store_true", help="Use full dataset splits.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_and_plot_all(full=args.full)
