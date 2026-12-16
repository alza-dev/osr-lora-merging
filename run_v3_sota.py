"""Benchmark 2025-2026 SOTA model merging methods on independent-init 6-task LoRA adapters.

Evaluates on ``checkpoints_seed/`` (cifar10, svhn, fashion_mnist, oxford_pet, mnist, cifar100)
using the exact float32 full-official-test protocol of ``run_v2.py`` (69,701 test images),
without modifying any existing project files or checkpoints.

Usage:
    python run_v3_sota.py
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import config  # sets HF_HOME before transformers is imported

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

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

TASKS: Tuple[str, ...] = tuple(config.PAPER_TASKS)
CKPT_DIR: Path = config.PROJECT_ROOT / "checkpoints_seed"
V2_SEED_DIR: Path = config.PROJECT_ROOT / "results_v2_6tasks_seed"
OUT_DIR: Path = config.PROJECT_ROOT / "results_v3_sota_seed"

GAMMA_GRID: List[float] = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.4]
FEATCAL_LAMBDA_RATIOS: List[float] = [0.05, 0.2, 0.5, 1.0, 2.0]
FEATCAL_SAMPLES_PER_TASK: int = 256
FEATCAL_BATCH_SIZE: int = 32
WUDI_STEPS: int = 200
WUDI_LR: float = 1e-3
PROJ_NAMES: Tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "out_proj")


# --------------------------------------------------------------------------- merging algorithms
def iso_c_merge(
    deltas_list: Sequence[TaskDeltas],
    rank: int,
    device: str = "cpu",
) -> TaskDeltas:
    """Iso-C (Marczak et al., ICML 2025, arXiv:2502.04959).

    Flattens top k = min(rank * T, d) active singular values (S > 1e-6) of Delta_TA
    to their uniform mean s_bar and reconstructs s_bar * U[:, :k] @ Vh[:k, :].
    """
    num_tasks = len(deltas_list)
    layer_names = list(deltas_list[0].keys())
    merged: TaskDeltas = {}

    for name in layer_names:
        delta_ta = torch.zeros_like(deltas_list[0][name], device=device, dtype=torch.float32)
        for d in deltas_list:
            delta_ta.add_(d[name].to(device=device, dtype=torch.float32))

        u, s, vh = torch.linalg.svd(delta_ta, full_matrices=False)
        k_max = min(rank * num_tasks, int(s.numel()))
        k = int((s[:k_max] > 1e-6).sum().item())
        if k == 0:
            merged[name] = torch.zeros_like(deltas_list[0][name], dtype=torch.float32)
            continue

        s_bar = s[:k].mean()
        recon = s_bar * (u[:, :k] @ vh[:k, :])
        merged[name] = recon.detach().cpu().contiguous()

    return merged


def _polar_whiten(mat: torch.Tensor) -> torch.Tensor:
    """Return nearest orthonormal factor P @ Qh of mat = P @ Sigma @ Qh."""
    p, _, qh = torch.linalg.svd(mat, full_matrices=False)
    return p @ qh


def iso_cts_merge(
    deltas_list: Sequence[TaskDeltas],
    rank: int,
    common_frac: float = 0.8,
    device: str = "cpu",
) -> TaskDeltas:
    """Iso-CTS (Marczak et al., ICML 2025, arXiv:2502.04959).

    Splits top r_tot = min(rank * T, d) into k_c = int(0.8 * r_tot) common directions
    from Delta_TA and s = (r_tot - k_c) // T orthogonal-complement directions per task,
    polar-whitens U* and V*, and rescales by mean singular value s_bar.
    """
    num_tasks = len(deltas_list)
    layer_names = list(deltas_list[0].keys())
    merged: TaskDeltas = {}

    for name in layer_names:
        d_out, d_in = deltas_list[0][name].shape
        d_min = min(d_out, d_in)
        r_tot = min(rank * num_tasks, d_min)
        k_c = int(common_frac * r_tot)
        s_per_task = (r_tot - k_c) // num_tasks

        task_mats = [d[name].to(device=device, dtype=torch.float32) for d in deltas_list]
        delta_ta = torch.stack(task_mats, dim=0).sum(dim=0)

        u_ta, s_ta, vh_ta = torch.linalg.svd(delta_ta, full_matrices=False)
        u_c = u_ta[:, :k_c]
        s_c = s_ta[:k_c]
        v_c = vh_ta[:k_c, :].t()

        u_parts: List[torch.Tensor] = [u_c]
        v_parts: List[torch.Tensor] = [v_c]
        s_parts: List[torch.Tensor] = [s_c]

        if s_per_task > 0:
            for dt in task_mats:
                # Project onto orthogonal complement (I - U_c U_c^T) Delta_t
                proj_t = dt - u_c @ (u_c.t() @ dt)
                u_t, s_t, vh_t = torch.linalg.svd(proj_t, full_matrices=False)
                u_parts.append(u_t[:, :s_per_task])
                v_parts.append(vh_t[:s_per_task, :].t())
                s_parts.append(s_t[:s_per_task])

        u_star = torch.cat(u_parts, dim=1)
        v_star = torch.cat(v_parts, dim=1)
        s_star = torch.cat(s_parts, dim=0)

        u_white = _polar_whiten(u_star)
        v_white = _polar_whiten(v_star)
        s_bar = s_star.mean()
        recon = s_bar * (u_white @ v_white.t())
        merged[name] = recon.detach().cpu().contiguous()

    return merged


def wudi_merge(
    deltas_list: Sequence[TaskDeltas],
    device: str,
    steps: int = WUDI_STEPS,
    lr: float = WUDI_LR,
) -> Tuple[TaskDeltas, float, float]:
    """WUDI-Merging (ICML 2025, data-free per-layer optimization).

    Initializes Delta_M = sum_t Delta_t and runs ``steps`` Adam iterations with cosine LR decay
    minimizing sum_t || (Delta_M - Delta_t) @ Delta_t^T ||_F^2 / (||Delta_t||_F^2 + 1e-8).
    Returns (merged_deltas, mean_initial_loss, mean_final_loss).
    """
    layer_names = list(deltas_list[0].keys())
    merged: TaskDeltas = {}
    init_losses: List[float] = []
    final_losses: List[float] = []

    for name in layer_names:
        d_stack = torch.stack(
            [d[name].to(device=device, dtype=torch.float32) for d in deltas_list],
            dim=0,
        )  # (T, d_out, d_in)
        d_t = d_stack.transpose(-1, -2)
        denoms = (d_stack.pow(2).sum(dim=(-2, -1)) + 1e-8).detach()

        delta_m = d_stack.sum(dim=0).clone().detach().requires_grad_(True)
        optimizer = torch.optim.Adam([delta_m], lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)

        first_loss: Optional[float] = None
        last_loss = 0.0
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            diff = delta_m.unsqueeze(0) - d_stack
            proj_err = torch.bmm(diff, d_t)
            loss = (proj_err.pow(2).sum(dim=(-2, -1)) / denoms).sum()
            if first_loss is None:
                first_loss = float(loss.item())
            last_loss = float(loss.item())
            loss.backward()
            optimizer.step()
            scheduler.step()

        init_losses.append(first_loss if first_loss is not None else 0.0)
        final_losses.append(last_loss)
        merged[name] = delta_m.detach().cpu().contiguous()

    return merged, float(np.mean(init_losses)), float(np.mean(final_losses))


# --------------------------------------------------------------------------- FeatCal calibration
def _collect_unlabeled_calibration_embeddings(
    clip,
    processor,
    base_weights: Dict[str, torch.Tensor],
    tasks: Sequence[str],
    device: str,
    n_samples: int = FEATCAL_SAMPLES_PER_TASK,
    batch_size: int = FEATCAL_BATCH_SIZE,
    seed: int = config.SEED,
) -> Dict[str, torch.Tensor]:
    """Precompute initial pre-encoder hidden states H0[t] from unlabeled train images only."""
    apply_deltas_to_vision_model(clip.vision_model, base_weights, None)
    h0_by_task: Dict[str, torch.Tensor] = {}

    with torch.no_grad():
        for t in tasks:
            config.set_seed(seed)
            bundle = load_task_data(
                t,
                processor,
                full=False,
                seed=seed,
                batch_size=batch_size,
                num_workers=0,
                include_train=True,
                persistent_workers=False,
            )
            chunks: List[torch.Tensor] = []
            collected = 0
            for images, _labels in bundle.train_loader:  # labels ignored (unlabeled)
                if collected >= n_samples:
                    break
                take = min(images.shape[0], n_samples - collected)
                imgs = images[:take].to(device=device, dtype=torch.float32)
                hs = clip.vision_model.embeddings(imgs)
                hs = clip.vision_model.pre_layrnorm(hs)
                chunks.append(hs.cpu())
                collected += take
            if collected != n_samples:
                raise RuntimeError(f"Expected {n_samples} train images for {t}, got {collected}")
            h0_by_task[t] = torch.cat(chunks, dim=0).contiguous()
            del bundle

    return h0_by_task


def _set_block_attn_weights(
    block: nn.Module,
    layer_prefix: str,
    base_weights: Dict[str, torch.Tensor],
    deltas: Optional[TaskDeltas] = None,
    override_weights: Optional[Dict[str, torch.Tensor]] = None,
) -> None:
    """Install expert, merged, or calibrated weights into a single encoder block's self_attn."""
    with torch.no_grad():
        for proj_name in PROJ_NAMES:
            full_name = f"{layer_prefix}.{proj_name}"
            proj: nn.Linear = getattr(block.self_attn, proj_name)
            if override_weights is not None and full_name in override_weights:
                w = override_weights[full_name].to(device=proj.weight.device, dtype=torch.float32)
            elif deltas is not None:
                w = base_weights[full_name].float() + deltas[full_name].to(
                    device=proj.weight.device, dtype=torch.float32
                )
            else:
                w = base_weights[full_name].float()
            proj.weight.copy_(w.to(dtype=proj.weight.dtype))


def _forward_block_batched(
    block: nn.Module,
    hidden_cpu: torch.Tensor,
    device: str,
    batch_size: int = FEATCAL_BATCH_SIZE,
    capture_inputs: Optional[Dict[str, List[torch.Tensor]]] = None,
    capture_linear_outputs: Optional[Dict[str, List[torch.Tensor]]] = None,
) -> torch.Tensor:
    """Run ``block`` over batched CPU tensor ``hidden_cpu`` and optionally capture attn activations."""
    handles = []
    if capture_inputs is not None or capture_linear_outputs is not None:
        for proj_name in PROJ_NAMES:
            proj_mod: nn.Linear = getattr(block.self_attn, proj_name)

            def _make_hook(pname: str):
                def _hook(_mod: nn.Module, inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
                    if capture_inputs is not None:
                        capture_inputs[pname].append(inp[0].detach().reshape(-1, inp[0].shape[-1]))
                    if capture_linear_outputs is not None:
                        y_lin = out.detach()
                        if _mod.bias is not None:
                            y_lin = y_lin - _mod.bias.detach()
                        capture_linear_outputs[pname].append(y_lin.reshape(-1, y_lin.shape[-1]))
                return _hook

            handles.append(proj_mod.register_forward_hook(_make_hook(proj_name)))

    out_chunks: List[torch.Tensor] = []
    try:
        with torch.no_grad():
            for start in range(0, hidden_cpu.shape[0], batch_size):
                hb = hidden_cpu[start : start + batch_size].to(device=device, dtype=torch.float32)
                out = block(hb, attention_mask=None)
                out_chunks.append(out.detach().cpu())
    finally:
        for h in handles:
            h.remove()

    return torch.cat(out_chunks, dim=0).contiguous()


def featcal_calibrate(
    clip,
    base_weights: Dict[str, torch.Tensor],
    init_deltas: TaskDeltas,
    expert_deltas: Sequence[TaskDeltas],
    h0_by_task: Dict[str, torch.Tensor],
    tasks: Sequence[str],
    lambda_ratio: float,
    device: str,
    batch_size: int = FEATCAL_BATCH_SIZE,
) -> TaskDeltas:
    """Layer-wise closed-form Feature Calibration strictly in forward order (block 0 -> 11).

    For each encoder block l:
      1. Forward each task's expert stream H_exp[t] with expert t weights to collect Y_t_exp
         (linear outputs excluding fixed bias) for q, k, v, out, advancing H_exp[t] -> block l+1.
      2. Forward H_cal[t] with initial block l weights to capture X_t for (q_proj, k_proj, v_proj)
         and solve their closed-form weights W_new[q, k, v].
      3. Install calibrated (q_proj, k_proj, v_proj) + init out_proj, forward H_cal[t] to capture
         aligned attn_output X_t for out_proj, and solve W_new[out_proj].
      4. Install all 4 calibrated projections into block l and re-forward H_cal[t] -> block l+1.
    """
    qkv_names: Tuple[str, ...] = ("q_proj", "k_proj", "v_proj")
    h_exp = {t: h0_by_task[t] for t in tasks}
    h_cal = {t: h0_by_task[t] for t in tasks}
    calibrated_deltas: TaskDeltas = {}

    def _solve_proj_list(
        proj_subset: Sequence[str],
        prefix: str,
        g_acc: Dict[str, torch.Tensor],
        c_acc: Dict[str, torch.Tensor],
        override_weights: Dict[str, torch.Tensor],
    ) -> None:
        d_in = base_weights[f"{prefix}.q_proj"].shape[1]
        eye = torch.eye(d_in, device=device, dtype=torch.float64)
        for p in proj_subset:
            full_name = f"{prefix}.{p}"
            w_prior = (
                base_weights[full_name].to(device=device, dtype=torch.float32)
                + init_deltas[full_name].to(device=device, dtype=torch.float32)
            ).to(dtype=torch.float64)

            g_mat = g_acc[p]
            c_mat = c_acc[p]
            mu = float(lambda_ratio) * (float(torch.trace(g_mat).item()) / float(g_mat.shape[0]))
            lhs = g_mat + mu * eye
            rhs = c_mat - w_prior @ g_mat
            # Solve delta_W @ (G + mu I) = rhs  <=>  (G + mu I)^T @ delta_W^T = rhs^T
            delta_step = torch.linalg.solve(lhs, rhs.t()).t()
            w_new_f32 = (w_prior + delta_step).to(dtype=torch.float32)
            override_weights[full_name] = w_new_f32
            calibrated_deltas[full_name] = (
                w_new_f32 - base_weights[full_name].to(device=device, dtype=torch.float32)
            ).detach().cpu().contiguous()

    num_blocks = len(clip.vision_model.encoder.layers)
    for layer_idx in range(num_blocks):
        block = clip.vision_model.encoder.layers[layer_idx]
        prefix = f"encoder.layers.{layer_idx}.self_attn"
        d_in = base_weights[f"{prefix}.q_proj"].shape[1]
        d_out = base_weights[f"{prefix}.q_proj"].shape[0]

        g_acc = {
            p: torch.zeros((d_in, d_in), device=device, dtype=torch.float64) for p in PROJ_NAMES
        }
        c_acc = {
            p: torch.zeros((d_out, d_in), device=device, dtype=torch.float64) for p in PROJ_NAMES
        }

        # Step A: collect expert linear targets for all 4 projections & advance H_exp;
        # concurrently collect X_t for (q_proj, k_proj, v_proj) on current H_cal.
        y_exp_out_by_task: Dict[str, List[torch.Tensor]] = {}
        for t_idx, task_name in enumerate(tasks):
            y_exp_batches: Dict[str, List[torch.Tensor]] = {p: [] for p in PROJ_NAMES}
            _set_block_attn_weights(block, prefix, base_weights, deltas=expert_deltas[t_idx])
            h_exp[task_name] = _forward_block_batched(
                block,
                h_exp[task_name],
                device=device,
                batch_size=batch_size,
                capture_linear_outputs=y_exp_batches,
            )
            y_exp_out_by_task[task_name] = y_exp_batches["out_proj"]

            x_cal_batches: Dict[str, List[torch.Tensor]] = {p: [] for p in PROJ_NAMES}
            _set_block_attn_weights(block, prefix, base_weights, deltas=init_deltas)
            _ = _forward_block_batched(
                block,
                h_cal[task_name],
                device=device,
                batch_size=batch_size,
                capture_inputs=x_cal_batches,
            )

            for p in qkv_names:
                for xb, yb in zip(x_cal_batches[p], y_exp_batches[p]):
                    x64 = xb.to(dtype=torch.float64)
                    y64 = yb.to(dtype=torch.float64)
                    g_acc[p].add_(x64.t() @ x64)
                    c_acc[p].add_(y64.t() @ x64)

            del y_exp_batches, x_cal_batches

        # Solve (q_proj, k_proj, v_proj) first
        new_block_weights: Dict[str, torch.Tensor] = {}
        _solve_proj_list(qkv_names, prefix, g_acc, c_acc, new_block_weights)

        # Step B: install calibrated (q, k, v) + init out_proj, capture aligned out_proj inputs X_t
        _set_block_attn_weights(
            block,
            prefix,
            base_weights,
            deltas=init_deltas,
            override_weights=new_block_weights,
        )
        for task_name in tasks:
            x_out_batches: Dict[str, List[torch.Tensor]] = {p: [] for p in PROJ_NAMES}
            _ = _forward_block_batched(
                block,
                h_cal[task_name],
                device=device,
                batch_size=batch_size,
                capture_inputs=x_out_batches,
            )
            for xb, yb in zip(x_out_batches["out_proj"], y_exp_out_by_task[task_name]):
                x64 = xb.to(dtype=torch.float64)
                y64 = yb.to(dtype=torch.float64)
                g_acc["out_proj"].add_(x64.t() @ x64)
                c_acc["out_proj"].add_(y64.t() @ x64)
            del x_out_batches

        del y_exp_out_by_task

        # Solve out_proj and install all 4 calibrated weights before advancing H_cal -> block l+1
        _solve_proj_list(("out_proj",), prefix, g_acc, c_acc, new_block_weights)
        _set_block_attn_weights(block, prefix, base_weights, override_weights=new_block_weights)
        for task_name in tasks:
            h_cal[task_name] = _forward_block_batched(
                block,
                h_cal[task_name],
                device=device,
                batch_size=batch_size,
            )

    # Restore clip vision model weights back to base before returning
    apply_deltas_to_vision_model(clip.vision_model, base_weights, None)
    return calibrated_deltas


# --------------------------------------------------------------------------- main experiment
def main() -> None:
    config.set_seed(config.SEED)
    device = config.DEVICE
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tasks = list(TASKS)
    num_tasks = len(tasks)
    display = {t: config.TASK_DISPLAY_NAMES[t] for t in tasks}

    print("=" * 88)
    print("V3 SOTA BENCHMARK (2025-2026 MERGING + FEATCAL) ON INDEPENDENT-INIT SEED ADAPTERS")
    print("=" * 88)
    print(f"Device       : {device}")
    if torch.cuda.is_available():
        print(f"GPU          : {torch.cuda.get_device_name(0)}")
    print(f"Checkpoints  : {CKPT_DIR}")
    print(f"Fisher Cache : {V2_SEED_DIR / 'fisher'}")
    print(f"Output Dir   : {OUT_DIR}")
    print("Protocol     : float32 (no autocast), full official test sets (69,701 images)")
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
    rank = config.LORA_R
    for t in tasks:
        d, rank = extract_lora_deltas_from_checkpoint(CKPT_DIR / t)
        deltas.append(d)
    base_weights = get_base_target_weights(clip.vision_model, list(deltas[0].keys()))
    plain_sum = am.weighted_sum(deltas, [1.0] * num_tasks)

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

    def tune_gamma_on_val(
        method_name: str,
        unscaled: TaskDeltas,
    ) -> Tuple[float, TaskDeltas, float]:
        best_val = -1.0
        best_gamma = GAMMA_GRID[0]
        best_deltas = unscaled
        for g in GAMMA_GRID:
            cand = am.match_norm(unscaled, plain_sum, g)
            val_corr = evaluate(cand, "val", tasks)
            val_score = mean_acc(val_corr)
            if val_score > best_val:
                best_val = val_score
                best_gamma = g
                best_deltas = cand
        print(f"  [Val Gamma | {method_name:<24}] best gamma={best_gamma:.2f} -> val_avg={100 * best_val:.2f}%")
        return best_gamma, best_deltas, best_val

    # 1. Fixed References: Zero-Shot CLIP & LoRA Experts
    print("\n--- Step 1: Evaluating References (Zero-Shot CLIP & Single-Task Experts) ---")
    zs_val = mean_acc(evaluate(None, "val", tasks))
    zs_test = evaluate(None, "test", tasks)

    experts_val: Dict[str, np.ndarray] = {}
    experts_test: Dict[str, np.ndarray] = {}
    for idx, t in enumerate(tasks):
        experts_val[t] = evaluate(deltas[idx], "val", [t])[t]
        experts_test[t] = evaluate(deltas[idx], "test", [t])[t]
    expert_test_acc = am.accuracies(experts_test)
    print(f"  Zero-Shot CLIP : val={100 * zs_val:.2f}% | test={100 * mean_acc(zs_test):.2f}%")
    print(f"  LoRA Experts   : val={100 * mean_acc(experts_val):.2f}% | test={100 * mean_acc(experts_test):.2f}%")

    results: Dict[str, dict] = {
        "Zero-Shot CLIP": {"test": zs_test, "val": zs_val, "hyperparam": "-"},
        "LoRA Experts": {"test": experts_test, "val": mean_acc(experts_val), "hyperparam": "-"},
    }

    # 2. Construct base SOTA & reference deltas
    print("\n--- Step 2: Computing Base Merged Deltas (TA, Fisher, Iso-C, Iso-CTS, WUDI) ---")
    ta_unscaled = task_arithmetic_merge(deltas, 1.0)
    gamma_ta, delta_ta, val_ta = tune_gamma_on_val("Task Arithmetic", ta_unscaled)

    fishers = []
    for t in tasks:
        fpath = V2_SEED_DIR / "fisher" / f"{t}_512.pt"
        if not fpath.exists():
            raise FileNotFoundError(f"Cached Fisher matrix not found: {fpath}")
        fishers.append(am.normalize_fisher(torch.load(fpath, weights_only=True)))
    fisher_unscaled = am.fisher_merge(deltas, fishers)
    gamma_fisher, delta_fisher, val_fisher = tune_gamma_on_val("Fisher", fisher_unscaled)

    isoc_unscaled = iso_c_merge(deltas, rank=rank, device=device)
    gamma_isoc, delta_isoc, val_isoc = tune_gamma_on_val("Iso-C", isoc_unscaled)

    isocts_unscaled = iso_cts_merge(deltas, rank=rank, common_frac=0.8, device=device)
    gamma_isocts, delta_isocts, val_isocts = tune_gamma_on_val("Iso-CTS", isocts_unscaled)

    wudi_raw, wudi_loss0, wudi_loss1 = wudi_merge(deltas, device=device, steps=WUDI_STEPS, lr=WUDI_LR)
    wudi_norm_ratio = am.frob(wudi_raw) / max(am.frob(plain_sum), 1e-12)
    print(
        f"  WUDI Optimization (200 Adam steps): mean loss {wudi_loss0:.4f} -> {wudi_loss1:.4f} "
        f"| ||WUDI|| / ||Sum|| = {wudi_norm_ratio:.3f}"
    )
    val_wudi_raw = mean_acc(evaluate(wudi_raw, "val", tasks))
    delta_wudi_g1 = am.match_norm(wudi_raw, plain_sum, 1.0)
    val_wudi_g1 = mean_acc(evaluate(delta_wudi_g1, "val", tasks))
    gamma_wudi_tuned, delta_wudi_tuned, val_wudi_tuned = tune_gamma_on_val("WUDI-Merging", wudi_raw)
    print(f"  [Val Check | WUDI raw (unscaled)  ] norm_ratio={wudi_norm_ratio:.2f} -> val_avg={100 * val_wudi_raw:.2f}%")
    print(f"  [Val Check | WUDI (match gamma=1.0)] gamma=1.00 -> val_avg={100 * val_wudi_g1:.2f}%")

    # Full-test evaluation for Steps 2 methods (one pass per method)
    print("\n--- Step 3: Full Official Test Evaluation of Base Methods (69,701 images each) ---")
    test_eval_specs = [
        ("Task Arithmetic", delta_ta, val_ta, f"gamma={gamma_ta:.2f}"),
        ("Fisher", delta_fisher, val_fisher, f"gamma={gamma_fisher:.2f}"),
        ("Iso-C", delta_isoc, val_isoc, f"gamma={gamma_isoc:.2f}"),
        ("Iso-CTS", delta_isocts, val_isocts, f"gamma={gamma_isocts:.2f}"),
        ("WUDI-Merging (gamma=1.0)", delta_wudi_g1, val_wudi_g1, "gamma=1.00"),
        ("WUDI-Merging (raw)", wudi_raw, val_wudi_raw, "raw (1.0)"),
        ("WUDI-Merging (tuned)", delta_wudi_tuned, val_wudi_tuned, f"gamma={gamma_wudi_tuned:.2f}"),
    ]
    for name, d_merged, v_score, hp_str in test_eval_specs:
        t_corr = evaluate(d_merged, "test", tasks)
        results[name] = {"test": t_corr, "val": v_score, "hyperparam": hp_str}
        print(f"  {name:<26} | val={100 * v_score:.2f}% | test={100 * mean_acc(t_corr):.2f}% ({hp_str})")

    # Verify fresh TA consistency against results_v2_6tasks_seed/test_predictions_correct.npz if present
    v2_npz_path = V2_SEED_DIR / "test_predictions_correct.npz"
    if v2_npz_path.exists():
        v2_npz = np.load(v2_npz_path)
        ta_match = all(
            np.array_equal(results["Task Arithmetic"]["test"][t], v2_npz[f"Task Arithmetic|{t}"])
            for t in tasks
            if f"Task Arithmetic|{t}" in v2_npz
        )
        print(f"  Exact TA prediction match vs results_v2_6tasks_seed: {ta_match}")

    # 4. Layer-wise Closed-Form Feature Calibration (FeatCal)
    print("\n--- Step 4: Layer-wise Closed-Form Feature Calibration (FeatCal, 256 unlabeled imgs/task) ---")
    h0_by_task = _collect_unlabeled_calibration_embeddings(
        clip,
        processor,
        base_weights=base_weights,
        tasks=tasks,
        device=device,
        n_samples=FEATCAL_SAMPLES_PER_TASK,
        batch_size=FEATCAL_BATCH_SIZE,
        seed=config.SEED,
    )

    # Select best val WUDI base for WUDI-Merging + FeatCal without inspecting test
    if val_wudi_raw >= val_wudi_tuned:
        wudi_base_for_featcal = wudi_raw
        wudi_base_desc = "raw"
    else:
        wudi_base_for_featcal = delta_wudi_tuned
        wudi_base_desc = f"gamma={gamma_wudi_tuned:.2f}"

    featcal_bases = [
        ("Task Arithmetic + FeatCal", delta_ta),
        ("Iso-C + FeatCal", delta_isoc),
        ("WUDI-Merging + FeatCal", wudi_base_for_featcal),
        ("Fisher + FeatCal", delta_fisher),
    ]
    print(f"  WUDI base chosen on validation for FeatCal: {wudi_base_desc}")

    for fc_name, init_d in featcal_bases:
        best_val = -1.0
        best_lr = FEATCAL_LAMBDA_RATIOS[0]
        best_deltas: Optional[TaskDeltas] = None
        for lratio in FEATCAL_LAMBDA_RATIOS:
            cand = featcal_calibrate(
                clip,
                base_weights=base_weights,
                init_deltas=init_d,
                expert_deltas=deltas,
                h0_by_task=h0_by_task,
                tasks=tasks,
                lambda_ratio=lratio,
                device=device,
                batch_size=FEATCAL_BATCH_SIZE,
            )
            val_score = mean_acc(evaluate(cand, "val", tasks))
            print(f"  [Val FeatCal | {fc_name:<25}] lambda_ratio={lratio:.2f} -> val_avg={100 * val_score:.2f}%")
            if val_score > best_val:
                best_val = val_score
                best_lr = lratio
                best_deltas = cand
        t_corr = evaluate(best_deltas, "test", tasks)
        results[fc_name] = {
            "test": t_corr,
            "val": best_val,
            "hyperparam": f"lambda_ratio={best_lr:.2f}",
        }
        print(
            f"  => {fc_name:<25} | best lambda_ratio={best_lr:.2f} "
            f"| val={100 * best_val:.2f}% | test={100 * mean_acc(t_corr):.2f}%"
        )
        del best_deltas
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del h0_by_task
    apply_deltas_to_vision_model(clip.vision_model, base_weights, None)

    # 5. Build Summary CSV & Save Outputs
    ta_ref = results["Task Arithmetic"]["test"]
    rows: List[Dict[str, object]] = []
    for method_name, res in results.items():
        acc = am.accuracies(res["test"])
        row: Dict[str, object] = {"Method": method_name}
        for t in tasks:
            row[display[t]] = round(100.0 * acc[t], 2)
        row["Average (%)"] = round(100.0 * float(np.mean(list(acc.values()))), 2)
        row["Normalized (%)"] = round(
            100.0 * float(np.mean([acc[t] / expert_test_acc[t] for t in tasks])), 2
        )
        row["Worst task norm (%)"] = round(
            100.0 * float(min(acc[t] / expert_test_acc[t] for t in tasks)), 2
        )
        row["Val Avg (%)"] = round(100.0 * float(res["val"]), 2)
        if method_name in ("Zero-Shot CLIP", "LoRA Experts", "Task Arithmetic"):
            row["vs TA (pp)"] = np.nan
            row["CI95 low"] = np.nan
            row["CI95 high"] = np.nan
        else:
            diff, lo, hi = am.paired_bootstrap(res["test"], ta_ref, n_boot=10000, seed=config.SEED)
            row["vs TA (pp)"] = round(diff, 2)
            row["CI95 low"] = round(lo, 2)
            row["CI95 high"] = round(hi, 2)
        row["Hyperparam"] = res["hyperparam"]
        rows.append(row)

    df_summary = pd.DataFrame(rows)
    csv_path = OUT_DIR / "summary_v3_sota.csv"
    df_summary.to_csv(csv_path, index=False)

    npz_path = OUT_DIR / "test_predictions_correct.npz"
    np.savez_compressed(
        npz_path,
        **{f"{m}|{t}": v for m, res in results.items() for t, v in res["test"].items()},
    )

    print("\n" + "=" * 88)
    print("FINAL SUMMARY: V3 SOTA BENCHMARK (summary_v3_sota.csv)")
    print("=" * 88)
    print(df_summary.to_string(index=False))
    print(f"\nSaved CSV : {csv_path}")
    print(f"Saved NPZ : {npz_path}")


if __name__ == "__main__":
    main()
