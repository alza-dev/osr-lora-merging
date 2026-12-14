"""Model merging algorithms and interference diagnostics for vision LoRA deltas."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from safetensors.torch import load_file as load_safetensors

TaskDeltas = Dict[str, torch.Tensor]


def _normalize_adapter_layer_name(param_key: str) -> Optional[Tuple[str, str]]:
    """Parse a PEFT adapter parameter key into (vision_layer_name, 'A' | 'B')."""
    # PEFT keys look like:
    #   base_model.model.encoder.layers.0.self_attn.q_proj.lora_A.weight
    # or with adapter name:
    #   base_model.model.encoder.layers.0.self_attn.q_proj.lora_A.default.weight
    for kind, marker in (("A", ".lora_A."), ("B", ".lora_B.")):
        if marker in param_key and param_key.endswith(".weight"):
            prefix = param_key.split(marker)[0]
            if prefix.startswith("base_model.model."):
                prefix = prefix[len("base_model.model."):]
            return prefix, kind
    return None


def extract_lora_deltas_from_checkpoint(checkpoint_dir: Path) -> Tuple[TaskDeltas, int]:
    """Load a saved PEFT vision LoRA checkpoint and compute Delta W = (alpha / r) * B @ A.

    Returns:
        (deltas_dict, rank_r) with float32 CPU tensors keyed by vision_model module path.
    """
    checkpoint_dir = Path(checkpoint_dir)
    config_path = checkpoint_dir / "adapter_config.json"
    with open(config_path, "r", encoding="utf-8") as f:
        adapter_cfg = json.load(f)

    r = int(adapter_cfg["r"])
    lora_alpha = float(adapter_cfg["lora_alpha"])
    scaling = lora_alpha / float(r)

    safetensors_path = checkpoint_dir / "adapter_model.safetensors"
    bin_path = checkpoint_dir / "adapter_model.bin"
    if safetensors_path.exists():
        state_dict = load_safetensors(str(safetensors_path), device="cpu")
    elif bin_path.exists():
        state_dict = torch.load(bin_path, map_location="cpu", weights_only=True)
    else:
        raise FileNotFoundError(f"No adapter weights found in {checkpoint_dir}")

    factors: Dict[str, Dict[str, torch.Tensor]] = {}
    for key, tensor in state_dict.items():
        parsed = _normalize_adapter_layer_name(key)
        if parsed is None:
            continue
        layer_name, kind = parsed
        factors.setdefault(layer_name, {})[kind] = tensor.float()

    deltas: TaskDeltas = {}
    for layer_name in sorted(factors.keys()):
        pair = factors[layer_name]
        if "A" not in pair or "B" not in pair:
            raise KeyError(f"Incomplete LoRA factors for layer {layer_name} in {checkpoint_dir}")
        # lora_B: (d_out, r), lora_A: (r, d_in) -> delta: (d_out, d_in)
        deltas[layer_name] = (scaling * (pair["B"] @ pair["A"])).contiguous()

    return deltas, r


def get_base_target_weights(
    vision_model: torch.nn.Module,
    target_layer_names: Sequence[str],
) -> Dict[str, torch.Tensor]:
    """Clone original pretrained linear weights for all target LoRA layers."""
    named_modules = dict(vision_model.named_modules())
    base_weights: Dict[str, torch.Tensor] = {}
    for name in target_layer_names:
        module = named_modules[name]
        base_weights[name] = module.weight.detach().clone()
    return base_weights


@torch.no_grad()
def apply_deltas_to_vision_model(
    vision_model: torch.nn.Module,
    base_weights: Dict[str, torch.Tensor],
    deltas: Optional[TaskDeltas],
) -> None:
    """Set each target layer weight to W_base + Delta_W (or reset to W_base if deltas is None)."""
    named_modules = dict(vision_model.named_modules())
    for name, base_w in base_weights.items():
        module = named_modules[name]
        if deltas is None:
            module.weight.copy_(base_w)
        else:
            delta = deltas[name].to(device=base_w.device, dtype=torch.float32)
            updated = base_w.float() + delta
            module.weight.copy_(updated.to(dtype=base_w.dtype))


def simple_average_merge(deltas_list: Sequence[TaskDeltas]) -> TaskDeltas:
    """Simple Averaging: Delta W = (1 / T) * sum_t Delta W_t."""
    if not deltas_list:
        raise ValueError("deltas_list must be non-empty")
    num_tasks = float(len(deltas_list))
    merged: TaskDeltas = {}
    for layer_name in deltas_list[0].keys():
        acc = torch.zeros_like(deltas_list[0][layer_name], dtype=torch.float32)
        for deltas in deltas_list:
            acc.add_(deltas[layer_name].float())
        merged[layer_name] = acc / num_tasks
    return merged


def task_arithmetic_merge(
    deltas_list: Sequence[TaskDeltas],
    scaling: float,
) -> TaskDeltas:
    """Task Arithmetic: Delta W = lambda * sum_t Delta W_t."""
    if not deltas_list:
        raise ValueError("deltas_list must be non-empty")
    merged: TaskDeltas = {}
    for layer_name in deltas_list[0].keys():
        acc = torch.zeros_like(deltas_list[0][layer_name], dtype=torch.float32)
        for deltas in deltas_list:
            acc.add_(deltas[layer_name].float())
        merged[layer_name] = float(scaling) * acc
    return merged


def _trim_topk_task_deltas(deltas: TaskDeltas, topk_percent: float) -> TaskDeltas:
    """Keep only top-k% largest-magnitude parameters across the entire task vector."""
    layer_names = list(deltas.keys())
    shapes = [deltas[name].shape for name in layer_names]
    numels = [deltas[name].numel() for name in layer_names]
    flat = torch.cat([deltas[name].float().reshape(-1) for name in layer_names], dim=0)

    total_params = flat.numel()
    keep_count = max(1, min(total_params, int(round(total_params * (topk_percent / 100.0)))))
    if keep_count < total_params:
        _, topk_idx = torch.topk(flat.abs(), k=keep_count, sorted=False)
        trimmed_flat = torch.zeros_like(flat)
        trimmed_flat[topk_idx] = flat[topk_idx]
    else:
        trimmed_flat = flat

    trimmed: TaskDeltas = {}
    offset = 0
    for name, shape, n in zip(layer_names, shapes, numels):
        trimmed[name] = trimmed_flat[offset : offset + n].view(shape)
        offset += n
    return trimmed


def weighted_sum_merge(
    deltas_list: Sequence[TaskDeltas],
    weights: Sequence[float],
    scaling: float = 1.0,
) -> TaskDeltas:
    """Weighted Sum: Delta W = lambda * sum_t w_t * Delta W_t."""
    if not deltas_list:
        raise ValueError("deltas_list must be non-empty")
    if len(deltas_list) != len(weights):
        raise ValueError("deltas_list and weights must have the same length")
    merged: TaskDeltas = {}
    for layer_name in deltas_list[0].keys():
        acc = torch.zeros_like(deltas_list[0][layer_name], dtype=torch.float32)
        for deltas, w in zip(deltas_list, weights):
            acc.add_(deltas[layer_name].float(), alpha=float(w))
        merged[layer_name] = float(scaling) * acc
    return merged


def _ties_elect_and_disjoint_mean(
    prepared_tasks: Sequence[TaskDeltas],
    scaling: float = 1.0,
) -> TaskDeltas:
    """Elect dominant sign by total magnitude and compute scaled disjoint mean."""
    merged: TaskDeltas = {}
    for layer_name in prepared_tasks[0].keys():
        stacked = torch.stack([t[layer_name] for t in prepared_tasks], dim=0)  # (T, d_out, d_in)
        total_signed = stacked.sum(dim=0)
        elected_sign = torch.sign(total_signed)  # -1, 0, or +1

        aligned_mask = (stacked * elected_sign.unsqueeze(0)) > 0
        aligned_sum = (stacked * aligned_mask.to(stacked.dtype)).sum(dim=0)
        aligned_count = aligned_mask.sum(dim=0).clamp(min=1).to(stacked.dtype)
        disjoint_mean = aligned_sum / aligned_count
        merged[layer_name] = float(scaling) * disjoint_mean
    return merged


def ties_merge(
    deltas_list: Sequence[TaskDeltas],
    topk_percent: float = 20.0,
    scaling: float = 1.0,
) -> TaskDeltas:
    """TIES-Merging: Trim top-k%, elect sign by total magnitude, disjoint mean, scale by lambda."""
    if not deltas_list:
        raise ValueError("deltas_list must be non-empty")

    trimmed_tasks = [_trim_topk_task_deltas(d, topk_percent) for d in deltas_list]
    return _ties_elect_and_disjoint_mean(trimmed_tasks, scaling=scaling)


def _dare_drop_and_rescale(
    deltas: TaskDeltas,
    drop_rate: float,
    generator: torch.Generator,
) -> TaskDeltas:
    """Randomly drop delta entries with probability drop_rate and rescale kept ones by 1/(1-p)."""
    if not (0.0 <= drop_rate < 1.0):
        raise ValueError(f"drop_rate must be in [0.0, 1.0), got {drop_rate}")
    if drop_rate == 0.0:
        return {k: v.float().clone() for k, v in deltas.items()}

    keep_prob = 1.0 - float(drop_rate)
    inv_keep = 1.0 / keep_prob
    rescaled: TaskDeltas = {}
    for layer_name, mat in deltas.items():
        mat_f = mat.float()
        keep_mask = torch.rand(mat_f.shape, generator=generator, dtype=torch.float32) >= drop_rate
        rescaled[layer_name] = (mat_f * keep_mask.to(torch.float32)) * inv_keep
    return rescaled


def dare_ties_merge(
    deltas_list: Sequence[TaskDeltas],
    drop_rate: float = 0.5,
    scaling: float = 1.0,
    seed: int = 42,
) -> TaskDeltas:
    """DARE-TIES: Random drop (rate p) + 1/(1-p) rescale, TIES sign election & disjoint mean."""
    if not deltas_list:
        raise ValueError("deltas_list must be non-empty")

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    dare_tasks = [_dare_drop_and_rescale(d, drop_rate=drop_rate, generator=gen) for d in deltas_list]
    return _ties_elect_and_disjoint_mean(dare_tasks, scaling=scaling)


def compute_headroom_weights(
    zeroshot_accs: Sequence[float],
    beta: float = 0.20,
) -> List[float]:
    """Compute residual-anchored headroom weights sum_t w_t = 1.

    Raw headroom priority h_t = (1 - Acc_zs_t) / sum_j (1 - Acc_zs_j) gives higher weight
    to tasks where zero-shot CLIP is weaker, while anchoring by (1 - beta) / T prevents
    starving tasks where zero-shot CLIP is already strong.
    """
    if not zeroshot_accs:
        raise ValueError("zeroshot_accs must be non-empty")
    num_tasks = len(zeroshot_accs)
    headrooms = [max(1.0 - float(acc), 1e-6) for acc in zeroshot_accs]
    total = sum(headrooms)
    uniform_w = 1.0 / float(num_tasks)
    return [(1.0 - beta) * uniform_w + beta * (h / total) for h in headrooms]


def _truncated_svd(mat: torch.Tensor, rank: int, svd_device: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact rank-r truncated SVD: mat ~= U @ diag(S) @ V.T."""
    x = mat.to(device=svd_device, dtype=torch.float32)
    U, S, Vh = torch.linalg.svd(x, full_matrices=False)
    k = min(rank, S.numel())
    return U[:, :k], S[:k], Vh[:k, :].T


def _polar_whiten(mat: torch.Tensor, eps: float = 1e-6) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return polar factor P @ Q.T (closest orthonormal columns) and orthonormal range basis."""
    if mat.shape[1] == 0:
        return mat, mat.new_zeros((mat.shape[0], 0))
    P, S, Qh = torch.linalg.svd(mat, full_matrices=False)
    valid = S > eps
    # Zero out degenerate modes while preserving column alignment with S
    P_valid = P * valid.unsqueeze(0).to(P.dtype)
    whitened = P_valid @ Qh
    valid_basis = P[:, valid] if valid.any() else mat.new_zeros((mat.shape[0], 0))
    return whitened, valid_basis


def _project_against_basis(mat: torch.Tensor, basis: Optional[torch.Tensor]) -> torch.Tensor:
    """Double modified Gram-Schmidt projection onto orthogonal complement of basis."""
    if basis is None or basis.shape[1] == 0:
        return mat
    proj = mat - basis @ (basis.T @ mat)
    proj = proj - basis @ (basis.T @ proj)
    return proj


def compute_osr_orthogonalized_deltas(
    deltas_list: Sequence[TaskDeltas],
    zeroshot_accs: Sequence[float],
    rank: int = 16,
    ortho_mode: str = "whitening",
    headroom_beta: float = 0.20,
    ortho_v: bool = False,
    svd_device: Optional[str] = None,
) -> Tuple[List[TaskDeltas], List[float]]:
    """Compute headroom-weighted, subspace-orthogonalized per-task deltas before summation.

    Args:
        deltas_list: List of T task delta dictionaries.
        zeroshot_accs: Zero-shot validation accuracies in [0, 1] for each task.
        rank: Truncated SVD rank (equals LoRA rank r).
        ortho_mode: 'whitening' (symmetric polar whitening across task singular subspaces)
            or 'gram_schmidt' (sequential orthogonal projection ordered by descending headroom).
        headroom_beta: Interpolation strength toward raw (1 - Acc_zs_t) headroom weights.
        ortho_v: Whether to also orthogonalize right singular subspaces V. By default False
            because V aligns heavily (~97%) with shared pretrained CLIP input activations,
            while orthogonalizing U alone already guarantees exact <Delta_i, Delta_j>_F = 0.
        svd_device: Device used for SVD linear algebra ('cuda' if available else 'cpu').

    Returns:
        (orthogonalized_task_deltas_list, headroom_weights)
    """
    if len(deltas_list) != len(zeroshot_accs):
        raise ValueError("deltas_list and zeroshot_accs must have the same length")
    if ortho_mode not in ("whitening", "gram_schmidt"):
        raise ValueError(f"Unsupported ortho_mode: {ortho_mode}")

    if svd_device is None:
        svd_device = "cuda" if torch.cuda.is_available() else "cpu"

    weights = compute_headroom_weights(zeroshot_accs, beta=headroom_beta)
    num_tasks = len(deltas_list)
    layer_names = list(deltas_list[0].keys())
    ortho_deltas: List[TaskDeltas] = [{} for _ in range(num_tasks)]

    # For Gram-Schmidt in multi-task mode, prioritize tasks with highest headroom first
    gs_order = sorted(range(num_tasks), key=lambda idx: weights[idx], reverse=True)

    for layer_name in layer_names:
        u_list: List[torch.Tensor] = []
        s_list: List[torch.Tensor] = []
        v_list: List[torch.Tensor] = []
        for t in range(num_tasks):
            weighted_delta = weights[t] * deltas_list[t][layer_name]
            U_t, S_t, V_t = _truncated_svd(weighted_delta, rank=rank, svd_device=svd_device)
            u_list.append(U_t)
            s_list.append(S_t)
            v_list.append(V_t)

        if ortho_mode == "whitening":
            U_cat = torch.cat(u_list, dim=1)
            U_orth, _ = _polar_whiten(U_cat)
            if ortho_v:
                V_cat = torch.cat(v_list, dim=1)
                V_orth, _ = _polar_whiten(V_cat)
            else:
                V_orth = None

            u_offset = 0
            v_offset = 0
            for t in range(num_tasks):
                k_u = u_list[t].shape[1]
                k_v = v_list[t].shape[1]
                U_hat = U_orth[:, u_offset : u_offset + k_u]
                u_offset += k_u
                if V_orth is not None:
                    V_hat = V_orth[:, v_offset : v_offset + k_v]
                    v_offset += k_v
                else:
                    V_hat = v_list[t]
                delta_hat = (U_hat * s_list[t].unsqueeze(0)) @ V_hat.T
                ortho_deltas[t][layer_name] = delta_hat.cpu()
        else:
            q_u: Optional[torch.Tensor] = None
            q_v: Optional[torch.Tensor] = None
            for t in gs_order:
                U_proj = _project_against_basis(u_list[t], q_u)
                U_hat, U_basis = _polar_whiten(U_proj)
                U_hat = _project_against_basis(U_hat, q_u)

                if ortho_v:
                    V_proj = _project_against_basis(v_list[t], q_v)
                    V_hat, V_basis = _polar_whiten(V_proj)
                    V_hat = _project_against_basis(V_hat, q_v)
                else:
                    V_hat = v_list[t]
                    V_basis = None

                delta_hat = (U_hat * s_list[t].unsqueeze(0)) @ V_hat.T
                ortho_deltas[t][layer_name] = delta_hat.cpu()

                if U_basis.shape[1] > 0:
                    U_basis = _project_against_basis(U_basis, q_u)
                    _, U_basis = _polar_whiten(U_basis)
                    q_u = U_basis if q_u is None else torch.cat([q_u, U_basis], dim=1)
                if ortho_v and V_basis is not None and V_basis.shape[1] > 0:
                    V_basis = _project_against_basis(V_basis, q_v)
                    _, V_basis = _polar_whiten(V_basis)
                    q_v = V_basis if q_v is None else torch.cat([q_v, V_basis], dim=1)

    return ortho_deltas, weights


def osr_merge(
    deltas_list: Sequence[TaskDeltas],
    zeroshot_accs: Sequence[float],
    rank: int = 16,
    scaling: float = 1.0,
    ortho_mode: str = "whitening",
    headroom_beta: float = 0.20,
    ortho_v: bool = False,
    svd_device: Optional[str] = None,
) -> Tuple[TaskDeltas, List[float]]:
    """OSR-Merge: Orthogonal Subspace & Headroom-Weighted Residual Merging."""
    ortho_deltas, weights = compute_osr_orthogonalized_deltas(
        deltas_list=deltas_list,
        zeroshot_accs=zeroshot_accs,
        rank=rank,
        ortho_mode=ortho_mode,
        headroom_beta=headroom_beta,
        ortho_v=ortho_v,
        svd_device=svd_device,
    )
    merged: TaskDeltas = {}
    for layer_name in deltas_list[0].keys():
        acc = torch.zeros_like(deltas_list[0][layer_name], dtype=torch.float32)
        for task_ortho in ortho_deltas:
            acc.add_(task_ortho[layer_name])
        merged[layer_name] = float(scaling) * acc
    return merged, weights


class OSRContinualMerger:
    """Stateful sequential OSR-Merge using Gram-Schmidt subspace projection and headroom weighting.

    Maintains only accumulated orthonormal subspace bases and running uniform/headroom-weighted
    merged deltas without storing previous task adapters or revisiting training data.
    """

    def __init__(
        self,
        rank: int = 16,
        headroom_beta: float = 0.20,
        ortho_v: bool = False,
        svd_device: Optional[str] = None,
    ) -> None:
        self.rank = rank
        self.headroom_beta = float(headroom_beta)
        self.ortho_v = bool(ortho_v)
        self.svd_device = svd_device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.q_u: Dict[str, Optional[torch.Tensor]] = {}
        self.q_v: Dict[str, Optional[torch.Tensor]] = {}
        self.running_sum_unif: TaskDeltas = {}
        self.running_sum_hr: TaskDeltas = {}
        self.num_tasks: int = 0
        self.total_headroom: float = 0.0

    def add_task(self, delta_t: TaskDeltas, zeroshot_acc_t: float) -> None:
        """Merge a new task adapter sequentially into the running orthogonal subspace."""
        h_t = max(1.0 - float(zeroshot_acc_t), 1e-6)
        self.num_tasks += 1
        self.total_headroom += h_t

        for layer_name, mat in delta_t.items():
            U_t, S_t, V_t = _truncated_svd(mat, rank=self.rank, svd_device=self.svd_device)
            q_u = self.q_u.get(layer_name)
            q_v = self.q_v.get(layer_name)

            U_proj = _project_against_basis(U_t, q_u)
            U_hat, U_basis = _polar_whiten(U_proj)
            U_hat = _project_against_basis(U_hat, q_u)

            if self.ortho_v:
                V_proj = _project_against_basis(V_t, q_v)
                V_hat, V_basis = _polar_whiten(V_proj)
                V_hat = _project_against_basis(V_hat, q_v)
            else:
                V_hat = V_t
                V_basis = None

            delta_hat = ((U_hat * S_t.unsqueeze(0)) @ V_hat.T).cpu()

            if layer_name not in self.running_sum_unif:
                self.running_sum_unif[layer_name] = delta_hat.clone()
                self.running_sum_hr[layer_name] = h_t * delta_hat
            else:
                self.running_sum_unif[layer_name].add_(delta_hat)
                self.running_sum_hr[layer_name].add_(h_t * delta_hat)

            if U_basis.shape[1] > 0:
                U_basis = _project_against_basis(U_basis, q_u)
                _, U_basis = _polar_whiten(U_basis)
                self.q_u[layer_name] = U_basis if q_u is None else torch.cat([q_u, U_basis], dim=1)
            if self.ortho_v and V_basis is not None and V_basis.shape[1] > 0:
                V_basis = _project_against_basis(V_basis, q_v)
                _, V_basis = _polar_whiten(V_basis)
                self.q_v[layer_name] = V_basis if q_v is None else torch.cat([q_v, V_basis], dim=1)

    def get_merged_deltas(self, scaling: float = 1.0) -> TaskDeltas:
        """Return the normalized and scaled merged delta dictionary for all seen tasks."""
        if self.num_tasks == 0 or self.total_headroom <= 0.0:
            raise RuntimeError("No tasks have been added to OSRContinualMerger yet.")
        unif_scale = float(scaling) * (1.0 - self.headroom_beta) / float(self.num_tasks)
        hr_scale = float(scaling) * self.headroom_beta / self.total_headroom
        return {
            name: unif_scale * self.running_sum_unif[name] + hr_scale * self.running_sum_hr[name]
            for name in self.running_sum_unif.keys()
        }


def compute_pairwise_interference(
    deltas_a: torch.Tensor,
    deltas_b: torch.Tensor,
    eps: float = 1e-8,
) -> Tuple[float, float]:
    """Compute (cosine_similarity, sign_conflict_percent) between two flattened delta tensors."""
    va = deltas_a.reshape(-1).float()
    vb = deltas_b.reshape(-1).float()

    norm_a = torch.linalg.vector_norm(va)
    norm_b = torch.linalg.vector_norm(vb)
    if norm_a.item() <= eps or norm_b.item() <= eps:
        cos_sim = 0.0
    else:
        cos_sim = float((torch.dot(va, vb) / (norm_a * norm_b)).item())

    active = (va.abs() > eps) & (vb.abs() > eps)
    active_count = int(active.sum().item())
    if active_count == 0:
        sign_conflict_pct = 0.0
    else:
        conflicts = ((va[active] * vb[active]) < 0).sum().item()
        sign_conflict_pct = 100.0 * float(conflicts) / float(active_count)

    return cos_sim, sign_conflict_pct
