"""v2 study: fair scaling, real HR-Merge, Fisher merging, significance tests, fixed continual.

Uses the saved adapters only (no training, no weight updates). Old results/ stays untouched.

    python run_v2.py                 # same 1500-image test subsets as before
    python run_v2.py --full-test     # full official test sets (much less noise, slower)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import config  # sets HF_HOME before transformers is imported

import numpy as np
import torch
import torch.nn.functional as F

import advanced_merging as am
from datasets_utils import (
    compute_clip_logits,
    compute_text_embeddings,
    load_clip_model,
    load_clip_processor,
    load_task_data,
)
from merging_methods import (
    OSRContinualMerger,
    apply_deltas_to_vision_model,
    compute_headroom_weights,
    dare_ties_merge,
    extract_lora_deltas_from_checkpoint,
    get_base_target_weights,
    osr_merge,
    task_arithmetic_merge,
    ties_merge,
)
from study_v2 import run_study


def diag_fisher(clip, base_weights, delta, loader, text_emb, n_samples, device):
    """Diagonal empirical Fisher of the dense vision weights at W0 + delta (one task)."""
    apply_deltas_to_vision_model(clip.vision_model, base_weights, delta)
    modules = dict(clip.vision_model.named_modules())
    names = list(base_weights)
    params = [modules[n].weight for n in names]
    for p in params:
        p.requires_grad_(True)
    acc = [torch.zeros_like(p) for p in params]
    count = 0
    for images, labels in loader:  # batch size 1: true per-sample gradients
        logits = compute_clip_logits(
            clip.vision_model, clip.visual_projection, clip.logit_scale,
            images.to(device), text_emb,
        )
        grads = torch.autograd.grad(F.cross_entropy(logits, labels.to(device)), params)
        for a, g in zip(acc, grads):
            a.add_(g.detach() ** 2)
        count += 1
        if count >= n_samples:
            break
    for p in params:
        p.requires_grad_(False)
    return {n: (a / count).cpu() for n, a in zip(names, acc)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt-dir", type=Path, default=config.CHECKPOINT_DIR)
    ap.add_argument("--out", type=Path, default=config.PROJECT_ROOT / "results_v2")
    ap.add_argument("--full-test", action="store_true")
    ap.add_argument("--tasks", nargs="+", default=None,
                    help="task names in merge/continual order, e.g. cifar10 svhn fashion_mnist oxford_pet mnist cifar100 "
                         "(default: config.TASKS). Re-run with a different order and --out for other continual orders.")
    ap.add_argument("--fisher-samples", type=int, default=512)
    ap.add_argument("--no-test-sweep", action="store_true",
                    help="evaluate test only at the validation-selected gamma (much faster; use with --full-test)")
    args = ap.parse_args()

    config.set_seed(config.SEED)
    device = config.DEVICE
    tasks = list(args.tasks or config.TASKS)
    T = len(tasks)
    display = {t: getattr(config, "TASK_DISPLAY_NAMES", {}).get(t, t) for t in tasks}

    processor = load_clip_processor()
    clip = load_clip_model()
    for p in clip.parameters():
        p.requires_grad = False
    clip.to(device).eval()

    data = {"val": {}, "test": {}}
    text_embs = {}
    for t in tasks:
        bundle = load_task_data(t, processor, full=args.full_test, include_train=False,
                                persistent_workers=True)
        data["val"][t] = list(bundle.val_loader)
        if args.full_test:  # too large to cache in 16 GB RAM
            data["test"][t] = bundle.test_loader
        else:  # half precision keeps the cache around 2 GB
            data["test"][t] = [(x.half(), y) for x, y in bundle.test_loader]
        text_embs[t] = compute_text_embeddings(clip, processor, bundle.prompts, device)

    deltas, rank = [], config.LORA_R
    for t in tasks:
        d, rank = extract_lora_deltas_from_checkpoint(args.ckpt_dir / t)
        deltas.append(d)
    base_weights = get_base_target_weights(clip.vision_model, list(deltas[0]))

    @torch.no_grad()
    def evaluate(merged, split, names):
        apply_deltas_to_vision_model(clip.vision_model, base_weights, merged)
        out = {}
        for t in names:
            flags = []
            for images, labels in data[split][t]:
                logits = compute_clip_logits(
                    clip.vision_model, clip.visual_projection, clip.logit_scale,
                    images.to(device).float(), text_embs[t],
                )
                flags.append((logits.argmax(-1).cpu() == labels).numpy())
            out[t] = np.concatenate(flags)
        return out

    # Fisher matrices (cached per output directory)
    fisher_dir = args.out / "fisher"
    fisher_dir.mkdir(parents=True, exist_ok=True)
    fishers = []
    for t, d in zip(tasks, deltas):
        path = fisher_dir / f"{t}_{args.fisher_samples}.pt"
        if path.exists():
            fisher = torch.load(path, weights_only=True)
        else:
            print(f"Estimating Fisher for {t} ...")
            bundle = load_task_data(t, processor, batch_size=1, num_workers=0,
                                    persistent_workers=False)
            fisher = diag_fisher(clip, base_weights, d, bundle.train_loader,
                                 text_embs[t], args.fisher_samples, device)
            torch.save(fisher, path)
        fishers.append(am.normalize_fisher(fisher))

    zs = evaluate(None, "val", tasks)
    zs_val = [float(zs[t].mean()) for t in tasks]

    def osr(ds, beta, r=rank, accs=zs_val):
        return osr_merge(ds, accs, rank=r, ortho_mode="whitening", headroom_beta=beta,
                         ortho_v=config.OSR_ORTHO_V, svd_device=device)[0]

    def ties(ds):
        return ties_merge(ds, config.TIES_TOPK_PERCENT, 1.0)

    def dare(ds):
        return dare_ties_merge(ds, config.DARE_DROP_RATE, 1.0, config.SEED)

    base_ops = {
        "Task Arithmetic": lambda: task_arithmetic_merge(deltas, 1.0),
        "TIES": lambda: ties(deltas),
        "DARE-TIES": lambda: dare(deltas),
        "Headroom-Only": lambda: am.weighted_sum(
            deltas, compute_headroom_weights(zs_val, config.OSR_HEADROOM_BETA)),
        "Orthogonal-Only": lambda: osr(deltas, 0.0),
        "OSR-Merge": lambda: osr(deltas, config.OSR_HEADROOM_BETA),
        "Fisher": lambda: am.fisher_merge(deltas, fishers),
    }

    # Second-pass operators for HR-Merge. Residuals have rank up to r*(T+1), so OSR
    # must not truncate them back to r.
    dim = next(iter(deltas[0].values())).shape[0]
    full_rank = min(rank * (T + 1), dim // T)  # whitened columns must fit in the layer width
    stage1_ops = {
        "Task Arithmetic": lambda res: task_arithmetic_merge(res, 1.0),
        "TIES": ties,
        "DARE-TIES": dare,
        "OSR-Merge": lambda res: am.scale(osr(res, 0.0, r=full_rank), float(T)),
        "Fisher": lambda res: am.fisher_merge(res, fishers),
    }

    def osr_continual(k):
        merger = OSRContinualMerger(rank=rank, headroom_beta=config.OSR_HEADROOM_BETA,
                                    ortho_v=config.OSR_ORTHO_V, svd_device=device)
        for i in range(k):
            merger.add_task(deltas[i], zs_val[i])
        return merger.get_merged_deltas(1.0)

    continual_ops = {
        "Task Arithmetic": lambda k: task_arithmetic_merge(deltas[:k], 1.0),
        "TIES": lambda k: ties(deltas[:k]),
        "OSR-Merge": osr_continual,
        "Fisher": lambda k: am.fisher_merge(deltas[:k], fishers[:k]),
    }

    frames = run_study(
        tasks=tasks, display=display, evaluate=evaluate,
        task_deltas=deltas, base_ops=base_ops, stage1_ops=stage1_ops,
        continual_ops=continual_ops, out_dir=args.out,
        test_sweep=not args.no_test_sweep,
    )
    apply_deltas_to_vision_model(clip.vision_model, base_weights, None)
    for name in ("multitask_v2", "hr_merge_details", "continual_v2"):
        print(f"\n===== {name} =====\n{frames[name].to_string(index=False)}")
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
