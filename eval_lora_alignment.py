"""
Reproducible measurement of cross-task `lora_A` subspace alignment (cosine similarity)
comparing Shared-A (`checkpoints/`) vs. Independent-A (`checkpoints_seed/`).

Supports both `adapter_model.safetensors` and `adapter_model.bin` PEFT checkpoint formats.
Prints exact mean/std pairwise cosine similarity across all task pairs and 48 attention
layers, and saves `results_v2_6tasks_seed/lora_a_alignment.csv`.
"""
import argparse
import csv
import itertools
import os
import numpy as np
import torch

TASKS = ["cifar10", "svhn", "fashion_mnist", "oxford_pet", "mnist", "cifar100"]


def load_lora_a_weights(ckpt_dir: str, task: str) -> dict:
    task_dir = os.path.join(ckpt_dir, task)
    st_path = os.path.join(task_dir, "adapter_model.safetensors")
    bin_path = os.path.join(task_dir, "adapter_model.bin")

    if os.path.exists(st_path):
        from safetensors.torch import load_file
        sd = load_file(st_path, device="cpu")
    elif os.path.exists(bin_path):
        sd = torch.load(bin_path, map_location="cpu", weights_only=True)
    else:
        raise FileNotFoundError(f"No PEFT adapter weights found in {task_dir}")

    return {k: v.float().numpy() for k, v in sd.items() if "lora_A" in k}


def compute_alignment(ckpt_dir: str, tasks: list) -> dict:
    available = [t for t in tasks if os.path.isdir(os.path.join(ckpt_dir, t))]
    if len(available) < 2:
        raise RuntimeError(f"Need at least 2 task checkpoints in {ckpt_dir}, found: {available}")

    weights = {t: load_lora_a_weights(ckpt_dir, t) for t in available}
    layers = sorted(weights[available[0]].keys())

    # Compute row-wise cosine similarity across all layers and task pairs
    pair_layer_cos = []
    flat_pair_cos = []

    for t1, t2 in itertools.combinations(available, 2):
        flat1, flat2 = [], []
        for layer in layers:
            a1 = weights[t1][layer]  # (r, d)
            a2 = weights[t2][layer]  # (r, d)
            n1 = np.linalg.norm(a1, axis=1, keepdims=True) + 1e-12
            n2 = np.linalg.norm(a2, axis=1, keepdims=True) + 1e-12
            row_cos = np.sum((a1 / n1) * (a2 / n2), axis=1)
            pair_layer_cos.append(float(np.mean(row_cos)))
            flat1.append(a1.reshape(-1))
            flat2.append(a2.reshape(-1))

        v1 = np.concatenate(flat1)
        v2 = np.concatenate(flat2)
        c_flat = float(np.dot(v1, v2) / ((np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-12))
        flat_pair_cos.append(c_flat)

    return {
        "ckpt_dir": ckpt_dir,
        "num_tasks": len(available),
        "num_layers": len(layers),
        "num_pairs": len(flat_pair_cos),
        "mean_row_cos": float(np.mean(pair_layer_cos)),
        "std_row_cos": float(np.std(pair_layer_cos)),
        "mean_flat_cos": float(np.mean(flat_pair_cos)),
        "std_flat_cos": float(np.std(flat_pair_cos)),
    }


def main():
    parser = argparse.ArgumentParser(description="Measure cross-task lora_A cosine alignment.")
    parser.add_argument("--shared-dir", default="checkpoints", help="Shared-A checkpoints directory")
    parser.add_argument("--indep-dir", default="checkpoints_seed", help="Independent-A checkpoints directory")
    parser.add_argument("--out", default="results_v2_6tasks_seed/lora_a_alignment.csv", help="Output CSV path")
    args = parser.parse_args()

    results = []
    for label, d in [("Shared-A", args.shared_dir), ("Independent-A", args.indep_dir)]:
        if not os.path.isdir(d):
            print(f"[SKIP] Directory not found: {d}")
            continue
        res = compute_alignment(d, TASKS)
        res["regime"] = label
        results.append(res)
        print(
            f"{label:14s} ({d}, {res['num_tasks']} tasks, {res['num_layers']} layers, {res['num_pairs']} pairs): "
            f"mean_row_cos = {res['mean_row_cos']:.4f} (±{res['std_row_cos']:.4f}) | "
            f"mean_flat_cos = {res['mean_flat_cos']:.4f} (±{res['std_flat_cos']:.4f})"
        )

    if results:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        fieldnames = [
            "regime", "ckpt_dir", "num_tasks", "num_layers", "num_pairs",
            "mean_row_cos", "std_row_cos", "mean_flat_cos", "std_flat_cos",
        ]
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in results:
                writer.writerow({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in r.items()})
        print(f"\nSaved reproducible alignment CSV to: {args.out}")


if __name__ == "__main__":
    main()