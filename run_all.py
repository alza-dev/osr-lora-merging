"""End-to-end runner for training task LoRAs, merging, evaluation, diagnostics, and plotting."""

from __future__ import annotations

import argparse
import time

import torch

import config
from evaluate_and_plot import evaluate_and_plot_all
from train_loras import train_all_tasks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="End-to-end Multi-Task & Continual LoRA Model Merging on CLIP ViT-B/32"
    )
    parser.add_argument("--full", action="store_true", help="Use full dataset splits instead of subsets.")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS, help="Training epochs per task.")
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE, help="Training batch size.")
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE, help="AdamW learning rate.")
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip training if task checkpoints already exist.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()

    config.ensure_dirs()
    config.set_seed(config.SEED)

    print("=" * 80)
    print("CLIP ViT-B/32 Multi-Task & Continual LoRA Model Merging")
    print("=" * 80)
    print(f"Device      : {config.DEVICE}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU         : {props.name} ({props.total_memory / (1024 ** 3):.2f} GB VRAM)")
    print(f"AMP Dtype   : {config.get_amp_dtype()}")
    print(f"Seed        : {config.SEED}")
    print(f"Split Mode  : {'FULL' if args.full else f'SUBSET (train<={config.TRAIN_SAMPLES}, val={config.VAL_SAMPLES}, test={config.TEST_SAMPLES})'}")
    print("=" * 80)

    train_all_tasks(
        full=args.full,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=config.SEED,
        overwrite=not args.skip_existing,
    )

    evaluate_and_plot_all(full=args.full, seed=config.SEED)

    elapsed = time.perf_counter() - t0
    print(f"\nCompleted full pipeline in {elapsed / 60.0:.2f} minutes.")


if __name__ == "__main__":
    main()
