"""Train and save 4 task-specific vision LoRA adapters on frozen zero-head CLIP ViT-B/32."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor, get_cosine_schedule_with_warmup

import config
from datasets_utils import (
    compute_clip_logits,
    compute_text_embeddings,
    load_clip_model,
    load_clip_processor,
    load_task_data,
)


@torch.no_grad()
def evaluate_loader(
    vision_model,
    visual_projection,
    logit_scale: torch.Tensor,
    text_emb: torch.Tensor,
    loader,
    device: str,
    amp_dtype: torch.dtype,
) -> float:
    """Evaluate classification accuracy on a DataLoader using zero-head CLIP cosine logits."""
    vision_model.eval()
    correct = 0
    total = 0
    use_amp = device == "cuda" and amp_dtype in (torch.float16, torch.bfloat16)

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits = compute_clip_logits(
                vision_model=vision_model,
                visual_projection=visual_projection,
                logit_scale=logit_scale,
                pixel_values=images,
                text_emb=text_emb,
            )
        if torch.isnan(logits).any():
            raise RuntimeError("NaN detected in evaluation logits.")
        preds = logits.argmax(dim=-1)
        correct += int((preds == labels).sum().item())
        total += int(labels.size(0))

    return float(correct) / float(max(total, 1))


def train_single_task(
    task_name: str,
    processor: CLIPProcessor,
    full: bool = False,
    epochs: int = config.EPOCHS,
    batch_size: int = config.BATCH_SIZE,
    lr: float = config.LEARNING_RATE,
    seed: int = config.SEED,
    save_root: Path | None = None,
    lora_init=None,
) -> Dict[str, object]:
    """Train one vision LoRA adapter on task_name and save to {save_root}/{task_name}/.

    ``lora_init(peft_model)`` optionally overrides the default LoRA initialization.
    """
    config.set_seed(seed)
    device = config.DEVICE
    amp_dtype = config.get_amp_dtype()
    use_amp = device == "cuda" and amp_dtype in (torch.float16, torch.bfloat16)

    bundle = load_task_data(
        task_name=task_name,
        processor=processor,
        full=full,
        seed=seed,
        batch_size=batch_size,
    )

    clip_model = load_clip_model(config.MODEL_NAME, config.CACHE_DIR)
    for param in clip_model.parameters():
        param.requires_grad = False
    clip_model.to(device)
    clip_model.eval()

    # Pre-compute frozen L2-normalized class text embeddings
    text_emb = compute_text_embeddings(
        clip_model=clip_model,
        processor=processor,
        prompts=bundle.prompts,
        device=device,
    )

    # Attach LoRA ONLY to vision_model attention projections
    lora_config = LoraConfig(
        r=config.LORA_R,
        lora_alpha=config.LORA_ALPHA,
        lora_dropout=config.LORA_DROPOUT,
        target_modules=config.LORA_TARGET_MODULES,
        bias="none",
    )
    vision_lora = get_peft_model(clip_model.vision_model, lora_config)
    if lora_init is not None:
        lora_init(vision_lora)
    vision_lora.to(device)

    trainable_params = [p for p in vision_lora.parameters() if p.requires_grad]
    trainable_count = sum(p.numel() for p in trainable_params)
    total_clip_count = sum(p.numel() for p in clip_model.parameters())
    print(
        f"\n[{bundle.display_name}] Trainable LoRA params: {trainable_count:,} "
        f"/ {total_clip_count:,} ({100.0 * trainable_count / total_clip_count:.2f}%) | "
        f"train={bundle.num_train}, val={bundle.num_val}, test={bundle.num_test}, "
        f"amp={amp_dtype}"
    )

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=lr,
        weight_decay=config.WEIGHT_DECAY,
    )
    total_steps = epochs * len(bundle.train_loader)
    warmup_steps = int(config.WARMUP_RATIO * total_steps)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and amp_dtype == torch.float16))

    best_val_acc = -1.0
    best_epoch = 0
    best_lora_state: Dict[str, torch.Tensor] = {}
    history: List[Dict[str, float]] = []

    visual_projection = clip_model.visual_projection
    logit_scale = clip_model.logit_scale

    for epoch in range(1, epochs + 1):
        vision_lora.train()
        running_loss = 0.0
        steps = 0

        pbar = tqdm(
            bundle.train_loader,
            desc=f"{bundle.display_name} Epoch {epoch}/{epochs}",
            leave=False,
        )
        for images, labels in pbar:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = compute_clip_logits(
                    vision_model=vision_lora,
                    visual_projection=visual_projection,
                    logit_scale=logit_scale,
                    pixel_values=images,
                    text_emb=text_emb,
                )
                loss = F.cross_entropy(logits, labels)

            if torch.isnan(loss) or torch.isinf(loss):
                raise RuntimeError(
                    f"NaN/Inf loss encountered during {task_name} training at epoch {epoch}."
                )

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, config.MAX_GRAD_NORM)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, config.MAX_GRAD_NORM)
                optimizer.step()

            scheduler.step()
            running_loss += float(loss.item())
            steps += 1
            pbar.set_postfix(loss=f"{running_loss / steps:.4f}")

        avg_loss = running_loss / max(steps, 1)
        val_acc = evaluate_loader(
            vision_model=vision_lora,
            visual_projection=visual_projection,
            logit_scale=logit_scale,
            text_emb=text_emb,
            loader=bundle.val_loader,
            device=device,
            amp_dtype=amp_dtype,
        )
        history.append({"epoch": epoch, "train_loss": avg_loss, "val_acc": val_acc})
        print(
            f"  Epoch {epoch}/{epochs} | train_loss={avg_loss:.4f} | val_acc={val_acc * 100:.2f}%"
        )

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_lora_state = {
                k: v.detach().cpu().clone()
                for k, v in vision_lora.state_dict().items()
                if "lora_" in k
            }

    # Restore best validation LoRA weights before saving
    if best_lora_state:
        current_state = vision_lora.state_dict()
        for k, v in best_lora_state.items():
            current_state[k].copy_(v.to(current_state[k].device))

    save_dir = (save_root or config.CHECKPOINT_DIR) / task_name
    save_dir.mkdir(parents=True, exist_ok=True)
    vision_lora.save_pretrained(str(save_dir))

    meta = {
        "task_name": task_name,
        "display_name": bundle.display_name,
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "trainable_params": trainable_count,
        "num_train": bundle.num_train,
        "num_val": bundle.num_val,
        "num_test": bundle.num_test,
        "history": history,
    }
    with open(save_dir / "training_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(
        f"  Saved best adapter (epoch {best_epoch}, val_acc={best_val_acc * 100:.2f}%) -> {save_dir}"
    )

    del vision_lora, clip_model, optimizer, scheduler, scaler, text_emb, bundle, best_lora_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return meta


def train_all_tasks(
    full: bool = False,
    epochs: int = config.EPOCHS,
    batch_size: int = config.BATCH_SIZE,
    lr: float = config.LEARNING_RATE,
    seed: int = config.SEED,
    overwrite: bool = True,
) -> List[Dict[str, object]]:
    """Train and save LoRA adapters for all configured tasks sequentially."""
    config.ensure_dirs()
    processor = load_clip_processor(config.MODEL_NAME, config.CACHE_DIR)

    summaries: List[Dict[str, object]] = []
    for task_name in config.TASKS:
        save_dir = config.CHECKPOINT_DIR / task_name
        meta_path = save_dir / "training_meta.json"
        if not overwrite and (save_dir / "adapter_config.json").exists() and meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                summaries.append(json.load(f))
            print(f"[{task_name}] Existing checkpoint found, skipping training.")
            continue

        meta = train_single_task(
            task_name=task_name,
            processor=processor,
            full=full,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            seed=seed,
        )
        summaries.append(meta)

    return summaries


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CLIP ViT-B/32 vision LoRA experts.")
    parser.add_argument("--full", action="store_true", help="Use full dataset train/test splits.")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS, help="Training epochs per task.")
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE, help="Train batch size.")
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE, help="AdamW learning rate.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip tasks with checkpoints.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_all_tasks(
        full=args.full,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        overwrite=not args.skip_existing,
    )
