"""Dataset loading, deterministic splits, image transforms, and text prompt embeddings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

import config


class ConvertToRGB:
    """Top-level picklable PIL RGB converter (needed for Windows multiprocessing)."""

    def __call__(self, img: Image.Image) -> Image.Image:
        if img.mode != "RGB":
            return img.convert("RGB")
        return img


def _extract_edge_size(size_obj, default: int = 224) -> int:
    """Extract target integer size from int, dict, or transformers SizeDict."""
    if isinstance(size_obj, int):
        return size_obj
    for key in ("shortest_edge", "height", "width"):
        val = getattr(size_obj, key, None)
        if val is not None:
            return int(val)
        if hasattr(size_obj, "__getitem__"):
            try:
                val = size_obj[key]
                if val is not None:
                    return int(val)
            except (KeyError, TypeError):
                pass
    return default


def load_clip_processor(
    model_name: str = config.MODEL_NAME,
    cache_dir: Path = config.CACHE_DIR,
):
    """Load CLIPProcessor preferring local cache first for fast offline reproducibility."""
    from transformers import CLIPProcessor

    try:
        return CLIPProcessor.from_pretrained(
            model_name, cache_dir=str(cache_dir), local_files_only=True
        )
    except OSError:
        return CLIPProcessor.from_pretrained(model_name, cache_dir=str(cache_dir))


def load_clip_model(
    model_name: str = config.MODEL_NAME,
    cache_dir: Path = config.CACHE_DIR,
):
    """Load CLIPModel preferring local cache first for fast offline reproducibility."""
    from transformers import CLIPModel

    try:
        return CLIPModel.from_pretrained(
            model_name, cache_dir=str(cache_dir), local_files_only=True
        )
    except OSError:
        return CLIPModel.from_pretrained(model_name, cache_dir=str(cache_dir))


def build_clip_image_transform(processor) -> transforms.Compose:
    """Build a fast picklable torchvision transform matching CLIPProcessor preprocessing."""
    img_proc = processor.image_processor
    target_size = _extract_edge_size(img_proc.size, default=224)
    crop_cfg = getattr(img_proc, "crop_size", None)
    crop_size = _extract_edge_size(crop_cfg, default=target_size) if crop_cfg is not None else target_size

    mean = list(img_proc.image_mean)
    std = list(img_proc.image_std)

    return transforms.Compose(
        [
            ConvertToRGB(),
            transforms.Resize(
                target_size,
                interpolation=transforms.InterpolationMode.BICUBIC,
                antialias=True,
            ),
            transforms.CenterCrop(crop_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


@dataclass
class TaskDataBundle:
    """Container holding loaders and metadata for a single classification task."""

    task_name: str
    display_name: str
    class_names: List[str]
    prompts: List[str]
    train_loader: Optional[DataLoader]
    val_loader: DataLoader
    test_loader: DataLoader
    num_train: int
    num_val: int
    num_test: int


def _extract_targets(dataset) -> np.ndarray:
    """Extract integer label array without decoding image files."""
    if hasattr(dataset, "targets"):
        return np.asarray(dataset.targets, dtype=np.int64)
    if hasattr(dataset, "labels"):
        return np.asarray(dataset.labels, dtype=np.int64)
    if hasattr(dataset, "_labels"):
        return np.asarray(dataset._labels, dtype=np.int64)
    return np.asarray([dataset[i][1] for i in range(len(dataset))], dtype=np.int64)


def _stratified_sample_indices(
    indices: np.ndarray,
    targets: np.ndarray,
    num_samples: Optional[int],
    rng: np.random.Generator,
) -> np.ndarray:
    """Deterministically sample up to num_samples indices preserving class proportions."""
    if num_samples is None or num_samples >= len(indices):
        perm = rng.permutation(len(indices))
        return indices[perm]

    unique_classes = np.unique(targets)
    class_groups: List[np.ndarray] = []
    exact_quotas: List[float] = []
    total = float(len(indices))

    for cls_id in unique_classes:
        cls_mask = targets == cls_id
        cls_idx = indices[cls_mask]
        cls_idx = cls_idx[rng.permutation(len(cls_idx))]
        class_groups.append(cls_idx)
        exact_quotas.append(num_samples * (len(cls_idx) / total))

    counts = [int(np.floor(q)) for q in exact_quotas]
    # Ensure every class receives at least 1 sample if budget allows
    if num_samples >= len(unique_classes):
        for i in range(len(counts)):
            if counts[i] == 0 and len(class_groups[i]) > 0:
                counts[i] = 1

    diff = num_samples - sum(counts)
    if diff > 0:
        remainders = sorted(
            range(len(counts)),
            key=lambda i: exact_quotas[i] - counts[i],
            reverse=True,
        )
        for i in remainders:
            if diff == 0:
                break
            if counts[i] < len(class_groups[i]):
                counts[i] += 1
                diff -= 1
    elif diff < 0:
        excess = sorted(
            range(len(counts)),
            key=lambda i: counts[i] - exact_quotas[i],
            reverse=True,
        )
        for i in excess:
            if diff == 0:
                break
            if counts[i] > 1:
                counts[i] -= 1
                diff += 1

    selected = np.concatenate([grp[:cnt] for grp, cnt in zip(class_groups, counts)])
    return selected[rng.permutation(len(selected))]


def _load_raw_dataset(
    task_name: str,
    split_kind: str,
    transform: transforms.Compose,
    data_dir: Path,
) -> Tuple[object, List[str]]:
    """Download/load a torchvision dataset and return (dataset, class_names)."""
    task_root = data_dir / task_name
    task_root.mkdir(parents=True, exist_ok=True)

    if task_name == "cifar10":
        ds = datasets.CIFAR10(
            root=str(task_root),
            train=(split_kind == "train"),
            transform=transform,
            download=True,
        )
        class_names = list(ds.classes)
    elif task_name == "svhn":
        ds = datasets.SVHN(
            root=str(task_root),
            split="train" if split_kind == "train" else "test",
            transform=transform,
            download=True,
        )
        class_names = [f"digit {i}" for i in range(10)]
    elif task_name == "fashion_mnist":
        ds = datasets.FashionMNIST(
            root=str(task_root),
            train=(split_kind == "train"),
            transform=transform,
            download=True,
        )
        class_names = list(ds.classes)
    elif task_name == "oxford_pet":
        ds = datasets.OxfordIIITPet(
            root=str(task_root),
            split="trainval" if split_kind == "train" else "test",
            target_types="category",
            transform=transform,
            download=True,
        )
        class_names = list(ds.classes)
    elif task_name == "mnist":
        ds = datasets.MNIST(
            root=str(task_root),
            train=(split_kind == "train"),
            transform=transform,
            download=True,
        )
        class_names = [f"digit {i}" for i in range(10)]
    elif task_name == "cifar100":
        ds = datasets.CIFAR100(
            root=str(task_root),
            train=(split_kind == "train"),
            transform=transform,
            download=True,
        )
        class_names = list(ds.classes)
    else:
        raise ValueError(f"Unknown task_name: {task_name}")

    return ds, class_names


def load_task_data(
    task_name: str,
    processor,
    full: bool = False,
    full_test: Optional[bool] = None,
    seed: int = config.SEED,
    batch_size: int = config.BATCH_SIZE,
    eval_batch_size: int = config.EVAL_BATCH_SIZE,
    num_workers: int = config.NUM_WORKERS,
    pin_memory: bool = config.PIN_MEMORY,
    data_dir: Path = config.DATA_DIR,
    include_train: bool = True,
    persistent_workers: bool = True,
) -> TaskDataBundle:
    """Create deterministic train/val/test DataLoaders for a given task."""
    transform = build_clip_image_transform(processor)
    train_ds_raw, class_names = _load_raw_dataset(task_name, "train", transform, data_dir)
    test_ds_raw, _ = _load_raw_dataset(task_name, "test", transform, data_dir)

    rng = np.random.default_rng(seed)

    train_targets = _extract_targets(train_ds_raw)
    all_train_indices = np.arange(len(train_ds_raw), dtype=np.int64)

    val_size = min(config.VAL_SAMPLES, len(all_train_indices))
    val_indices = _stratified_sample_indices(
        all_train_indices, train_targets, num_samples=val_size, rng=rng
    )
    val_mask = np.zeros(len(all_train_indices), dtype=bool)
    val_mask[val_indices] = True

    remaining_indices = all_train_indices[~val_mask]
    remaining_targets = train_targets[~val_mask]
    train_limit = None if full else min(config.TRAIN_SAMPLES, len(remaining_indices))
    train_indices = _stratified_sample_indices(
        remaining_indices, remaining_targets, num_samples=train_limit, rng=rng
    )

    test_targets = _extract_targets(test_ds_raw)
    all_test_indices = np.arange(len(test_ds_raw), dtype=np.int64)
    use_full_test = full if full_test is None else full_test
    test_limit = None if use_full_test else min(config.TEST_SAMPLES, len(all_test_indices))
    test_indices = _stratified_sample_indices(
        all_test_indices, test_targets, num_samples=test_limit, rng=rng
    )

    train_subset = Subset(train_ds_raw, train_indices.tolist())
    val_subset = Subset(train_ds_raw, val_indices.tolist())
    test_subset = Subset(test_ds_raw, test_indices.tolist())

    use_pin = bool(pin_memory and torch.cuda.is_available())
    use_persistent = bool(persistent_workers and num_workers > 0)
    gen = torch.Generator()
    gen.manual_seed(seed)

    train_loader: Optional[DataLoader] = None
    if include_train:
        train_loader = DataLoader(
            train_subset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=use_pin,
            persistent_workers=use_persistent,
            generator=gen,
        )
    val_loader = DataLoader(
        val_subset,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin,
        persistent_workers=False,
    )
    test_loader = DataLoader(
        test_subset,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin,
        persistent_workers=use_persistent,
    )

    prompts = [config.PROMPT_TEMPLATE.format(class_name=name) for name in class_names]
    return TaskDataBundle(
        task_name=task_name,
        display_name=config.TASK_DISPLAY_NAMES[task_name],
        class_names=class_names,
        prompts=prompts,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        num_train=len(train_subset),
        num_val=len(val_subset),
        num_test=len(test_subset),
    )


@torch.no_grad()
def compute_text_embeddings(
    clip_model,
    processor,
    prompts: Sequence[str],
    device: str,
) -> torch.Tensor:
    """Compute L2-normalized frozen CLIP text embeddings for class prompts."""
    clip_model.eval()
    inputs = processor(text=list(prompts), return_tensors="pt", padding=True, truncation=True)
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)

    text_outputs = clip_model.text_model(
        input_ids=input_ids,
        attention_mask=attention_mask,
    )
    text_emb = clip_model.text_projection(text_outputs.pooler_output)
    return F.normalize(text_emb.float(), dim=-1)


def compute_clip_logits(
    vision_model,
    visual_projection,
    logit_scale: torch.Tensor,
    pixel_values: torch.Tensor,
    text_emb: torch.Tensor,
) -> torch.Tensor:
    """Zero-head CLIP classification logits = logit_scale * img_emb @ text_emb.T."""
    vision_outputs = vision_model(pixel_values=pixel_values)
    img_emb = visual_projection(vision_outputs.pooler_output)
    img_emb = F.normalize(img_emb.float(), dim=-1)
    scale = logit_scale.exp().clamp(max=100.0).float()
    return scale * (img_emb @ text_emb.t())
