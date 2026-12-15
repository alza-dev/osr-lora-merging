"""Configuration, paths, seeds, and hyperparameters for CLIP LoRA merging."""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch

# Directory layout (self-contained inside lora_model_merging/)
PROJECT_ROOT: Path = Path(__file__).resolve().parent
DATA_DIR: Path = PROJECT_ROOT / "data"
CHECKPOINT_DIR: Path = PROJECT_ROOT / "checkpoints"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
RESULTS_PAPER_DIR: Path = PROJECT_ROOT / "results_paper"
CACHE_DIR: Path = PROJECT_ROOT / "hf_cache"
MPL_CACHE_DIR: Path = PROJECT_ROOT / ".matplotlib"

os.environ.setdefault("HF_HOME", str(CACHE_DIR))
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# Reproducibility
SEED: int = 42

# Device & precision
DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"

# Base CLIP model (Zero-Head architecture)
MODEL_NAME: str = "openai/clip-vit-base-patch32"

# LoRA hyperparameters (applied ONLY to vision_model attention projections)
LORA_R: int = 16
LORA_ALPHA: int = 32
LORA_DROPOUT: float = 0.05
LORA_TARGET_MODULES: list[str] = ["q_proj", "k_proj", "v_proj", "out_proj"]

# Training hyperparameters (optimized for single 8GB VRAM GPU + 16GB RAM)
EPOCHS: int = 5
BATCH_SIZE: int = 64
EVAL_BATCH_SIZE: int = 128
NUM_WORKERS: int = 2
PIN_MEMORY: bool = True
LEARNING_RATE: float = 3e-4
WEIGHT_DECAY: float = 0.01
WARMUP_RATIO: float = 0.05
MAX_GRAD_NORM: float = 1.0

# Dataset settings and continual learning task order: 1 -> 2 -> 3 -> 4
TASKS: list[str] = ["cifar10", "svhn", "fashion_mnist", "oxford_pet"]
PAPER_TASKS: list[str] = ["cifar10", "svhn", "fashion_mnist", "oxford_pet", "mnist", "cifar100"]
TASK_DISPLAY_NAMES: dict[str, str] = {
    "cifar10": "CIFAR10",
    "svhn": "SVHN",
    "fashion_mnist": "FashionMNIST",
    "oxford_pet": "OxfordIIITPet",
    "mnist": "MNIST",
    "cifar100": "CIFAR100",
}

TRAIN_SAMPLES: int = 4000
VAL_SAMPLES: int = 500
TEST_SAMPLES: int = 1500
PROMPT_TEMPLATE: str = "a photo of a {class_name}"

# Merging hyperparameter search grids (evaluated strictly on validation split)
TASK_ARITHMETIC_LAMBDAS: list[float] = [0.3, 0.5, 0.7, 1.0]
TIES_TOPK_PERCENT: float = 20.0
TIES_LAMBDAS: list[float] = [0.3, 0.5, 0.7, 1.0, 1.2, 1.5, 2.0]
DARE_DROP_RATE: float = 0.5
DARE_TIES_LAMBDAS: list[float] = [0.3, 0.5, 0.7, 1.0, 1.2, 1.5, 2.0]
OSR_HEADROOM_BETA: float = 0.20
OSR_ORTHO_V: bool = False
OSR_LAMBDAS: list[float] = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
LAMBDA_SENSITIVITY_GRID: list[float] = [0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0]
PAPER_OSR_LAMBDAS: list[float] = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
PAPER_LAMBDA_SENSITIVITY_GRID: list[float] = [0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0]


def ensure_dirs() -> None:
    """Create project runtime directories if they do not exist."""
    for path in (DATA_DIR, CHECKPOINT_DIR, RESULTS_DIR, CACHE_DIR, MPL_CACHE_DIR):
        path.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = SEED) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_amp_dtype() -> torch.dtype:
    """Select bf16 when supported on CUDA, else fp16 on CUDA, else fp32 on CPU."""
    if torch.cuda.is_available():
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32
