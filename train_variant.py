"""OPTIONAL: retrain the 4 adapters into a NEW folder (the old checkpoints are not touched).

The original adapters all share (almost) the same lora_A matrix, because every task was
trained after set_seed(42) and lora_A barely moves from its random initialization. Two
variants test what that shared initialization does to merging:

  --init seed   independent random lora_A per task (control experiment)
  --init osrm   OSRM (Zhang & Zhou, arXiv:2505.22934): lora_A_t = the r eigenvectors with
                the SMALLEST variance of the input features of the OTHER tasks, so the
                adapter of task t reads almost nothing that other tasks' data contains.

Then evaluate with:  python run_v2.py --ckpt-dir checkpoints_osrm --out results_osrm
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import config

import torch

from datasets_utils import load_clip_model, load_clip_processor, load_task_data
from train_loras import train_single_task


@torch.no_grad()
def input_gram(task, processor, n_images, device):
    """Uncentered second-moment matrix of the inputs of every target linear layer."""
    clip = load_clip_model().to(device).eval()
    bundle = load_task_data(task, processor, batch_size=25, num_workers=0,
                            persistent_workers=False)
    grams, hooks = {}, []

    def make_hook(name):
        def hook(_module, inputs):
            x = inputs[0].reshape(-1, inputs[0].shape[-1]).float()
            g = (x.T @ x).double().cpu() / x.shape[0]
            grams[name] = grams.get(name, 0) + g
        return hook

    for name, module in clip.vision_model.named_modules():
        if name.split(".")[-1] in config.LORA_TARGET_MODULES and "encoder.layers" in name:
            hooks.append(module.register_forward_pre_hook(make_hook(name)))
    seen = 0
    for images, _ in bundle.train_loader:
        clip.vision_model(pixel_values=images.to(device))
        seen += images.shape[0]
        if seen >= n_images:
            break
    for h in hooks:
        h.remove()
    n_batches = math.ceil(seen / 25)
    del clip
    return {k: v / n_batches for k, v in grams.items()}


def peft_layer_name(name: str) -> str:
    return name[len("base_model.model."):] if name.startswith("base_model.model.") else name


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--init", choices=["seed", "osrm"], required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--tasks", nargs="+", default=None)
    ap.add_argument("--k", type=int, default=100, help="images per other task for OSRM")
    args = ap.parse_args()
    out = args.out or config.PROJECT_ROOT / f"checkpoints_{args.init}"
    tasks = list(args.tasks or config.TASKS)
    device = config.DEVICE
    processor = load_clip_processor()

    grams = {}
    if args.init == "osrm":
        for t in tasks:
            print(f"collecting input features for {t} ...")
            grams[t] = input_gram(t, processor, args.k, device)

    for idx, task in enumerate(tasks):
        if args.init == "seed":
            def init(peft_model, idx=idx):
                torch.manual_seed(1000 + idx)
                for module in peft_model.modules():
                    if hasattr(module, "lora_A") and "default" in module.lora_A:
                        torch.nn.init.kaiming_uniform_(module.lora_A["default"].weight, a=math.sqrt(5))
        else:
            def init(peft_model, task=task):
                for name, module in peft_model.named_modules():
                    if hasattr(module, "lora_A") and "default" in module.lora_A:
                        key = peft_layer_name(name)
                        s = sum(grams[o][key] for o in tasks if o != task)
                        _, vecs = torch.linalg.eigh(s)  # ascending eigenvalues
                        weight = module.lora_A["default"].weight
                        weight.data.copy_(vecs[:, : weight.shape[0]].T.to(weight.dtype))
        train_single_task(task, processor, save_root=out, lora_init=init)

if __name__ == "__main__":
    main()
