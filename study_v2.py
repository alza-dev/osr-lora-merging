"""Experiment logic for the v2 study. Torch-free: model evaluation is injected.

``evaluate(deltas, split, tasks)`` must return {task: bool ndarray}, one entry per
example and in a fixed order (``deltas=None`` means the base CLIP model).
All hyperparameters are chosen on the validation split only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import advanced_merging as am

# One grid for every base method: merged update norm relative to the plain sum.
GAMMAS = [0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0, 1.1, 1.25, 1.4]
C_GRID = [0.3, 1.4, 2.4]  # HR-Merge temperature constants used in the paper
ALPHA1_GRID = [0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0]
HR_MARGIN = 0.0005  # HR-Merge keeps alpha1 > 0 only if validation improves by 0.05 point
REFERENCE = "Task Arithmetic"


def run_study(
    *,
    tasks: Sequence[str],
    display: Dict[str, str],
    evaluate: Callable,
    task_deltas: List[dict],
    base_ops: Dict[str, Callable[[], dict]],
    stage1_ops: Dict[str, Callable[[List[dict]], dict]],
    continual_ops: Dict[str, Callable[[int], dict]],
    out_dir: Path,
    test_sweep: bool = True,
    log: Callable[[str], None] = print,
) -> Dict[str, pd.DataFrame]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = list(tasks)
    T = len(tasks)
    plain_sum = am.weighted_sum(task_deltas, [1.0] * T)

    experts_val, experts_test = {}, {}
    for i, t in enumerate(tasks):
        experts_val[t] = evaluate(task_deltas[i], "val", [t])[t]
        experts_test[t] = evaluate(task_deltas[i], "test", [t])[t]
    a_val = am.accuracies(experts_val)
    a_test = am.accuracies(experts_test)

    def mean_acc(correct) -> float:
        return float(np.mean([v.mean() for v in correct.values()]))

    def norm_score(correct) -> float:
        return float(np.mean([correct[t].mean() / a_val[t] for t in correct]))

    # ------------------------------------------------ fixed references
    final: Dict[str, dict] = {}  # method -> {"test": correct, "gamma": str, "val": float}
    for name, deltas in (
        ("Zero-Shot CLIP", None),
        ("Simple Averaging", am.scale(plain_sum, 1.0 / T)),
    ):
        final[name] = {
            "test": evaluate(deltas, "test", tasks),
            "gamma": "-",
            "val": mean_acc(evaluate(deltas, "val", tasks)),
        }
    final["LoRA Experts"] = {"test": experts_test, "gamma": "-", "val": mean_acc(experts_val)}

    # ------------------------------------------------ base methods, common gamma grid
    chosen: Dict[str, dict] = {}
    sensitivity = []
    for name, build in base_ops.items():
        unscaled = build()
        best = None
        rows_here = []
        for g in GAMMAS:
            cand = am.match_norm(unscaled, plain_sum, g)
            val = evaluate(cand, "val", tasks)
            # test accuracy is only reported (sensitivity plot), never used to select
            test = evaluate(cand, "test", tasks) if test_sweep else None
            row = {"Method": name, "Gamma": g, "Val Avg (%)": 100 * mean_acc(val),
                   "Test Avg (%)": 100 * mean_acc(test) if test is not None else np.nan}
            rows_here.append(row)
            sensitivity.append(row)
            if best is None or mean_acc(val) > best["val"]:
                best = {"val": mean_acc(val), "gamma": g, "deltas": cand,
                        "test": test, "val_correct": val, "row": row}
        if best["test"] is None:
            best["test"] = evaluate(best["deltas"], "test", tasks)
            best["row"]["Test Avg (%)"] = 100 * mean_acc(best["test"])
        chosen[name] = best
        final[name] = {"test": best["test"], "gamma": f"{best['gamma']:.2f}", "val": best["val"]}
        log(f"[{name}] gamma={best['gamma']:.2f} val={100 * best['val']:.2f}% "
            f"test={100 * mean_acc(best['test']):.2f}%")

    # ------------------------------------------------ HR-Merge wrapper (two stages)
    hr_rows = []
    for name, stage1 in stage1_ops.items():
        base = chosen[name]
        val_acc = am.accuracies(base["val_correct"])
        gaps = am.headroom_gaps([val_acc[t] for t in tasks], [a_val[t] for t in tasks])
        base_score = norm_score(base["val_correct"])
        best = {"score": base_score, "alpha1": 0.0, "c": None, "w": [1.0] * T,
                "deltas": base["deltas"], "val": base["val"]}
        seen_weights = set()
        for c in C_GRID:
            w = am.hr_weights(gaps, c)
            key = tuple(np.round(w, 6))
            if key in seen_weights:
                continue
            seen_weights.add(key)
            delta1 = stage1(am.weighted_residuals(task_deltas, base["deltas"], w))
            for alpha1 in ALPHA1_GRID:
                cand = am.add(base["deltas"], delta1, alpha1)
                val = evaluate(cand, "val", tasks)
                score = norm_score(val)
                if score > best["score"] and score >= base_score + HR_MARGIN:
                    best = {"score": score, "alpha1": alpha1, "c": c, "w": w,
                            "deltas": cand, "val": mean_acc(val)}
        test = base["test"] if best["alpha1"] == 0.0 else evaluate(best["deltas"], "test", tasks)
        final[f"{name} + HR"] = {
            "test": test, "gamma": f"{base['gamma']:.2f}", "val": best["val"], "base": name,
        }
        row = {"Base": name, "c": best["c"], "alpha1": best["alpha1"],
               "Val norm base (%)": 100 * base_score, "Val norm +HR (%)": 100 * best["score"]}
        for t, g, w in zip(tasks, gaps, best["w"]):
            row[f"gap {display[t]}"] = round(g, 4)
            row[f"w {display[t]}"] = round(w, 3)
        hr_rows.append(row)
        log(f"[{name} + HR] alpha1={best['alpha1']} c={best['c']} "
            f"test={100 * mean_acc(test):.2f}%")

    # ------------------------------------------------ tables + significance
    rows = []
    reference = final[REFERENCE]["test"]
    for name, res in final.items():
        test = res["test"]
        acc = am.accuracies(test)
        row = {"Method": name}
        row.update({display[t]: round(100 * acc[t], 2) for t in tasks})
        row["Average (%)"] = round(100 * np.mean(list(acc.values())), 2)
        row["Normalized (%)"] = round(100 * np.mean([acc[t] / a_test[t] for t in tasks]), 2)
        row["Worst task norm (%)"] = round(100 * min(acc[t] / a_test[t] for t in tasks), 2)
        row["Gamma"] = res["gamma"]
        row["Val Avg (%)"] = round(100 * res["val"], 2)
        if name not in (REFERENCE, "Zero-Shot CLIP", "LoRA Experts"):
            diff, lo, hi = am.paired_bootstrap(test, reference)
            row["vs TA (pp)"] = round(diff, 2)
            row["CI95 low"], row["CI95 high"] = round(lo, 2), round(hi, 2)
            row["McNemar p (pooled)"] = float(f"{am.mcnemar_exact(test, reference)[2]:.3g}")
        if "base" in res:
            diff, lo, hi = am.paired_bootstrap(test, final[res["base"]]["test"])
            row["vs own base (pp)"] = round(diff, 2)
            row["base CI95 low"], row["base CI95 high"] = round(lo, 2), round(hi, 2)
        rows.append(row)
    df_main = pd.DataFrame(rows)

    # ------------------------------------------------ continual merging
    cont_rows = []
    for name, build in continual_ops.items():
        history: List[Dict[str, float]] = []
        for k in range(1, T + 1):
            seen = tasks[:k]
            ref = am.weighted_sum(task_deltas[:k], [1.0] * k)
            unscaled = build(k)
            best = None
            for g in GAMMAS:
                cand = am.match_norm(unscaled, ref, g)
                score = mean_acc(evaluate(cand, "val", seen))
                if best is None or score > best[0]:
                    best = (score, g, cand)
            acc = am.accuracies(evaluate(best[2], "test", seen))
            forget = [
                max(0.0, max(h[t] for h in history if t in h) - acc[t])
                for t in seen[:-1]
            ]
            history.append(acc)
            row = {"Method": name, "Step": k, "Gamma": best[1]}
            row.update({display[t]: round(100 * acc[t], 2) if t in acc else np.nan for t in tasks})
            row["Average (%)"] = round(100 * np.mean(list(acc.values())), 2)
            row["Forgetting (%)"] = round(100 * float(np.mean(forget)), 2) if forget else 0.0
            cont_rows.append(row)
        log(f"[continual] {name} done")

    frames = {
        "multitask_v2": df_main,
        "hr_merge_details": pd.DataFrame(hr_rows),
        "gamma_sensitivity": pd.DataFrame(sensitivity),
        "continual_v2": pd.DataFrame(cont_rows),
    }
    for stem, df in frames.items():
        df.to_csv(out_dir / f"{stem}.csv", index=False)
    np.savez_compressed(
        out_dir / "test_predictions_correct.npz",
        **{f"{m}|{t}": v for m, res in final.items() for t, v in res["test"].items()},
    )
    _plot_sensitivity(frames["gamma_sensitivity"], chosen, out_dir / "plot_gamma_sensitivity.png")
    _plot_ci(df_main, out_dir / "plot_vs_task_arithmetic_ci.png")
    return frames


def _plot_sensitivity(df: pd.DataFrame, chosen: Dict[str, dict], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True)
    for ax, col in zip(axes, ("Val Avg (%)", "Test Avg (%)")):
        for name, sub in df.groupby("Method", sort=False):
            line, = ax.plot(sub["Gamma"], sub[col], marker="o", markersize=4, label=name)
            g = chosen[name]["gamma"]
            y = float(sub.loc[sub["Gamma"] == g, col].iloc[0])
            ax.scatter([g], [y], s=110, facecolors="none", edgecolors=line.get_color())
        ax.set_title(col)
        ax.set_xlabel(r"$\gamma$ = ||merged|| / ||sum of deltas||")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Average accuracy (%)")
    axes[1].legend(fontsize=8)
    fig.suptitle("Same update-norm grid for all methods (circle = chosen on validation)")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def _plot_ci(df: pd.DataFrame, path: Path) -> None:
    sub = df.dropna(subset=["vs TA (pp)"])
    sub = sub[sub["Method"] != "Simple Averaging"]
    y = np.arange(len(sub))
    fig, ax = plt.subplots(figsize=(8.5, 0.45 * len(sub) + 1.5))
    ax.errorbar(
        sub["vs TA (pp)"], y,
        xerr=[sub["vs TA (pp)"] - sub["CI95 low"], sub["CI95 high"] - sub["vs TA (pp)"]],
        fmt="o", capsize=3, color="#16a085",
    )
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_yticks(y, sub["Method"])
    ax.invert_yaxis()
    ax.set_xlabel("Average test accuracy minus Task Arithmetic (pp), 95% paired bootstrap CI")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
