"""Torch-free checks of advanced_merging.py and study_v2.py (python test_study.py).

The end-to-end test uses a SYNTHETIC evaluator: its accuracies mean nothing. It only
verifies that the pipeline runs, writes every file, and that HR-Merge is fail-closed.
"""

import math
import tempfile
from pathlib import Path

import numpy as np

import advanced_merging as am
import study_v2

rng = np.random.default_rng(0)
TASKS = ["a", "b", "c", "d"]
DISPLAY = {t: t.upper() for t in TASKS}
KEYS = ["l0.q", "l0.k"]


def rand_deltas(scale=1.0):
    return {k: scale * rng.normal(size=(12, 12)) for k in KEYS}


def test_basics():
    ds = [rand_deltas() for _ in TASKS]
    s = am.weighted_sum(ds, [1] * 4)
    assert np.allclose(s["l0.q"], sum(d["l0.q"] for d in ds))
    m = am.match_norm(ds[0], s, 0.7)
    assert math.isclose(am.frob(m), 0.7 * am.frob(s), rel_tol=1e-9)


def test_hr_weights():
    w = am.hr_weights([0.01, 0.02, 0.16, 0.03], c=1.4)
    assert math.isclose(sum(w) / 4, 1.0, rel_tol=1e-9)
    assert max(range(4), key=lambda i: w[i]) == 2           # biggest gap, biggest weight
    assert am.hr_weights([0.05] * 4, 1.4) == [1.0] * 4      # equal gaps -> uniform
    assert am.headroom_gaps([0.9, 1.0], [0.8, 1.0]) == [0.0, 0.0]  # never negative


def test_fisher_merge():
    ds = [rand_deltas() for _ in TASKS]
    ones = [{k: np.ones((12, 12)) for k in KEYS} for _ in TASKS]
    out = am.fisher_merge(ds, ones, damping=0.1)
    assert np.allclose(out["l0.q"], sum(d["l0.q"] for d in ds))  # equal Fisher -> plain sum
    f0 = [{k: np.zeros((12, 12)) for k in KEYS} for _ in TASKS]
    f0[0]["l0.q"][:] = 5.0                                        # only task 0 has signal
    out = am.fisher_merge(ds, f0, damping=0.1)
    assert np.allclose(out["l0.k"], sum(d["l0.k"] for d in ds))  # no signal -> uniform
    assert (np.abs(out["l0.q"] - 4 * ds[0]["l0.q"]).mean()
            < np.abs(out["l0.q"] - sum(d["l0.q"] for d in ds)).mean())
    n = am.normalize_fisher({k: rng.random((12, 12)) for k in KEYS})
    assert math.isclose(float(np.mean([v.mean() for v in n.values()])), 1.0, rel_tol=1e-9)


def test_statistics():
    a = {"x": rng.random(1500) < 0.9, "y": rng.random(1500) < 0.8}
    assert am.mcnemar_exact(a, a)[2] == 1.0
    d, lo, hi = am.paired_bootstrap(a, a, n_boot=500)
    assert d == 0 and lo == 0 and hi == 0
    b = {k: v.copy() for k, v in a.items()}
    b["x"][np.flatnonzero(b["x"])[:60]] = False                   # b loses 60 correct answers
    n10, n01, p = am.mcnemar_exact(a, b)
    assert (n10, n01) == (60, 0) and p < 1e-10
    d, lo, hi = am.paired_bootstrap(a, b, n_boot=2000)
    assert math.isclose(d, 100 * 60 / 1500 / 2, rel_tol=1e-9) and lo > 0


def test_end_to_end(test_sweep=True):
    experts = [rand_deltas() for _ in TASKS]
    sizes = {"val": 500, "test": 1500}
    noise = {s: {t: np.random.default_rng(i + (0 if s == "val" else 99)).random(n)
                 for i, t in enumerate(TASKS)} for s, n in sizes.items()}

    def evaluate(deltas, split, names):
        out = {}
        for t in names:
            i = TASKS.index(t)
            if deltas is None:
                p = 0.5
            else:  # synthetic: closer to expert t and moderate norm -> higher "accuracy"
                diff = am.frob(am.add(deltas, experts[i], -1.0)) / am.frob(experts[i])
                p = 0.95 - 0.25 * min(diff, 2.0)
            out[t] = noise[split][t] < p
        return out

    def ties_np(ds):
        merged = {}
        for k in KEYS:
            st = np.stack([d[k] for d in ds]); sg = np.sign(st.sum(0)); m = st * sg > 0
            merged[k] = (st * m).sum(0) / np.maximum(m.sum(0), 1)
        return merged

    fish = [{k: rng.random((12, 12)) for k in KEYS} for _ in TASKS]
    sum_op = lambda ds: am.weighted_sum(ds, [1.0] * len(ds))
    with tempfile.TemporaryDirectory() as tmp:
        frames = study_v2.run_study(
            tasks=TASKS, display=DISPLAY, evaluate=evaluate, task_deltas=experts,
            base_ops={"Task Arithmetic": lambda: sum_op(experts),
                      "TIES": lambda: ties_np(experts),
                      "Fisher": lambda: am.fisher_merge(experts, fish)},
            stage1_ops={"Task Arithmetic": sum_op, "TIES": ties_np},
            continual_ops={"Task Arithmetic": lambda k: sum_op(experts[:k]),
                           "TIES": lambda k: ties_np(experts[:k])},
            out_dir=Path(tmp), test_sweep=test_sweep, log=lambda *_: None,
        )
        for f in ["multitask_v2.csv", "hr_merge_details.csv", "gamma_sensitivity.csv",
                  "continual_v2.csv", "plot_gamma_sensitivity.png",
                  "plot_vs_task_arithmetic_ci.png", "test_predictions_correct.npz"]:
            assert (Path(tmp) / f).exists(), f
        main = frames["multitask_v2"].set_index("Method")
        val = main["Val Avg (%)"]
        for base in ("Task Arithmetic", "TIES"):
            assert val[f"{base} + HR"] >= val[base] - 1e-9       # fail-closed on validation
        assert len(frames["continual_v2"]) == 2 * len(TASKS)
        assert frames["continual_v2"].query("Step == 1")["Forgetting (%)"].eq(0).all()
        # 13 grid points per base method, same grid for all
        assert frames["gamma_sensitivity"].groupby("Method").size().eq(len(study_v2.GAMMAS)).all()
        if not test_sweep:  # exactly one test number per method: the validation-selected gamma
            assert frames["gamma_sensitivity"].groupby("Method")["Test Avg (%)"].count().eq(1).all()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    test_end_to_end(test_sweep=False)
    print("ok test_end_to_end (no test sweep)")
