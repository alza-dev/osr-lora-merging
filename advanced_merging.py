"""Framework-agnostic merging math and statistics.

Only arithmetic operators, ``.sum()`` and ``.shape`` are used on the delta arrays,
so every function works on torch tensors and on NumPy arrays (unit tests use NumPy).

References
----------
HR-Merge : Huang et al., arXiv:2611.27377 (Algorithm 1).
Fisher   : diagonal-Fisher weighted merging (Matena & Raffel, 2022), the multi-task
           analogue of HIM in M2LE (Gu et al., arXiv:2611.04931, Eq. 9).
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest

Deltas = Dict[str, object]  # layer name -> 2-D array / tensor


# --------------------------------------------------------------------------- basics
def add(a: Deltas, b: Deltas, alpha: float = 1.0) -> Deltas:
    return {k: a[k] + alpha * b[k] for k in a}


def scale(a: Deltas, s: float) -> Deltas:
    return {k: s * a[k] for k in a}


def weighted_sum(deltas_list: Sequence[Deltas], weights: Sequence[float]) -> Deltas:
    if len(deltas_list) != len(weights) or not deltas_list:
        raise ValueError("deltas_list and weights must be non-empty and equally long")
    out = scale(deltas_list[0], float(weights[0]))
    for d, w in zip(deltas_list[1:], weights[1:]):
        out = add(out, d, float(w))
    return out


def frob(d: Deltas) -> float:
    return math.sqrt(sum(float((v * v).sum()) for v in d.values()))


def match_norm(merged: Deltas, reference: Deltas, gamma: float) -> Deltas:
    """Rescale ``merged`` so that ||merged|| = gamma * ||reference||.

    With reference = plain sum of task deltas, every method is compared at the same
    update magnitude, so one common grid of gamma is a fair search for all of them
    (gamma = 1 has the size of Task Arithmetic at lambda = 1).
    """
    n = frob(merged)
    if n == 0.0:
        return merged
    return scale(merged, gamma * frob(reference) / n)


# --------------------------------------------------------------------------- HR-Merge
def headroom_gaps(merged_val: Sequence[float], expert_val: Sequence[float]) -> List[float]:
    """g_t = max(0, 1 - A_t(merged) / A_t(expert))  (HR-Merge Eq. 3)."""
    return [max(0.0, 1.0 - m / max(e, 1e-8)) for m, e in zip(merged_val, expert_val)]


def hr_weights(gaps: Sequence[float], c: float) -> List[float]:
    """w = T * softmax(g / (c * std(g)))  (HR-Merge Eq. 14-15). Mean weight is 1."""
    g = np.asarray(gaps, dtype=np.float64)
    tau = c * float(g.std())
    if tau <= 1e-12:
        return [1.0] * len(g)
    z = g / tau
    p = np.exp(z - z.max())
    p /= p.sum()
    return [float(len(g) * x) for x in p]


def weighted_residuals(
    deltas_list: Sequence[Deltas], stage0: Deltas, weights: Sequence[float]
) -> List[Deltas]:
    """w_t * (Delta_t - alpha0 * Delta0); ``stage0`` is the already-scaled base merge."""
    return [scale(add(d, stage0, -1.0), float(w)) for d, w in zip(deltas_list, weights)]


# --------------------------------------------------------------------------- Fisher
def normalize_fisher(fisher: Deltas) -> Deltas:
    """Divide by the global mean.

    Needed here because the experts end at very different train losses (CIFAR10 about
    100x lower than SVHN), so raw Fisher magnitudes would mostly reflect the loss level.
    """
    total = sum(float(v.sum()) for v in fisher.values())
    count = sum(math.prod(v.shape) for v in fisher.values())
    mean = total / max(count, 1)
    return fisher if mean <= 0 else scale(fisher, 1.0 / mean)


def fisher_merge(
    deltas_list: Sequence[Deltas], fishers: Sequence[Deltas], damping: float = 0.1
) -> Deltas:
    """Element-wise Fisher-weighted merge, on the same scale as a plain sum.

    Delta = T * sum_t (F_t + eps) * Delta_t / sum_t (F_t + eps)
    Where no task has Fisher signal this falls back to the uniform average.
    """
    T = len(deltas_list)
    out: Deltas = {}
    for k in deltas_list[0]:
        num = (fishers[0][k] + damping) * deltas_list[0][k]
        den = fishers[0][k] + damping
        for d, f in zip(deltas_list[1:], fishers[1:]):
            num = num + (f[k] + damping) * d[k]
            den = den + (f[k] + damping)
        out[k] = T * num / den
    return out


# --------------------------------------------------------------------------- statistics
Correct = Dict[str, np.ndarray]  # task -> boolean array (one entry per example)


def accuracies(correct: Correct) -> Dict[str, float]:
    return {t: float(np.mean(v)) for t, v in correct.items()}


def paired_bootstrap(
    a: Correct, b: Correct, n_boot: int = 10000, seed: int = 42
) -> Tuple[float, float, float]:
    """95% CI of mean-over-tasks accuracy(a) - accuracy(b), resampling within task.

    Returns (difference, ci_low, ci_high) in percentage points.
    """
    rng = np.random.default_rng(seed)
    boot = np.zeros(n_boot)
    point = 0.0
    for t in a:
        d = a[t].astype(np.int8) - b[t].astype(np.int8)  # -1 / 0 / +1 per example
        n = d.size
        point += d.mean()
        probs = np.array([(d == -1).mean(), (d == 0).mean(), (d == 1).mean()])
        counts = rng.multinomial(n, probs / probs.sum(), size=n_boot)
        boot += (counts[:, 2] - counts[:, 0]) / n
    T = len(a)
    lo, hi = np.percentile(boot / T, [2.5, 97.5])
    return 100 * point / T, 100 * float(lo), 100 * float(hi)


def mcnemar_exact(a: Correct, b: Correct) -> Tuple[int, int, float]:
    """Pooled exact McNemar test. Returns (only_a_correct, only_b_correct, p_value)."""
    n10 = int(sum((a[t] & ~b[t]).sum() for t in a))
    n01 = int(sum((~a[t] & b[t]).sum() for t in a))
    if n10 + n01 == 0:
        return n10, n01, 1.0
    return n10, n01, float(binomtest(n10, n10 + n01, 0.5).pvalue)
