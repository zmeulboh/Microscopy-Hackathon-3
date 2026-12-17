"""Softmax choice model (conditional logit) and honest evaluation of choice predictions.

The agent picks candidate i of a step with probability exp(w·xᵢ) / Σⱼ exp(w·xⱼ). The weights w are
the reward function: a positive weight means the agent prefers higher values of that feature.
Arrays are shaped (steps, candidates, features); `chosen` holds the picked candidate per step.
"""

from collections.abc import Callable

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.model_selection import KFold

FitPredict = Callable[[np.ndarray, np.ndarray], np.ndarray]
"""Takes (train_steps, test_steps), fits on the train steps, returns scores for the test steps."""


def fit_weights(X: np.ndarray, chosen: np.ndarray, penalty: float = 1.0) -> np.ndarray:
    """Maximum-likelihood weights with an L2 penalty that keeps them finite on few decisions."""
    steps = np.arange(len(chosen))
    picked = X[steps, chosen]

    def loss(w: np.ndarray) -> tuple[float, np.ndarray]:
        scores = X @ w
        log_p = scores - logsumexp(scores, axis=1, keepdims=True)
        expected = np.einsum("sc,scf->sf", np.exp(log_p), X)
        nll = -log_p[steps, chosen].sum() + 0.5 * penalty * w @ w
        return nll, -(picked - expected).sum(axis=0) + penalty * w

    return minimize(loss, np.zeros(X.shape[2]), jac=True, method="L-BFGS-B").x


def bootstrap_weights(X: np.ndarray, chosen: np.ndarray, penalty: float = 1.0,
                      n: int = 200, seed: int = 0) -> np.ndarray:
    """Weights refitted on steps resampled with replacement, shape (n, features)."""
    rng = np.random.default_rng(seed)
    samples = (rng.integers(0, len(chosen), len(chosen)) for _ in range(n))
    return np.array([fit_weights(X[s], chosen[s], penalty) for s in samples])


def formula(X: np.ndarray, chosen: np.ndarray, penalty: float = 1.0) -> FitPredict:
    return lambda train, test: X[test] @ fit_weights(X[train], chosen[train], penalty)


def best_single_feature(values: np.ndarray, chosen: np.ndarray, names: list[str],
                        picked_names: list[str]) -> FitPredict:
    """Pick the highest (or lowest) value of the one feature that works best on the train steps.

    The feature chosen in each fold is appended to `picked_names`.
    """
    options = [(sign, j) for j in range(values.shape[2]) for sign in (1, -1)]

    def fit_predict(train: np.ndarray, test: np.ndarray) -> np.ndarray:
        hits = [pick_metrics(sign * values[train, :, j], chosen[train])["top1"].mean() for sign, j in options]
        sign, j = options[int(np.argmax(hits))]
        picked_names.append(f"{names[j]} {'↑' if sign > 0 else '↓'}")
        return sign * values[test, :, j]

    return fit_predict


def pick_metrics(scores: np.ndarray, chosen: np.ndarray) -> dict[str, np.ndarray]:
    """Per step: top-1 and top-3 hit and rank (1 = best) of the picked candidate.

    Ties are broken at random, in expectation: a pick tied with two others at the top counts 1/3.
    """
    own = scores[np.arange(len(chosen)), chosen][:, None]
    higher = (scores > own).sum(axis=1)
    tied = (scores == own).sum(axis=1)  # includes the picked candidate itself
    return {
        "top1": np.where(higher == 0, 1 / tied, 0.0),
        "top3": np.clip((3 - higher) / tied, 0, 1),
        "rank": higher + (tied + 1) / 2,
    }


def cross_validate(fit_predict: FitPredict, n_steps: int, folds: int = 5, repeats: int = 3) -> np.ndarray:
    """Out-of-fold scores from repeated k-fold over steps, shape (repeats, steps, candidates)."""
    runs = []
    for seed in range(repeats):
        parts = {}
        for train, test in KFold(folds, shuffle=True, random_state=seed).split(np.arange(n_steps)):
            parts |= dict(zip(test, fit_predict(train, test)))
        runs.append(np.stack([parts[s] for s in range(n_steps)]))
    return np.stack(runs)


def cv_metrics(oof_scores: np.ndarray, chosen: np.ndarray) -> dict[str, np.ndarray]:
    """Per-step metrics averaged over the cross-validation repeats."""
    per_repeat = [pick_metrics(scores, chosen) for scores in oof_scores]
    return {key: np.mean([m[key] for m in per_repeat], axis=0) for key in per_repeat[0]}


def interval(per_step: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean and 95 % bootstrap interval over steps."""
    rng = np.random.default_rng(seed)
    means = per_step[rng.integers(0, len(per_step), (n, len(per_step)))].mean(axis=1)
    return per_step.mean(), *np.percentile(means, [2.5, 97.5])
