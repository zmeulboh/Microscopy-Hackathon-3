"""Simple, interpretable descriptors of a single patch."""

from collections.abc import Callable

import numpy as np


def _gradient_magnitude(p: np.ndarray) -> np.ndarray:
    gy, gx = np.gradient(p)
    return np.hypot(gx, gy)


def _laplacian(p: np.ndarray) -> np.ndarray:
    return p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4 * p[1:-1, 1:-1]


def _entropy(p: np.ndarray, bins: int = 16) -> float:
    counts, _ = np.histogram(p, bins=bins, range=(0, 1))
    probs = counts[counts > 0] / counts.sum()
    return float(-(probs * np.log2(probs)).sum())


FEATURES: dict[str, Callable[[np.ndarray], float]] = {
    "mean": lambda p: p.mean(),
    "std": lambda p: p.std(),
    "min": lambda p: p.min(),
    "max": lambda p: p.max(),
    "contrast": lambda p: np.percentile(p, 95) - np.percentile(p, 5),
    "gradient": lambda p: _gradient_magnitude(p).mean(),
    "edge_density": lambda p: (_gradient_magnitude(p) > 0.05).mean(),
    "laplacian_var": lambda p: _laplacian(p).var(),
    "entropy": _entropy,
}


def describe(patch: np.ndarray) -> dict[str, float]:
    """All features of one patch."""
    p = np.asarray(patch, dtype=np.float64)
    return {name: float(f(p)) for name, f in FEATURES.items()}
