"""Black-box ceiling: how predictable a trace is when a flexible model may combine features
non-linearly or look at raw pixels. Not interpretable; used only as a yardstick for the formula."""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier

from src.choice_model import FitPredict
from src.data import PATCH, agent_image


def pixel_components(rows: np.ndarray, cols: np.ndarray, n: int = 30) -> np.ndarray:
    """Raw pixels of each window, compressed by a PCA fitted on the distinct windows (labels unused)."""
    image = agent_image()

    def pixels(corners: np.ndarray) -> np.ndarray:
        return np.stack([image[r : r + PATCH, c : c + PATCH].ravel() for r, c in corners])

    corners = np.stack([rows, cols], axis=1)
    pca = PCA(n, random_state=0).fit(pixels(np.unique(corners, axis=0)))
    return pca.transform(pixels(corners))


def with_step_context(X: np.ndarray) -> np.ndarray:
    """Append every feature relative to its step's mean, so a per-candidate model sees the alternatives."""
    return np.concatenate([X, X - X.mean(axis=1, keepdims=True)], axis=2)


def boosting(X: np.ndarray, chosen: np.ndarray) -> FitPredict:
    """Gradient boosting that classifies each candidate as picked or not; the step's top score wins."""
    X = with_step_context(X)
    picked = np.zeros(X.shape[:2], dtype=bool)
    picked[np.arange(len(chosen)), chosen] = True

    def fit_predict(train: np.ndarray, test: np.ndarray) -> np.ndarray:
        model = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_depth=3,
                                               min_samples_leaf=20, l2_regularization=1.0, random_state=0)
        model.fit(X[train].reshape(-1, X.shape[2]), picked[train].ravel())
        return model.predict_proba(X[test].reshape(-1, X.shape[2]))[:, 1].reshape(len(test), -1)

    return fit_predict
