"""Scripts that render the dataset into `dataset_preview/`."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.data import PREVIEW, ROOT  # noqa: E402


def save(fig: plt.Figure, relative_path: str, root: Path = PREVIEW) -> Path:
    """Save a figure under `root` (default `dataset_preview/`) and close it."""
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path.relative_to(ROOT)}")
    return path
