"""Describe selected vs. offered candidates with simple numbers.

- `stats/features.csv`: every candidate with its patch features, per-channel means at its
  location, and spatial context known before the decision (distance to previous pick etc.).
- `stats/winner_percentile.png`: where the selected candidate ranks within its step for each
  feature (0.5 = no preference, 1 = always the highest, 0 = always the lowest).
- `stats/feature_distributions.png`: feature values of selected vs. all candidates.
- `stats/trace_overlap.png`: how many steps two traces were offered the identical candidate set.
- `summary.md`: one line per trace.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import CHANNELS, PATCH, PREVIEW, ROOT, TRACES, candidate_table, load_scan, load_trace
from src.features import FEATURES, describe
from src.visualization import save

CHANNEL_FEATURES = [f"{name}_mean" for name in CHANNELS]
CONTEXT_FEATURES = ["dist_prev", "dist_nearest_visited", "dist_center"]
ALL_FEATURES = list(FEATURES) + CHANNEL_FEATURES + CONTEXT_FEATURES


def add_patch_features(table: pd.DataFrame) -> pd.DataFrame:
    patches = [p for name in TRACES for decision in load_trace(name) for p in decision["patches"]]
    return pd.concat([table, pd.DataFrame([describe(p) for p in patches])], axis=1)


def add_channel_features(table: pd.DataFrame) -> pd.DataFrame:
    scan = load_scan()
    for name in CHANNELS:
        channel = scan[name]
        table[f"{name}_mean"] = [
            channel[r : r + PATCH, c : c + PATCH].mean() for r, c in zip(table["row"], table["col"])
        ]
    return table


def add_context_features(table: pd.DataFrame) -> pd.DataFrame:
    """Spatial features that use only selections made before the current step."""
    center = (256 - PATCH) / 2
    table["dist_center"] = np.hypot(table["row"] - center, table["col"] - center)
    table["dist_prev"] = np.nan
    table["dist_nearest_visited"] = np.nan
    for name in TRACES:
        in_trace = table["trace"] == name
        visited = table[in_trace & table["selected"]].sort_values("step")[["row", "col"]].to_numpy()
        for step in range(1, len(visited)):
            mask = in_trace & (table["step"] == step)
            here = table.loc[mask, ["row", "col"]].to_numpy()[:, None, :]
            dists = np.hypot(*(here - visited[None, :step]).transpose(2, 0, 1))
            table.loc[mask, "dist_prev"] = dists[:, -1]
            table.loc[mask, "dist_nearest_visited"] = dists.min(axis=1)
    return table


def winner_percentiles(table: pd.DataFrame) -> pd.DataFrame:
    """Mean within-step percentile rank of the selected candidate, per trace and feature."""
    ranks = table.groupby(["trace", "step"])[ALL_FEATURES].rank(pct=True)
    ranks = (ranks - 1 / 20) / (1 - 1 / 20)  # map ranks 1..20 onto 0..1
    return ranks[table["selected"]].groupby(table["trace"]).mean().loc[list(TRACES)]


def plot_percentiles(percentiles: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(14, 5))
    shown = ax.imshow(percentiles, cmap="RdBu_r", vmin=0, vmax=1)
    ax.set_xticks(range(len(percentiles.columns)), percentiles.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(percentiles)), percentiles.index)
    for (i, j), value in np.ndenumerate(percentiles.to_numpy()):
        ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(shown, ax=ax, label="mean percentile of selected candidate")
    ax.set_title("Where does the selected candidate rank within its step? (0.5 = random)")
    return fig


def plot_distributions(table: pd.DataFrame) -> plt.Figure:
    features = list(FEATURES) + CONTEXT_FEATURES
    fig, axes = plt.subplots(len(features), len(TRACES), figsize=(2 * len(TRACES), 1.5 * len(features)))
    for j, name in enumerate(TRACES):
        rows = table[table["trace"] == name]
        for i, feature in enumerate(features):
            ax = axes[i, j]
            values = rows[feature].dropna()
            bins = np.linspace(values.min(), values.max(), 25)
            ax.hist(values, bins=bins, density=True, color="lightgray")
            ax.hist(values[rows["selected"]], bins=bins, density=True, histtype="step", color="red")
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(name.replace("_decision_trace", ""), fontsize=8)
            if j == 0:
                ax.set_ylabel(feature, fontsize=8)
    fig.suptitle("Feature distributions: all candidates (gray) vs. selected (red)")
    return fig


def candidate_sets(table: pd.DataFrame) -> dict[str, list[frozenset]]:
    return {
        name: [frozenset(zip(g["row"], g["col"])) for _, g in rows.groupby("step")]
        for name, rows in table.groupby("trace")
    }


def plot_overlap(sets: dict[str, list[frozenset]]) -> plt.Figure:
    shared = np.array([[sum(a == b for a, b in zip(sets[x], sets[y])) for y in TRACES] for x in TRACES])
    labels = [t.replace("_decision_trace", "") for t in TRACES]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(shared, cmap="viridis")
    ax.set_xticks(range(len(TRACES)), labels, rotation=60, ha="right")
    ax.set_yticks(range(len(TRACES)), labels)
    for (i, j), value in np.ndenumerate(shared):
        ax.text(j, i, value, ha="center", va="center", color="white", fontsize=8)
    ax.set_title("Steps with the identical candidate set (same step index)")
    return fig


def summary(table: pd.DataFrame, sets: dict[str, list[frozenset]]) -> str:
    lines = [
        "# Dataset summary",
        "",
        "| trace | steps | unique selected positions | unique offered positions "
        "| mean step distance (px) | score values | selected-index counts (0–19) |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in TRACES:
        rows = table[table["trace"] == name]
        chosen = rows[rows["selected"]].sort_values("step")
        steps = np.hypot(np.diff(chosen["row"]), np.diff(chosen["col"])).mean()
        scores = ", ".join(f"{s:g}" for s in sorted(chosen["score"].dropna().unique()))
        counts = np.bincount(chosen["candidate"], minlength=20)
        lines.append(
            f"| {name} | {len(sets[name])} | {len(set(zip(chosen['row'], chosen['col'])))} "
            f"| {len(set().union(*sets[name]))} | {steps:.1f} | {scores or '—'} | {' '.join(map(str, counts))} |"
        )
    identical = [t for t in TRACES if sets[t] == sets[TRACES[0]]]
    lines += [
        "",
        f"- Identical candidate sets at every step: {', '.join(identical)}.",
        "- Every candidate patch is an exact 20×20 crop of the min-max normalized Amplitude2 image.",
        "- `position` in the traces = (col + 10, row + 10) of the patch's top-left corner (its centre).",
        "- Candidate locations: `candidates/candidate_positions.csv`.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    table = add_context_features(add_channel_features(add_patch_features(candidate_table())))
    path = PREVIEW / "stats" / "features.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    print(f"Saved {path.relative_to(ROOT)}")

    save(plot_percentiles(winner_percentiles(table)), "stats/winner_percentile.png")
    save(plot_distributions(table), "stats/feature_distributions.png")
    sets = candidate_sets(table)
    save(plot_overlap(sets), "stats/trace_overlap.png")

    path = PREVIEW / "summary.md"
    path.write_text(summary(table, sets), encoding="utf-8")
    print(f"Saved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
