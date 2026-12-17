# Project structure

| Path | Purpose |
|---|---|
| `README.md` | Project overview and challenge summary. |
| `requirements.txt` | Python dependencies. |
| `dataset/` | Original organizer data, kept unchanged: AFM scan (`scan_main_0000.ibw`), 3 GPT traces, 7 simulated traces (`.pkl`). |
| `task/` | Organizer materials: challenge brief, introduction, starter notebook. |
| `src/data.py` | Loading the scan, traces, and the candidate table (location of every candidate in the scan). |
| `src/features.py` | Interpretable per-patch features: generic, walls, stripes, flatness, composition (Amplitude2 only). |
| `src/feature_table.py` | One table of every candidate × every feature, incl. controls, history and unseen-channel context; feature groups. |
| `src/choice_model.py` | Softmax choice model (the reward formula), tie-aware metrics, repeated cross-validation. |
| `src/ceiling.py` | Black-box ceiling: gradient boosting on features or raw-pixel PCA components. |
| `src/fit_models.py` | Runs formula, baselines and ceiling for all traces → `results/`. `python -m src.fit_models` (~5 min). |
| `results/` | Model outputs: `accuracy.*`, `weights.*`, `misses_gpt_*.png`, `summary.md`. |
| `src/visualization/` | Scripts that render `dataset_preview/`. Run from repo root: `python -m src.visualization.<script>`. |
| `src/visualization/preview_main_scan.py` | → `scan/`: all 6 channels with histograms, 16-bit Amplitude2 PNG. |
| `src/visualization/preview_candidates.py` | → `candidates/`: candidate positions CSV, example steps and all winners per trace. |
| `src/visualization/preview_trajectories.py` | → `trajectories/`: selected paths, selection density (all runs; GPT 0 and GPT 1 alone), offered-window density (one per candidate pool), selected/offered ratio maps. |
| `src/visualization/preview_patch_stats.py` | → `stats/` + `summary.md`: feature table, winner percentile heatmap, single-feature accuracy, distributions, correlation, feature examples, wall detection check, trace overlap. |
| `dataset_preview/` | Generated, human-readable view of the dataset (outputs of the scripts above). |
| `docs/logs/development.md` | Dated log of everything we did: code, generated outputs, setup. |
| `docs/logs/experiments.md` | Dated log of analysis attempts (hypotheses, features, models) and their outcome. |
| `docs/project/structure.md` | This file. |
| `docs/research/` | Key findings: `results.md` (numbers), `conclusions.md` (interpretation). |

## Logic

- Inputs (`dataset/`, `task/`) are never edited; everything we produce lives in `src/`, `dataset_preview/` or `docs/`.
- `src/data.py`, `src/features.py`, `src/feature_table.py` are shared building blocks; scripts in `src/visualization/` only render the data, `src/fit_models.py` produces model results.
- `dataset_preview/` is fully reproducible from the scripts.
- `logs/` is a quick working memory; `research/` holds only the findings worth presenting.
