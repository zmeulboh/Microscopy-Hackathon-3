# Development log

- 2026-12-16 – Added organizer dataset (`dataset/`) and task materials (`task/`).
- 2026-12-16 – Created `dataset_preview/scan_main_0000_amplitude2.png` (Amplitude2 channel, 16-bit) with the export script.
- 2026-12-16 – Refactored the export script into `src/visualization/preview_main_scan.py`.
- 2026-12-16 – Set up `docs/` (logs, project, research) and local `CLAUDE.md` with project rules.
- 2026-12-16 – Added `src/data.py` (loaders, candidate location table) and `src/features.py` (patch features), `requirements.txt`.
- 2026-12-16 – Added preview scripts (`preview_candidates`, `preview_trajectories`, `preview_patch_stats`), extended `preview_main_scan` to all channels.
- 2026-12-16 – Generated `dataset_preview/` (`scan/`, `candidates/`, `trajectories/`, `stats/`, `summary.md`); old `scan_main_0000_amplitude2.png` moved to `scan/amplitude2_16bit.png`.
- 2026-12-16 – Added offered-window density maps (`trajectories/offered_density_shared.png`, `offered_density_gpt_2.png`) to `preview_trajectories`.
- 2026-12-16 – Added single-run selection density maps for GPT 0 and GPT 1 (`trajectories/selection_density_gpt_0.png`, `_gpt_1.png`).
- 2026-12-16 – Added `trajectories/offered_density_gpt_0_gpt_1.png` (offers to GPT 0/1 only).
- 2026-12-16 – Installed igor2 (0.5.17), added to `requirements.txt`; `load_ibw` now uses `igor2.binarywave` like the starter notebook.
- 2026-12-16 – Found and fixed a bug in the old hand-written parser (read data from byte 380 instead of 384 → images shifted one column); regenerated all of `dataset_preview/`.
