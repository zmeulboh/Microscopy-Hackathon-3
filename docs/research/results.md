# Results

Status as of 2026-12-16: first diagnostic fit. Numbers will change after the next feature round.

## 1. Data facts

- The scan is a 256×256 DART/PFM AFM image with 6 channels. The agent only sees **Amplitude2**.
- Every candidate is an exact 20×20 crop of the min-max normalized Amplitude2 image. All 20,000 candidates were located in the scan. A trace's `position` is the patch centre: (col + 10, row + 10) of the top-left corner.
- Each step's 20 candidates are drawn uniformly at random from the scan. A trace sees about 3–4 % of all possible windows, and almost none repeat.
- GPT 0, GPT 1 and all 7 simulated traces were shown **identical candidates in identical order** at every step. GPT 2 got its own independent random draw.
- The simulated `score` field is always 1.0, so it carries no information.
- The hand-written IBW parser had a 4-byte offset bug: it shifted every image by one column. It was replaced by `igor2`, the organizers' loader.

## 2. The three GPT runs behave like different agents

- On identical candidates, GPT 0 and GPT 1 picked the same patch in **1 of 100 steps** (random: 5).
- Offered windows cover the scan evenly, while each run's picks cluster in different places. So the clustering comes from the agent's taste, not from what it was offered.

| Share of picks with the property, against all offered candidates | GPT 0 | GPT 1 | GPT 2 |
|---|---|---|---|
| contains a domain wall | **91 %** / 60 % | 41 % / 60 % | 19 % / 63 % |
| wall through the centre | **60 %** / 30 % | 15 % / 30 % | 7 % / 33 % |
| contains a wall junction | **20 %** / 3 % | 0 % / 3 % | 0 % / 3 % |
| regular stripes | 7 % / 22 % | 12 % / 22 % | **65 %** / 21 % |
| straddles a polarity boundary (Phase, unseen by agent) | **94 %** / 51 % | 29 % / 51 % | 20 % / 54 % |

The Phase channel was never shown to the agent. Its agreement with GPT 0's picks confirms that the dark lines it picks are real ferroelectric domain walls.

## 3. Features

There are 9 generic texture features plus 14 targeted ones:

| Group | Features |
|---|---|
| walls | `wall_fraction`, `wall_center_dist`, `junctions` |
| stripes | `periodicity`, `stripe_angle` |
| flatness | `coarse_std`, `fine_std` |
| composition | `n_regions`, `boundary_at_border`, `anisotropy` |
| controls | `candidate_index`, `dist_to_scan_edge` |
| unseen channels (evidence only) | `phase_boundary`, `height_std` |

- **Wall detector:** Sato ridge filter (σ = 1 px) > 0.05, and pixel < 35 % of its local background. It was calibrated on the full scan so that it traces walls and skips stripe bands.
- **Redundant clusters** (ρ ≈ 0.9–1): {gradient, edge_density, laplacian_var, fine_std} and {std, contrast, coarse_std, entropy}.

## 4. Reward formula (softmax choice model)

- **Model:** P(pick i) ∝ exp(Σ wₖ·xᵢₖ), fitted separately per run with an L2 penalty λ = 1.
- **Features:** 9 non-redundant, standardized features: `mean`, `coarse_std`, `fine_std`, `wall_center_dist`, `junctions`, `periodicity`, `anisotropy`, `n_regions`, `boundary_at_border`.
- **Evaluation:** 5-fold cross-validation over steps × 3 repeats, with 95 % bootstrap intervals.

**Top-1 accuracy on unseen steps** (random = 5 %):

| Run | Best single feature | **Formula** | Formula + history | Boosting: features | Boosting: pixels + features |
|---|---|---|---|---|---|
| GPT 0 | 10 % | **26 %** [18–34] | 29 % | 25 % | 27 % |
| GPT 1 | 18 % | **25 %** [17–34] | 27 % | 30 % | 27 % |
| GPT 2 | 37 % | **41 %** [32–50] | 51 % | 44 % | 49 % |
| sim 0 | 99 % | 92 % | 91 % | 78 % | 83 % |
| sim 1 | 99 % | 87 % | 86 % | 84 % | 83 % |
| sim 2 | 83 % | 87 % | 87 % | 79 % | 75 % |
| sim 3 | 55 % | 51 % | 50 % | 49 % | 50 % |
| sim 4 | 51 % | 53 % | 59 % | 59 % | 60 % |
| sim 5 | 35 % | 41 % | 73 % | 51 % | 77 % |
| sim 6 | 26 % | 42 % | 42 % | 53 % | 54 % |

Two further measures for the formula:
- **Top-3 accuracy:** GPT 0 49 %, GPT 1 54 %, GPT 2 75 % (random 15 %).
- **Mean rank of the actual pick:** 5.2, 5.1 and 3.2 out of 20 (random 10.5).

**Strongest formula weights** (per 1 SD; all with 95 % interval excluding 0):

| Run | Prefers | Avoids |
|---|---|---|
| GPT 0 | wall through the centre (−1.18 on distance), brighter (+0.41), junctions (+0.26) | stripes (−0.38), large brightness changes (−0.35), many regions (−0.29) |
| GPT 1 | structure at patch border (+0.71), brighter (+0.66), directional (+0.26) | fine texture (−1.15), junctions (−0.34) |
| GPT 2 | stripes (+0.70), walls away from centre (+0.51), directional (+0.42) | large brightness changes (−1.61) |

**Method validation on the sims:** the formula recovers the expected rules:
- sim 0: `mean`+ (+5.1)
- sim 1: `mean`− (−5.4)
- sim 2: `coarse_std`/`fine_std`− (−3.7/−3.2)
- sim 3: `boundary_at_border`− (−3.3)
- sim 4: `anisotropy`+ (+2.2)

## 5. What the run tells us

- **Interpretable formulas beat single features** for all GPT runs. The biggest gain is GPT 0: 26 % against 10 %.
- **The black-box ceiling roughly matches the formula for GPT.** The black box is weak with 100 decisions (only 78–84 % on sims 0/1, against 99 % for one feature), so this doesn't prove we've reached the limit.
- **History** ("nearest to earlier picks") adds 10 points for GPT 2 and 32 for sim 5. For sim 5, raw pixels add 36 points, so sim 5 uses a visual cue our features miss.
- **The miss review points to three missing features:**
  - **Stripe orientation:** GPT 2 picks vertical stripes; the formula picked horizontal ones.
  - **Texture uniformity:** GPT 1 picks regular vertical-stripe patches as well as flat ones.
  - **A brightness-independent wall detector:** GPT 0 misses are walls in dark regions. Its "brighter" weight may partly be this detector bias.

## 6. Caveats

- About 100 decisions per run, so each accuracy number has an interval of about ±8 points.
- Negative junction weights for runs that never picked a junction are artefacts of rarity combined with the penalty.
- The penalty costs pure single-feature sims 5–14 points. GPT accuracy doesn't change for λ = 0.1–10.
- We have looked at all decisions, so these are diagnostic numbers. Final numbers need a protocol fixed before the next round.

## Where to find things

- Model outputs: `results/` (`summary.md`, `accuracy.*`, `weights.*`, `misses_gpt_*.png`).
- Data previews: `dataset_preview/stats/` (feature comparisons), `dataset_preview/trajectories/` (density maps).
- Reproduce:
  - `python -m src.visualization.preview_patch_stats` (features, about 1 min)
  - `python -m src.fit_models` (models, about 5 min)
