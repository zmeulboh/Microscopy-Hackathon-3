# Experiments log

- 2026-12-16 – Located all 20,000 candidates in Amplitude2 by exact match → all found, unique; `position` = (col+9, row+10).
- 2026-12-16 – Compared candidate sets across traces → GPT 0, GPT 1 and all 7 sims share identical sets every step; GPT 2 differs.
- 2026-12-16 – Checked sim `score` → always 1.0, no information.
- 2026-12-16 – Winner percentile rank per feature (`stats/winner_percentile.png`) → sims 0/1/2 strongly tied to mean/std; all traces pick near earlier picks (low `dist_nearest_visited`); GPT signals weak and inconsistent across traces.
- 2026-12-16 – Candidate sampling vs uniform random (overlap per step, quadrant counts) → indistinguishable from uniform random, independent of picks.
- 2026-12-16 – Best single-feature argmax/argmin rule per trace → sim 0 max mean 99%, sim 1 min mean 99%, sim 2 min std 83%; sims 3–6 ≤38%; GPT 14–26% (best of 30 rules, inflated).
- 2026-12-16 – Pick agreement on identical candidate sets → GPT 0 vs GPT 1 = 1% (random 5%): the two GPT runs behave as different agents. Sim pairs 1–2 41%, 0–4 33%, 4–6 32%.
- 2026-12-16 – Selected-index uniformity → only GPT 1 deviates (p≈0.007, slots 4/7/8 never picked); weak after multiple-test correction.
- 2026-12-16 – Low `dist_nearest_visited` re-checked → confound: sim 0 (pure brightness rule) also scores 0.08, so it reflects region preference, not memory.
- 2026-12-16 – Candidate order across traces → GPT 0, GPT 1 and all sims: same windows in the same order, 100/100 steps; GPT 2: 0/100, overlap with GPT 0 windows (70/2000) equals chance.
- 2026-12-16 – Offered-window coverage → even across the interior (~14 windows/pixel, random blobs 2–30) in both pools; 20-px edge band covered half as often (geometry). Selection hot spots are not caused by uneven offering.
- 2026-12-16 – Re-located candidates with the igor2-loaded scan → all 20,000 still exact; columns shift by −1, so `position` = (col+10, row+10) = patch centre (the earlier col+9 was the parser bug).
- 2026-12-16 – Visual read of winner sheets → GPT 0: thin dark curved lines (domain walls) and Y-junctions; GPT 1: flat/featureless patches or thick straight edges; GPT 2: periodic stripes (bright vertical, dark diagonal).
