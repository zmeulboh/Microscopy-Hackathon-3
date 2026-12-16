# Microscopy Hackathon 3 — Decision-Making Forensics

Project for [Microscopy Hackathon 3](https://kaliningroup.github.io/mic_hackathon_3/) (Challenge **1.3: Decision-Making Forensics** / *Deciphering the Decision Logic of an AI Agent*, Kamyar Barakati, UTK).

## Project Overview

Autonomous microscopy systems must decide where to measure next. In this challenge, an LLM (GPT) acts as an autonomous microscopy agent: at each decision step, it is presented with **20 candidate image patches** extracted from an Atomic Force Microscopy (AFM) scan and selects one as the next measurement location.

The core challenge is to **reverse-engineer the agent's hidden decision-making objective** from its recorded decision traces—discovering **what** patch characteristics the agent values, **why** it prefers certain patches over others, and **whether** the inferred preference model can accurately predict selections on unseen candidate sets (random baseline: **5%**).

> **Ultimate goal:** Not merely to predict the agent's choices, but to uncover and scientifically interpret the underlying objective driving them.

## Key Objectives & Deliverables

1. **Objective Discovery:** Identify the visual or quantitative image features that make a candidate patch valuable to the agent.
2. **Interpretable Reward Model:** Formulate an interpretable mathematical or computational reward function approximating the agent's preference logic.
3. **Decision Prediction:** Predict the agent's selections on held-out/unseen candidate sets using only information available prior to each decision.
4. **Evaluation & Visualization:** Report quantitative prediction accuracy against the 5% random baseline and visualize actual vs. predicted selections.
5. **Scientific Interpretation:** Explain the discovered preferences, supporting evidence, and limitations in reproducible code/notebooks.

## Repository Structure

- `task/` — Challenge instructions and starter code:
  - `1.3_README.md` — Challenge brief, inputs, expected outputs, and [challenge repository link](https://github.com/KalininGroup/2026_ML_for_Microscopy/tree/main/1.%20Data%20Analysis%20%26%20Reconstruction/1.4_Decision-making%20forensic).
  - `Introduction.md` — Detailed scientific motivation, dataset schema, problem formulation, evaluation criteria, and deliverables.
  - `llm_decision_making.ipynb` — Starter Jupyter notebook for loading `.ibw`/`.pkl` data, visualizing AFM scans and decision traces, defining a candidate `reward(patch)` function, and benchmarking prediction accuracy.
- `dataset/` — Local challenge data (no GPT API calls required):
  - `scan_main_0000.ibw` — Multi-channel DART/PFM AFM scan (`256 × 256 × 6` `float32`).
  - `gpt_decision_trace_0.pkl` – `gpt_decision_trace_2.pkl` — Three recorded GPT decision traces (100 steps each, 20 candidate `20 × 20` patches per step).
  - `simulated_decision_trace_0.pkl` – `simulated_decision_trace_6.pkl` — Seven simulated decision traces with undisclosed objectives (100 steps each, 20 candidate `20 × 20` patches per step).
