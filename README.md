# Diagnosing the Failure Modes of Foundation Machine-Learnt Interatomic Potentials

A structured research archive, comparative literature review, and hands-on experimental study investigating the failure modes of foundation machine-learnt interatomic potentials (**uMLIPs**), built around the **`ML-PEG`** (v0.8.0) benchmarking platform and the **`MACE-MP`** model lineage (`mace-mp-0a`, `mace-mp-0b3`, `mace-mpa-0`, plus native-dispersion `mace-off-24-M`).

This repository explores **all three diagnostic pathways** from the MPhil Written Assignment (*ATOMISTIC 2026–27*, Supervisors: Prof. Gábor Csányi, Dr. Elliott Kasoar, Joseph Hart):
1. **Pathway 1 — Benchmark Suites**: What current MLIP benchmark suites do and do not distinguish (D3 confounding, dual-ended score saturation, metric sensitivity, and active diatomic probing).
2. **Pathway 2 — Zero-Retraining Weight Editing**: Closed-form null-space readout editing on `mace-mp-0a` (exposing energy-vs.-force derivative-coupling leakage and mitigating it with joint Energy + Force-Jacobian constraints).
3. **Pathway 3 — Evaluating LLM Diagnostic Agents**: A 72-run factorial audit of `gemini-3.5-flash-lite` answering 4-tier diagnostic questions over real `ML-PEG` outputs (`direct` vs. `code_agent`; `real` vs. `anonymized` vs. `swapped` model names).

---

## Start Here

* **[Consolidated Research Report (`docs/CONSOLIDATED_REPORT.md`)](docs/CONSOLIDATED_REPORT.md)** — Unified, self-contained English synthesis of all experiments, quantitative tables, embedded figures, operational findings beyond the documentation, and recommendations.
* **[Structured Literature Review (`docs/LITERATURE_REVIEW.md`)](docs/LITERATURE_REVIEW.md)** — Comparative pathology matrix (6 documented MLIP failure modes + collateral-damage audit) and deep-dive reviews for Pathways 1, 2, and 3.
* **Submission-Ready LaTeX Manuscripts**:
  * Pathway 1 LaTeX draft: [`pathway1/report/main.tex`](pathway1/report/main.tex)
  * Pathway 3 LaTeX draft: [`report/main.tex`](report/main.tex)

---

## Headline Experimental Highlights

| Investigation | Key Quantitative Finding |
| :--- | :--- |
| **Core `ML-PEG` Cross-Benchmark Audit** | Upgrading `mace-mp-0a` $\to$ `0b3` $\to$ `mpa-0` cuts `phonons_diamond` Band MAE by **77.0%** (`3.91 -> 0.90 THz`) while causing a **100% rank inversion** ($\tau = -1.00$) and **4.5× collateral degradation** on `X23` (+D3) (`17.42 -> 78.76 kJ/mol`). |
| **Pathway 1: D3 Disentanglement** | `mace-mpa-0` **already overbinds DMC by `-28.78 kJ/mol` with D3 OFF**; blind post-hoc D3 stacking (`-49.98 kJ/mol`) amplifies total error to `-78.76 kJ/mol` and flips the `X23` ranking inside the same benchmark. Native-vdW `mace-off-24-M` achieves `8.97 kJ/mol` (8.8× better). |
| **Pathway 1: Saturation & Metric Flips** | All 3 physicality tests saturate at `>0.993` (spread down to `2.6e-12`), while `DMC_ICE13` floor-clips both `204.7` and `429.4 meV` to `Score = 0.000`. Yet on relative polymorph ordering, `mace-mp-0b3` wins #1 (**Spearman $\rho = 0.9945$**, mean-shifted MAE **`3.87 meV`**). |
| **Pathway 1: 6-Pair Diatomic Probe** | `mace-mp-0a` collapses catastrophically on `O-O` (`-17,649 eV`) and `Cl-Cl` (`-73,019 eV`) with 24 force flips. ZBL cures nuclear collapse (`0/6`) in `0b3`/`mpa-0` but leaves 15 and 13 force flips (with a regression on `H-H`: `1 -> 3`). |
| **Pathway 2: Null-Space Readout Editing** | Editing the 144-D `0e` readout weights of `mace-mp-0a` cures `03_adamantane` (`+77.54 -> 0.00 kJ/mol`) with exact $O(3)$ equivariance. Energy-only *AlphaEdit* achieves **`0.0000 kJ/mol`** energy drift on 22 preserved crystals **but blows up unseen diamond force drift to `296.2 meV/Å`**; adding 84 exact Force-Jacobian constraints cuts force drift **12.1×** (`-> 24.5 meV/Å`) while keeping energy drift `<0.16 kJ/mol`. |
| **Pathway 3: 72-Run LLM Agent Audit** | Coarse substring checks (`36/36`) hide **3/3 (0%) array-counting and sign-flip hallucinations** in `direct` mode on `Q3.1`. Python tool execution (`code_agent`) lifts strict accuracy from `91.7%` to `97.2%` (`100%` on `real`/`swapped`) at `1.49×` cost, `2.9×` latency, `22.1%` Python tool-error rate (`25/113`), and 1 silent malformed crash (`'}`). |

---

## Repository Map

```text
mlip-failure-diagnosis/
├── README.md                          # Project overview and reproduction guide
├── .env.example                       # API key template (copy to .env for Pathway 3)
├── docs/
│   ├── CONSOLIDATED_REPORT.md         # Unified pure-English report across all 3 pathways
│   └── LITERATURE_REVIEW.md           # Pathology matrix & literature synthesis (P1, P2, P3)
├── eval_data/                         # Clean ML-PEG exports (X23 & phonons_diamond)
├── eval_harness.py                    # Pathway 3: 4-Tier 12-Q Gemini evaluation harness
├── analyze_results.py                 # Pathway 3: Strict programmatic auditor & plotter
├── eval_results/                      # Pathway 3: 72-run traces, audited CSV & 3 figures
├── report/                            # Pathway 3: Standalone LaTeX manuscript (main.tex)
├── pathway1/
│   ├── exp1_d3_disentanglement.py     # Bare MLIP vs +D3 ablation on X23 (+ mace-off-24-M)
│   ├── exp4_diatomics_probe.py        # Lightweight 6-pair diatomic scan (0.3–6.0 Å)
│   ├── analyze_pathway1.py            # 7-benchmark saturation, Kendall τ, metric audit & plots
│   ├── data/                          # Raw JSON outputs for Experiments 1–4
│   ├── figures/                       # 4 publication-ready PNG figures
│   ├── pathway1_summary.md            # Concise Experiment 1–4 quantitative summary
│   └── report/                        # Pathway 1: Standalone LaTeX manuscript (main.tex)
└── pathway2/
    ├── exp_nullspace_editing.py       # Closed-form readout editing (Unconst / RECT / AlphaEdit / E+F)
    ├── data/                          # Raw JSON outputs (live PyTorch verification)
    ├── figures/                       # Publication-ready PNG figure (fig1_nullspace_editing.png)
    └── pathway2_summary.md            # Concise Pathway 2 quantitative summary
```

---

## Quick Reproduction Guide

All atomistic calculations ran locally on an Apple Silicon MacBook Air (**M3, 16 GB RAM, macOS arm64, Python 3.12, CPU `float64`**).

### 1. Environment Setup
```bash
git clone https://github.com/ddmms/ml-peg
python3.12 -m venv ml-peg/.venv
./ml-peg/.venv/bin/pip install -e "./ml-peg[mace,d3]" google-genai python-dotenv
```

### 2. Reproduce Pathway 1 (Benchmark Audit & Diatomics)
```bash
./ml-peg/.venv/bin/python3.12 pathway1/exp1_d3_disentanglement.py
./ml-peg/.venv/bin/python3.12 pathway1/exp4_diatomics_probe.py
./ml-peg/.venv/bin/python3.12 pathway1/analyze_pathway1.py
```

### 3. Reproduce Pathway 2 (Zero-Retraining Null-Space Editing)
```bash
./ml-peg/.venv/bin/python3.12 pathway2/exp_nullspace_editing.py
```

### 4. Reproduce Pathway 3 (LLM Diagnostic Agent Audit)
```bash
cp .env.example .env   # Paste your GEMINI_API_KEY into .env (git-ignored)
./ml-peg/.venv/bin/python3.12 eval_harness.py --setting both --condition all --runs 1 --out-prefix full_flash_lite
./ml-peg/.venv/bin/python3.12 analyze_results.py --traces eval_results/full_flash_lite_traces.jsonl
```
