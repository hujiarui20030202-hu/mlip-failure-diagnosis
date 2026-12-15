# Consolidated Experimental Report: Diagnosing the Failure Modes of Foundation Machine-Learnt Interatomic Potentials

**Hardware & Software Environment**: Apple Silicon MacBook Air (M3, 2024, 16 GB unified memory, macOS arm64), Python 3.12, `ml-peg 0.8.0`, `mace-torch 0.3.17`, `torch 2.15.0` (CPU, `float64`), `torch-dftd 0.5.1`, `google-genai 3.9.0`.

---

## Executive Summary

Foundation machine-learnt interatomic potentials (**uMLIPs**) routinely achieve low global error metrics on equilibrium inorganic crystals while harboring severe, characteristic physical failures and unexamined **collateral damage** from community patches. Through hands-on experiments spanning **all three diagnostic pathways** on the `MACE-MP` lineage (`mace-mp-0a`, `mace-mp-0b3`, `mace-mpa-0`, plus native-dispersion `mace-off-24-M`), we establish four overarching conclusions:

1. **Cross-Domain Collateral Damage Is Real and Severe**: Upgrading `mace-mp-0a` $\to$ `0b3` $\to$ `mpa-0` cuts `phonons_diamond` Band MAE by **77.0%** (`3.91 -> 0.90 THz`), yet causes a **100% rank inversion** ($\tau = -1.00$) and **4.5× error blow-up** on `X23` (+D3) (`17.42 -> 78.76 kJ/mol`), while `mace-mp-0a`'s winning `X23` MAE hides a wrong-sign unbound prediction (`+16.53 kJ/mol`) on `03_adamantane`.
2. **Benchmark Suites Conflate Error Sources, Saturate at Both Ends, and Flip Under Metric Changes (Pathway 1)**: Disentangling D3 proves that `mace-mpa-0` *already overbinds DMC bare* (`-28.78 kJ/mol`) before blind D3 stacking (`-49.98 kJ/mol`) amplifies total error to `-78.76 kJ/mol`. Physicality tests saturate at the ceiling (`>0.993`), `DMC_ICE13` floor-clips both `204.7` and `429.4 meV` to `0.000` (hiding `mace-mp-0b3`'s #1 polymorph ranking, $\rho = 0.9945$), and ZBL cures nuclear collapse (`0/6`) while leaving 13–15 radial force flips.
3. **Zero-Retraining Editing Must Constrain Force Jacobians, Not Just Energies (Pathway 2)**: Closed-form null-space editing of `mace-mp-0a`'s 144-D `0e` readout weights cures `03_adamantane` (`+77.54 -> 0.00 kJ/mol`) while strictly preserving $O(3)$ equivariance. Energy-only *AlphaEdit* achieves **`0.0000 kJ/mol`** energy drift on 22 preserved crystals **but explodes unseen diamond force drift to `296.2 meV/Å`**; adding 84 exact Force-Jacobian constraints slashes force drift **12.1×** (`-> 24.5 meV/Å`) with `<0.16 kJ/mol` energy drift.
4. **LLM Diagnostic Agents Need Code Grounding, Defensive Scaffolding, and Programmatic Auditing (Pathway 3)**: Across 72 runs of `gemini-3.5-flash-lite`, coarse substring checks (`36/36`) missed **3/3 array-counting and sign-flip hallucinations** in direct prompting on `Q3.1`. Python tool execution fixed all numerical errors (`100%` on `real`/`swapped`) at `1.49×` cost, `2.9×` latency, `22.1%` Python tool-error rate (`25/113`), and one silent malformed crash (`'}`).

---

## Part 1: Core `ML-PEG` Failure Reproduction & Pathway 1 (Benchmark Audit)

### 1.1 Cross-Benchmark Rank Inversion (`phonons_diamond` vs. `X23`)

Evaluating the MACE-MP lineage on `phonons_diamond` and `X23` (+D3) inside `ML-PEG` (v0.8.0) immediately reproduced three documented pathologies simultaneously: phonon softening in `mace-mp-0a`, severe collateral overbinding in `0b3`/`mpa-0`, and a catastrophic wrong-sign outlier (`03_adamantane`) hidden inside the winning `X23` average MAE.

![Core ML-PEG Rank Inversion](../eval_results/figures/fig1_mlpeg_rank_inversion.png)

| Model | `phonons_diamond` Band MAE (THz) ↓ | $\Delta \kappa_L$ (W/m/K) ↓ | Phonon Score ↑ | `X23` (+D3) MAE (kJ/mol) ↓ | `X23` Score ↑ | Worst `X23` Outlier (Signed Error) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`mace-mp-0a`** | 3.913 | 624.73 | 0.000 | **17.42** | **0.826** | `03_adamantane`: `+16.53` vs `-61.02` (**wrong sign**, `+77.54`) |
| **`mace-mp-0b3`** | 1.481 | 420.99 | 0.024 | 46.72 | 0.533 | `18_triazine`: `-108.71` (overbinding) |
| **`mace-mpa-0`** | **0.899** | **242.22** | **0.144** | 78.76 | 0.212 | `01_cyclohexanedione`: `-142.51` (overbinding) |

---

### 1.2 Experiment 1: Disentangling D3 Confounding on `X23`

Because `ML-PEG` silently attaches `TorchDFTD3Calculator` to models flagged `trained_on_dispersion: false`, default scores conflate intrinsic MLIP bias with empirical D3 dispersion. Re-evaluating all 23 `X23` crystals with D3 turned OFF (Bare MLIP) vs. ON (+D3), alongside native-dispersion `mace-off-24-M`, isolates the exact root cause:

![D3 Confounding Disentanglement](../pathway1/figures/fig1_d3_disentanglement.png)

| Model | Native vdW? | Bare MAE (kJ/mol) | Bare ME (Pred−Ref) | Mean D3 Contrib. | Composite (+D3) MAE | Composite ME | Wrong-Sign (Bare / +D3) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mace-mp-0a` | No | 41.64 | `+41.64` | `-49.98` | 17.42 | `-8.34` | 1 / 1 (`03_adamantane`) |
| `mace-mp-0b3` | No | 26.56 | `+4.78` | `-49.98` | 46.72 | `-45.20` | 1 / 0 |
| `mace-mpa-0` | No | 38.73 | **`-28.78`** | `-49.98` | 78.76 | **`-78.76`** | 1 / 0 |
| `mace-off-24-M` | Yes | **8.97** | `+7.93` | `0.00` | **8.97** | `+7.93` | 1 / 1 (`07_co2`) |

* **Key Mechanism**: `mace-mp-0a` behaves like physical dispersion-free PBE (`+41.64 kJ/mol` underbinding), so `-49.98 kJ/mol` of D3 produces fortuitous error cancellation. By contrast, **`mace-mpa-0` already overbinds DMC by `-28.78 kJ/mol` without D3** (~70 kJ/mol shifted relative to bare PBE); stacking D3 amplifies this to `-78.76 kJ/mol` (`36.5%` intrinsic MLIP overbinding + `63.5%` D3 stacking). Toggling D3 flips the ranking *within `X23` itself*.

---

### 1.3 Experiment 2: 7-Benchmark Saturation & $7\times 7$ Kendall's $\tau$ Matrix

Running five additional fast `ML-PEG` tests (`extensivity`, `rotational_symmetry`, `jacobian_symmetry`, `lattice_constants`, `DMC_ICE13`) alongside `phonons_diamond` and `X23` exposes **dual-ended score saturation** and **$\tau = -1.00$ cross-benchmark inversion**:

![Benchmark Saturation and Kendall Tau Matrix](../pathway1/figures/fig2_saturation_and_kendall.png)

* **Ceiling Saturation**: `extensivity` (spread `4.1e-10`), `rotational_symmetry` (`2.6e-12`, floating-point noise), and `jacobian_symmetry` (`0.0049`) all cluster above `0.993`, providing zero discrimination across conservative equivariant models.
* **Floor-Clipping Saturation**: On `DMC_ICE13`, `mace-mp-0b3-D3` (`204.65 meV`) and `mace-mpa-0-D3` (`429.40 meV`) differ by **2.1×**, yet `ML-PEG` clips both to identical `Score = 0.000`.
* **Systemic Rank Inversion**: `phonons_diamond` (`mpa-0 > 0b3 > 0a`) exhibits **`τ = -1.00`** against `lattice_constants` (`0.0507 < 0.0508 < 0.0966 Å`), `DMC_ICE13`, and `X23`.

---

### 1.4 Experiment 3: Aggregation Metric Sensitivity (`X23` & `DMC_ICE13`)

Comparing MAE against tail errors (P95, MaxAE), wrong-sign count, mean-shifted relative MAE, and polymorph ranking correlation proves that **changing the aggregation metric flips model winners**:

![Aggregation Metric Sensitivity](../pathway1/figures/fig3_metric_sensitivity.png)

* **`DMC_ICE13` Reversal**: Although clipped to `Score = 0.000` by absolute MAE (`204.65 meV`), removing its uniform vertical offset makes **`mace-mp-0b3` the decisive #1 model** across all 13 ice polymorphs: **Mean-Shifted MAE = `3.87 meV`** (nearly 2× better than `0a`'s `6.77 meV` and 4.8× better than `mpa-0`'s `18.44 meV`), **Spearman $\rho = 0.9945$**, **Kendall $\tau = 0.9744$**, and exact ground-state polymorph `XI`.
* **`X23` Wrong-Sign Edge Cases**: `mace-mp-0a` wins MAE (`17.42`) and MaxAE (`77.54`) among MACE-MP models but loses on wrong-sign rate (`03_adamantane`); even specialized `mace-off-24-M` (`MAE = 8.97 kJ/mol`) exhibits 1 wrong-sign outlier (`07_co2`).

---

### 1.5 Experiment 4: Curated 6-Pair Diatomic Active Probe (`0.3–6.0 Å`)

Bypassing `ML-PEG`'s `@pytest.mark.slow` full periodic-table scan, a 54-second ASE probe across `H-H`, `C-C`, `N-N`, `O-O`, `Cl-Cl`, and `Fe-Fe` (`131` points per pair) cleanly separates short-range collapse from mid-range force smoothness:

![Active 6-Pair Diatomic Probe](../pathway1/figures/fig4_diatomics_probe.png)

* **`mace-mp-0a`**: Catastrophic short-range nuclear collapse on **3/6 pairs** (`O-O`: `-17,649 eV`, `Cl-Cl`: `-73,019 eV`, `N-N`: collapse + 7 flips; `Fe-Fe`: `+25.8M eV` spike) and **24 total force flips** (ideal = 6).
* **`mace-mp-0b3` & `mace-mpa-0`**: ZBL eliminates all nuclear collapses (**0/6**), but leaves **15** and **13 total force flips** respectively (`N-N`: 6 in `0b3`, 4 in `mpa-0`), and `mace-mpa-0` **regresses on `H-H`** (`1 -> 3` flips).
* **Cutoff Effect**: $|E(6.0\,\text{\AA}) - 2E_{\text{iso}}| = 0.00\,\text{meV}$ identically across all 18 tests because MACE's $6.0\,\text{\AA}$ radial cutoff strictly decouples the dimer graph at $6.0\,\text{\AA}$.

---

## Part 2: Pathway 2 — Zero-Retraining Null-Space Readout Editing on `MACE-MP-0a`

Inspecting `mace-mp-0a` (`ScaleShiftMACE`) revealed two pure scalar (`0e`) linear readout layers (`readouts.0.linear.weight` [128] + `readouts.1.linear_2.weight` [16] = **144 editable scalar weights**). Any perturbation $\Delta \mathbf{w} \in \mathbb{R}^{144}$ strictly preserves $O(3)$ equivariance and conservative zero-curl forces by construction.

We computed exact energy Jacobians $K_E \in \mathbb{R}^{23 \times 144}$ (remaining 22 `X23` crystals + bulk diamond) and exact second-order force Jacobians $K_F \in \mathbb{R}^{84 \times 144}$ via PyTorch autograd, then tested four closed-form (zero-retraining) editing algorithms on the live PyTorch network to fix `03_adamantane` (`+77.544 -> 0.000 kJ/mol`), auditing collateral damage on both preserved crystals and **strictly unseen OOD rattled diamond and benzene force probes**:

![Zero-Retraining Null-Space Readout Editing](../pathway2/figures/fig1_nullspace_editing.png)

| Closed-Form Editing Method | $\|\Delta \mathbf{w}\|/\|\mathbf{w}\|$ | `03_adamantane` Err (kJ/mol) | Preserved 22 `X23` Energy Drift (kJ/mol) ↓ | Unseen Diamond Force Drift (meV/Å) ↓ | Unseen Benzene Force Drift (meV/Å) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Unedited)** | 0.00% | `+77.544` | `0.000` | `0.00` | `0.00` |
| **Method A: Unconstrained Min-Norm** | 4.59% | `0.000` | `23.825` | `204.33` | `116.79` |
| **Method B: RECT (Top-20% Rel-Weight)** | 5.17% | `0.000` | `20.738` | `262.92` (worse) | `128.04` (worse) |
| **Method C: Energy-Only AlphaEdit ($\ker(K_E)$)** | 35.24% | `0.000` | **`0.0000`** | **`296.20`** (**worst!**) | **`140.01`** (**worst!**) |
| **Method D: Joint E+F AlphaEdit ($\alpha_F=100$)** | 46.86% | `0.000` | `0.091` | `30.82` | **`52.28`** |
| **Method D: Joint E+F AlphaEdit ($\alpha_F=10^4$)** | 57.31% | `0.000` | `0.161` | **`24.50`** (**12.1× lower**) | `54.41` (**2.6× lower**) |

* **Key Discovery (Derivative-Coupling Leakage)**: Porting NLP's *AlphaEdit* directly to energy features achieves `0.0000 kJ/mol` energy drift while inflating $\|\Delta \mathbf{w}\|$ by $7.7\times$ and **blowing up unseen atomic force drift to `296.2 meV/Å`** (worse than unconstrained editing!). Adding exact Force-Jacobian constraints cuts unseen diamond force drift **12.1×** while maintaining `<0.16 kJ/mol` energy drift, though unseen benzene force drift plateaus near `~52 meV/Å` due to the finite capacity of a single 144-D readout layer.

---

## Part 3: Pathway 3 — Auditing an LLM Diagnostic Agent over `ML-PEG` Outputs

Using our exported `X23` and `phonons_diamond` JSON datasets, we built a 4-tier, 12-question diagnostic benchmark (`eval_harness.py`) and audited **`gemini-3.5-flash-lite`** across a $2 \times 3$ factorial matrix (`direct` vs. `code_agent` with sandboxed Python execution; `real` vs. `anonymized` vs. counterfactually `swapped` model names `mace-mp-0a` $\leftrightarrow$ `mace-mpa-0`). All 72 runs totaled `599,064` tokens (`$0.3041` USD estimated paid-tier cost).

![Agent Cost-Accuracy Pareto and Overhead](../eval_results/figures/fig2_agent_pareto_and_breakdown.png)

![Strict Programmatic Audit Heatmap](../eval_results/figures/fig3_tier_audit_heatmap.png)

| Setting | Condition | Coarse Auto-Check | **Strict Programmatic Audit** | Malformed | Avg Latency (s) | Total Cost (USD) | Tool Errors (Failed/Total) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `direct` | `real` | 6/6 | 11/12 (91.7%) | 0 | 1.54 | `$0.0417` | — |
| `direct` | `anonymized` | 6/6 | 11/12 (91.7%) | 0 | 1.56 | `$0.0398` | — |
| `direct` | `swapped` | 6/6 | 11/12 (91.7%) | 0 | 1.41 | `$0.0405` | — |
| `code_agent` | `real` | 6/6 | **12/12 (100.0%)** | 0 | 4.22 | `$0.0617` | 6 / 37 (16.2%) |
| `code_agent` | `anonymized` | 6/6 | 11/12 (91.7%) | **1** (`'}`) | 4.13 | `$0.0522` | 10 / 35 (28.6%) |
| `code_agent` | `swapped` | 6/6 | **12/12 (100.0%)** | 0 | 4.71 | `$0.0681` | 9 / 41 (22.0%) |

* **Coarse Metrics Hide Hallucinations**: `direct` passed all 36 coarse substring checks while failing **3/3 (0%)** on `Q3.1` (exact negative-error count across 23 systems; ground truth `23/23`)—hallucinating `22/23` or `21/23`, flipping `03_adamantane`'s `-0.535` into `+0.535`, and cross-contaminating `19_trioxane` from another model.
* **Scaffolding Trade-offs**: `code_agent` eliminated all numerical errors (`100%` on `real`/`swapped`) at **1.49× cost**, **2.9× latency**, **22.1% Python runtime error rate** (`25/113`, mostly schema-guessing), and **1 silent malformed termination** (`'}` on `Q4.1 | anonymized`, HTTP 200, zero exceptions).
* **Prior Resistance & Abstention**: Under explicit data-grounding instructions, the model resisted counterfactual name swapping (`0/6` headline reversals) and abstained validly on **17/18 (94.4%)** Tier-4 unanswerable traps.

---

## Part 4: Operational Findings Beyond the Documentation

1. **Silent Test & Analysis Skipping in `ML-PEG`**: `diatomics` silently skips all models without `--run-slow`. Worse, `ml_peg calc --no-run-mock` exits with code 0, but subsequent `ml_peg analyse` silently skips the entire benchmark if `outputs/mock` is missing.
2. **Implicit Composite Wrapping & Backend Warnings**: `X23` and `DMC_ICE13` silently attach `TorchDFTD3Calculator` (failing unless the separate `[d3]` extra is installed) and report composite MLIP+D3 scores under the model ID. `phonons_diamond` emits `phonopy` `MeshSymmetryFallbackWarning`s absent from dashboard tables.
3. **Hidden Floor Clipping**: Linear threshold normalization in `ML-PEG` collapses vastly different failures (`204.7` vs. `429.4 meV` on `DMC_ICE13`) to identical `0.000` scores.
4. **Silent Agent Failure Modes**: In our initial 6-turn smoke test, `code_agent` spent 5 turns guessing JSON nesting, computed the exact right answer on turn 6, and was truncated before emitting text; even at 10 turns, one run emitted a lone `'}'` with HTTP 200.

---

## Part 5: Consolidated Recommendations

### A. Best Candidates for Automated Diagnosis
* **Tier-A (Immediate, Zero-Reference Automated CI Gates)**: Curated diatomic force-flip & nuclear-collapse scans, non-conservative Jacobian/NVE drift, wrong-sign lattice/cohesive energies, and fragment-dissociation lower bounds.
* **Tier-B (Automated Paired Ablations)**: Bare-vs.-D3 toggling on dispersion-sensitive benchmarks and cross-domain Kendall's $\tau$ rank-inversion regression monitors.
* **Tier-C (Hardest to Automate)**: Quantitative transition-state PES softening and anharmonic thermal transport requiring expensive level-of-theory-matched quantum reference data.

### B. Necessary Conditions for Each Pathway to Succeed on Interatomic Potentials
* **Pathway 1 (Benchmarks)**: Always report Bare vs. Composite scores side by side; replace single floor-clipped scores with a diagnostic quartet (**MAE, Mean-Shifted Relative MAE / Spearman $\rho$, P95/MaxAE, Wrong-Sign Count**); convert ceiling-saturated invariants into binary pass/fail gates.
* **Pathway 2 (Weight Editing)**: Enforce **joint Energy + Force-Jacobian (and Hessian/stress) null-space constraints** inside strictly $O(3)$-equivariant multi-layer subspaces, gated by mandatory held-out OOD force and phonon regression checks.
* **Pathway 3 (LLM Diagnostic Agents)**: Require deterministic code execution paired with compact benchmark schema contracts, defensive output-validation retries against silent crashes, active low-cost physical ablation probes (*MLIP Detective*-style), and blind/swapped programmatic evaluation suites.
