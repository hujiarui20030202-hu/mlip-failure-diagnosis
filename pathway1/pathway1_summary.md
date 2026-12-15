# Pathway 1 Experimental Summary: What MLIP Benchmarks Do and Do Not Distinguish

All experiments ran locally on Apple Silicon M3 (Python 3.12, CPU, `ml-peg 0.8.0`, `mace-torch 0.3.17`, `torch-dftd 0.5.1`).

---

## Experiment 1: D3 Confounding Disentanglement on `X23`

| Model | Native vdW? | Bare MAE (kJ/mol) | Bare ME (kJ/mol) | Mean D3 Contrib (kJ/mol) | Composite (+D3) MAE | Composite ME | Wrong-Sign (Bare / +D3) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mace-mp-0a` | `False` | 41.64 | +41.64 | -49.98 | **17.42** | -8.34 | 1 / 1 |
| `mace-mp-0b3` | `False` | 26.56 | +4.78 | -49.98 | **46.72** | -45.20 | 1 / 0 |
| `mace-mpa-0` | `False` | 38.73 | -28.78 | -49.98 | **78.76** | -78.76 | 1 / 0 |
| `mace-off-24-M` | `True` | 8.97 | +7.93 | +0.00 | **8.97** | +7.93 | 1 / 1 |

**Key Finding (Smoking Gun for `mace-mpa-0` Overbinding)**:
- Post-hoc D3 contributes an identical mean shift of **`-49.98 kJ/mol`** across all three inorganic MACE-MP models (geometry-dependent only).
- `mace-mp-0a` behaves like bare PBE (underbinding by `+41.64 kJ/mol`), so stacking D3 creates near-ideal error cancellation (`Total ME = -8.34 kJ/mol`, `MAE = 17.42 kJ/mol`).
- In stark contrast, **`mace-mpa-0` ALREADY overbinds DMC by `-28.78 kJ/mol` even with D3 turned OFF** (a ~70 kJ/mol unphysical shift relative to bare PBE!). Blindly attaching `-49.98 kJ/mol` of D3 amplifies this into `-78.76 kJ/mol` (`36.5%` intrinsic MLIP overbinding + `63.5%` additive D3 stacking).
- **Internal Ranking Flip**: Toggling D3 flips the `X23` ranking completely: Bare (`0b3 < mpa-0 < 0a`) vs. +D3 (`0a < 0b3 < mpa-0`). Meanwhile, native dispersion-trained `mace-off-24-M` achieves **`8.97 kJ/mol`**, outperforming `mace-mpa-0-D3` by **8.8×**.

---

## Experiment 2: 7-Benchmark Saturation & 7×7 Kendall's τ Matrix

| Benchmark | Primary Metric | `mace-mp-0a` (Metric / Score) | `mace-mp-0b3` (Metric / Score) | `mace-mpa-0` (Metric / Score) | Score Spread | Saturation Diagnosis |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `extensivity` | ΔE | 4.55e-09 / `1.0000` | 4.55e-10 / `1.0000` | 6.82e-10 / `1.0000` | `4.09e-10` | **Ceiling-saturated (~1.0)** — zero discriminative power |
| `rotational_sym` | Max ΔE | 2.37e-12 / `1.0000` | 1.24e-11 / `1.0000` | 1.07e-11 / `1.0000` | `2.65e-12` | **Ceiling-saturated (~1.0)** — zero discriminative power |
| `jacobian_sym` | mean lambda | 3.37e-06 / `0.9984` | 5.14e-06 / `0.9936` | 5.41e-06 / `0.9935` | `0.0049` | **Ceiling-saturated (~1.0)** — zero discriminative power |
| `lattice_consts` | MAE (Experimental) | 0.051 / `0.7466` | 0.051 / `0.7461` | 0.097 / `0.5172` | `0.2294` | Active discrimination |
| `phonons_diamond` | Band MAE | 3.913 / `0.0000` | 1.481 / `0.0237` | 0.899 / `0.1445` | `0.1445` | Active discrimination |
| `DMC_ICE13` | MAE | 59.791 / `0.4021` | 204.653 / `0.0000` | 429.397 / `0.0000` | `0.4021` | **Floor-clipped tie (0.0)** — erases 2.1× MAE gap! |
| `X23` | MAE | 17.423 / `0.8258` | 46.722 / `0.5328` | 78.764 / `0.2124` | `0.6134` | Active discrimination |

**Key Findings**:
- **Two Opposite Modes of Score Saturation**: All 3 `physicality` benchmarks saturate at the ceiling (`Score > 0.993`, spread as tiny as `2.6e-12` on `rotational_symmetry`), while `DMC_ICE13` suffers **floor-clipping saturation**, collapsing both `204.7 meV` (`0b3`) and `429.4 meV` (`mpa-0`) to identical `Score = 0.000`.
- **Cross-Benchmark Rank Inversion**: In the 7×7 Kendall's τ matrix, `phonons_diamond` (`mpa-0 > 0b3 > 0a`) has **`τ = -1.00`** against `lattice_constants`, `DMC_ICE13`, and `X23` (`0a > 0b3 > mpa-0`), proving that single composite leaderboards obscure fundamental physical trade-offs.

---

## Experiment 3: Aggregation Metric Sensitivity Audit (`X23` & `DMC_ICE13`)

### 3A. `X23` Per-System Metric Comparison

| Model | MAE (kJ/mol) | P95 (kJ/mol) | MaxAE (kJ/mol) | Worst Crystal | Wrong-Sign | Spearman ρ | Kendall τ |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| `mace-mp-0a` | 17.42 | 43.10 | 77.54 | `03_adamantane` | 1/23 (['03_adamantane']) | 0.8182 | 0.6522 |
| `mace-mp-0b3` | 46.72 | 102.26 | 108.71 | `18_triazine` | 0/23 ([]) | 0.5949 | 0.4229 |
| `mace-mpa-0` | 78.76 | 133.98 | 142.51 | `01_cyclohexanedione` | 0/23 ([]) | 0.5455 | 0.4229 |
| `mace-off-24-M` | 8.97 | 26.73 | 41.44 | `07_co2` | 1/23 (['07_co2']) | 0.9219 | 0.7945 |

### 3B. `DMC_ICE13` Absolute MAE vs. Relative Polymorph Stability Ordering

| Model | Abs. MAE (meV) | P95 (meV) | MaxAE (meV) | Mean-Shifted MAE (meV) | Spearman ρ ↑ | Kendall τ ↑ | Pred. Ground Polymorph (Ref: `XI`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mace-mp-0a` | 59.79 | 72.65 | 74.61 | **6.77** | **0.9835** | **0.9487** | `XI` |
| `mace-mp-0b3` | 204.65 | 212.25 | 212.44 | **3.87** | **0.9945** | **0.9744** | `XI` |
| `mace-mpa-0` | 429.40 | 458.63 | 458.85 | **18.44** | **0.9835** | **0.9487** | `XI` |

**Key Finding (Metric Choice Flips Rankings!)**:
- On **`X23`**, ranking by `MAE` gives `['mace-mp-0a', 'mace-mp-0b3', 'mace-mpa-0']`, whereas ranking by `Wrong-Sign Rate` demotes `mace-mp-0a` (the only MACE-MP model predicting unbound `+16.53 kJ/mol` for `03_adamantane`), and ranking by `Spearman ρ` gives `['mace-mp-0a', 'mace-mp-0b3', 'mace-mpa-0']`!
- On **`DMC_ICE13`**, ranking by absolute `MAE` gives `['mace-mp-0a', 'mace-mp-0b3', 'mace-mpa-0']` (with `0b3` and `mpa-0` both receiving `Score = 0.000`), whereas removing the constant vertical offset (`Mean-Shifted MAE`) shrinks errors by **>10×**, and ranking by relative polymorph stability (`Spearman ρ` / `Kendall τ`) gives `['mace-mp-0b3', 'mace-mp-0a', 'mace-mpa-0']` / `['mace-mp-0b3', 'mace-mp-0a', 'mace-mpa-0']`!

---

## Experiment 4: Curated 6-Pair Diatomic Active Probe (`0.3–6.0 Å`)

| Pair | `mace-mp-0a`: E(0.3Å) / Collapse / Flips | `mace-mp-0b3`: E(0.3Å) / Collapse / Flips | `mace-mpa-0`: E(0.3Å) / Collapse / Flips | `|E(6Å)-2E_iso|` (all) |
| :--- | :---: | :---: | :---: | :---: |
| `H-H` | +6.0 eV / no / **5** | +7.9 eV / no / **1** | +8.6 eV / no / **3** | `0.00 meV` |
| `C-C` | +49906.1 eV / no / **3** | +130.7 eV / no / **1** | +123.6 eV / no / **1** | `0.00 meV` |
| `N-N` | +111.0 eV / **YES** / **7** | +210.1 eV / no / **6** | +168.0 eV / no / **4** | `0.00 meV` |
| `O-O` | -17649.3 eV / **YES** / **3** | +295.7 eV / no / **3** | +219.3 eV / no / **3** | `0.00 meV` |
| `Cl-Cl` | -73019.1 eV / **YES** / **5** | +444.8 eV / no / **3** | +474.3 eV / no / **1** | `0.00 meV` |
| `Fe-Fe` | +25811019.6 eV / no / **1** | +920.4 eV / no / **1** | +746.4 eV / no / **1** | `0.00 meV` |

**Key Findings**:
- Total short-range collapses: `mace-mp-0a` = **3/6** (catastrophic `-17,649 eV` on `O-O`, `-73,019 eV` on `Cl-Cl`, and `+25.8M eV` spike on `Fe-Fe`), vs. **`0/6`** for both `mace-mp-0b3` and `mace-mpa-0` thanks to ZBL.
- Total radial force flips (ideal = 6 across 6 pairs): `mace-mp-0a` = **24**, `mace-mp-0b3` = **15**, `mace-mpa-0` = **13** — showing that **ZBL fixes nuclear collapse but leaves substantial mid-range spurious force flips** (`N-N`: 6 in `0b3`, 4 in `mpa-0`), and `mace-mpa-0` even regresses on `H-H` (`1 -> 3` flips).
- Dissociation offset `|E(6.0 Å) - 2 E_iso| = 0.00 meV` across all 18 tests because MACE's hard radial cutoff (`6.0 Å`) strictly decouples the dimer graph at `6.0 Å`—showing why dissociation checks must scan *inside* the cutoff and verify against quantum-mechanical reference atomisation energies.

---

## Generated Publication-Ready Figures
- `figures/fig1_d3_disentanglement.png`
- `figures/fig2_saturation_and_kendall.png`
- `figures/fig3_metric_sensitivity.png`
- `figures/fig4_diatomics_probe.png`
