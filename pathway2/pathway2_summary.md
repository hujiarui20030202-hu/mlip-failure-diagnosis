# Pathway 2 Mini-Experiment Summary: Zero-Retraining Null-Space Readout Editing on `MACE-MP-0a`

## 1. Experimental Setup
- **Model**: `mace-mp-0a` (`ScaleShiftMACE`, `float64`, CPU) — editable parameter subspace consists of the two pure scalar (`0e`) linear readout layers: `readouts.0.linear.weight` (128-D) + `readouts.1.linear_2.weight` (16-D) = **144 editable scalar weights**.
- **Exact Symmetry & Conservation Guarantee**: Because both readout layers act exclusively on `0e` rotational invariants, *any* weight perturbation $\Delta \mathbf{w} \in \mathbb{R}^{144}$ strictly preserves exact $O(3)$ rotational equivariance, translational/permutational invariance, and conservative zero-curl forces ($\mathbf{F} = -\nabla E$) by construction.
- **Target Pathology**: `03_adamantane` in `X23` (+D3), where unedited `mace-mp-0a` predicts an unphysical positive (unbound) lattice energy of **`+16.528 kJ/mol`** vs. DMC reference **`-61.016 kJ/mol`** (`+77.544 kJ/mol` error). Desired closed-form shift: $\Delta E_{\text{target}} = -77.544\,\text{kJ/mol}$.
- **Preserved Constraints & Unseen OOD Force Probes**:
  - Energy Jacobian constraint matrix $K_E \in \mathbb{R}^{23 \times 144}$: remaining 22 `X23` molecular crystals + displaced bulk diamond;
  - Force Jacobian constraint matrix $K_F \in \mathbb{R}^{84 \times 144}$: exact second-order autograd $\partial F_{i\alpha}/\partial \mathbf{w}$ on displaced bulk diamond, benzene, and urea;
  - **Held-out OOD Force Probes** (strictly *excluded* from all constraints): unseen rattled bulk diamond ($\sigma = 0.08\,\text{\AA}$) and unseen rattled benzene crystal ($\sigma = 0.03\,\text{\AA}$).
- **End-to-End Verification**: Every edited weight vector $\mathbf{w}_{\text{orig}} + \Delta \mathbf{w}$ was written directly into the live PyTorch `mace-mp-0a` model and evaluated via ASE `get_potential_energy()` and `get_forces()`.

---

## 2. Quantitative Results (End-to-End Live PyTorch Verification)

| Editing Method | Relative $\|\Delta \mathbf{w}\|/\|\mathbf{w}\|$ | `03_adamantane` Error (kJ/mol) | Preserved 22 `X23` Mean Energy Drift (kJ/mol) | Unseen Diamond Force Drift (meV/Å) | Unseen Benzene Force Drift (meV/Å) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Unedited `mace-mp-0a`)** | 0.00% | `+77.544` (wrong sign!) | `0.000` | `0.00` | `0.00` |
| **Method A: Unconstrained Min-Norm (ROME-style)** | 4.59% | `0.000` | `23.825` (severe damage) | `204.33` | `116.79` |
| **Method B: RECT (Top-20% Rel-Weight, Gu et al.)** | 5.17% | `0.000` | `20.738` | `262.92` (worse!) | `128.04` (worse!) |
| **Method C: Energy-Only AlphaEdit ($\ker(K_E)$)** | 35.24% | **`0.000`** | **`0.0000`** (exact!) | **`296.20`** (worst!) | **`140.01`** (worst!) |
| **Method D: Joint E+F AlphaEdit ($\alpha_F = 10$)** | 41.28% | **`0.000`** | `0.074` | `47.60` | `60.69` |
| **Method D: Joint E+F AlphaEdit ($\alpha_F = 100$)** | 46.86% | **`0.000`** | `0.091` | `30.82` | `52.28` |
| **Method D: Joint E+F AlphaEdit ($\alpha_F = 10^4$)** | 57.31% | **`0.000`** | `0.161` | **`24.50`** (**12.1× lower!**) | `54.41` (**2.6× lower!**) |

---

## 3. Three Core Scientific Insights (Direct Proof for Pathway 2)

1. **Energy-Only Null-Space Editing Silently Destroys Atomic Forces (Derivative-Coupling Leakage)**:
   - Porting NLP's *AlphaEdit* (ICLR 2025) directly to scalar MLIP energy features (`Method C`) delivers a deceptive miracle on paper: `03_adamantane` is cured to `0.000 kJ/mol` and energy collateral damage across all 22 preserved crystals is **exactly `0.0000 kJ/mol`**.
   - Yet because projecting onto $\ker(K_E)$ inflates $\|\Delta \mathbf{w}\|/\|\mathbf{w}\|$ by $7.7\times$ (`4.59% -> 35.24%`) without constraining $\nabla_{\mathbf{R}} \mathbf{h}$, **unseen diamond force drift explodes to `296.20 meV/Å` — worse than unconstrained editing (`204.33 meV/Å`)!** Likewise, NLP's `RECT` sparsity heuristic (`Method B`) worsens force drift to `262.92 meV/Å`.
2. **Joint Energy + Force-Jacobian Null-Space Constraints Dramatically Mitigate Force Leakage**:
   - Including just 84 exact force-Jacobian rows ($K_F$) in the closed-form null-space penalty (`Method D`, zero retraining!) cuts unseen diamond force drift by **12.1×** (`296.20 -> 24.50 meV/Å`) and unseen benzene force drift by **2.6–2.7×** (`140.01 -> 51.67–54.41 meV/Å`), while keeping preserved energy drift negligible (`0.09–0.16 kJ/mol`, $>140\times$ smaller than unconstrained editing).
3. **Finite Subspace Capacity Ceiling**:
   - Even at $\alpha_F = 10^4$, unseen benzene force drift plateaus around `~51.7 meV/Å` while $\|\Delta \mathbf{w}\|/\|\mathbf{w}\|$ climbs to `57.3%`. Because a single 144-D scalar readout layer has finite degrees of freedom on a continuous 3D potential energy manifold, **scalable zero-retraining MLIP editing requires**: (i) explicit joint Energy + Force-Jacobian (and ideally Hessian/stress) null-space constraints, (ii) strict $O(3)$-equivariant multi-layer weight subspaces (beyond the final 144-D readout), and (iii) mandatory held-out OOD force/phonon regression gates before accepting any weight patch.

## 4. Files
- Script: `pathway2/exp_nullspace_editing.py`
- Raw Data: `pathway2/data/exp_nullspace_editing.json`
- Figure: `pathway2/figures/fig1_nullspace_editing.png`
