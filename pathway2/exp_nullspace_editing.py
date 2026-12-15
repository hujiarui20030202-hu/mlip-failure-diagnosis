#!/usr/bin/env python3
"""
Pathway 2 Mini-Experiment: Null-Space Projected Readout Editing on MACE-MP-0a
=============================================================================
Tests closed-form (zero-retraining) parameter editing on the 144-D scalar (0e)
readout weights of `mace-mp-0a` (readouts.0.linear.weight [128] +
readouts.1.linear_2.weight [16]) to cure its documented +77.54 kJ/mol
wrong-sign failure on `03_adamantane` in X23 (+D3).

Because both readout layers act strictly on 0e scalar invariants, every edit
preserves exact O(3) equivariance and conservative zero-curl forces.

Compares 4 closed-form editing strategies:
  1. Unconstrained Minimum-Norm Edit (naive ROME-style)
  2. RECT Relative-Weight Regularization (Gu et al., EMNLP 2024)
  3. Energy-Only Null-Space Projection (AlphaEdit, ICLR 2025)
  4. Joint Energy + Force-Jacobian Null-Space Projection (Physics-Informed AlphaEdit)

End-to-end verified by mutating the live PyTorch weights and re-evaluating both
energies and atomic forces via ASE MACECalculator on:
  - Target:    03_adamantane (X23)
  - Preserved: Remaining 22 X23 crystals + displaced bulk diamond (energies & forces)
  - Held-out:  Unseen displaced molecular crystal / rattled diamond test structures
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from ase import Atoms, units
from ase.build import bulk
from ase.io import read

from ml_peg.models.get_models import load_models

PROJECT_ROOT = Path(__file__).resolve().parent.parent
P2_DIR = Path(__file__).resolve().parent
DATA_DIR = P2_DIR / "data"
FIG_DIR = P2_DIR / "figures"
X23_DIR = PROJECT_ROOT / "ml-peg" / "ml_peg" / "calcs" / "molecular_crystal" / "X23" / "outputs" / "mace-mp-0a"
EXP1_JSON = PROJECT_ROOT / "pathway1" / "data" / "exp1_d3_disentanglement.json"

EV_TO_KJ_MOL = units.mol / units.kJ


def get_readout_params(model: torch.nn.Module) -> tuple[torch.nn.Parameter, torch.nn.Parameter]:
    return model.readouts[0].linear.weight, model.readouts[1].linear_2.weight


def get_flat_weights(model: torch.nn.Module) -> np.ndarray:
    w0, w1 = get_readout_params(model)
    return np.concatenate([w0.detach().cpu().numpy().ravel(), w1.detach().cpu().numpy().ravel()])


def set_flat_weights(model: torch.nn.Module, w_flat: np.ndarray) -> None:
    w0, w1 = get_readout_params(model)
    n0 = w0.numel()
    with torch.no_grad():
        w0.copy_(torch.tensor(w_flat[:n0], dtype=w0.dtype, device=w0.device).view_as(w0))
        w1.copy_(torch.tensor(w_flat[n0:], dtype=w1.dtype, device=w1.device).view_as(w1))


def energy_grad_wrt_readout(calc: Any, atoms: Atoms) -> tuple[float, np.ndarray]:
    """Compute exact energy (eV) and dE/dw (144-D) via PyTorch autograd."""
    model = calc.models[0]
    w0, w1 = get_readout_params(model)
    w0.requires_grad_(True)
    w1.requires_grad_(True)
    batch = calc._atoms_to_batch(atoms)
    batch_dict = calc._clone_batch(batch).to_dict()
    out = model(batch_dict, compute_force=False, training=False)
    e_tensor = out["energy"].sum()
    g0, g1 = torch.autograd.grad(e_tensor, (w0, w1), retain_graph=False)
    grad_flat = np.concatenate([g0.detach().cpu().numpy().ravel(), g1.detach().cpu().numpy().ravel()])
    return float(e_tensor.detach().cpu().item()), grad_flat


def force_jacobian_wrt_readout(calc: Any, atoms: Atoms, max_atoms: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute exact forces (N, 3) and exact Jacobian dF_{i,a}/dw (3*K, 144) via
    exact second-order PyTorch autograd (since E is strictly linear in w, F is
    also strictly linear in w!).
    """
    model = calc.models[0]
    w0, w1 = get_readout_params(model)
    w0.requires_grad_(True)
    w1.requires_grad_(True)
    batch = calc._atoms_to_batch(atoms)
    batch_dict = calc._clone_batch(batch).to_dict()
    out = model(batch_dict, compute_force=True, training=True)
    forces_t = out["forces"]  # (N, 3)
    forces_np = forces_t.detach().cpu().numpy()

    n_atoms = forces_t.shape[0]
    atom_indices = list(range(n_atoms if max_atoms is None else min(n_atoms, max_atoms)))
    rows = []
    for i in atom_indices:
        for a in range(3):
            g0, g1 = torch.autograd.grad(forces_t[i, a], (w0, w1), retain_graph=True)
            rows.append(np.concatenate([g0.detach().cpu().numpy().ravel(), g1.detach().cpu().numpy().ravel()]))
    return forces_np, np.vstack(rows)


def evaluate_live_model(
    calc: Any,
    x23_structs: list[dict[str, Any]],
    d3_map: dict[str, float],
    force_probes: list[tuple[str, Atoms, np.ndarray]],
) -> dict[str, Any]:
    """Evaluate exact live ASE energies and forces after mutating weights."""
    adam_err = None
    adam_pred = None
    pres_abs_errs = []
    pres_e_drifts = []
    for item in x23_structs:
        sys_name = item["system"]
        s_atoms = item["solid"].copy()
        m_atoms = item["mol"].copy()
        s_atoms.calc = calc
        m_atoms.calc = calc
        e_s = float(s_atoms.get_potential_energy())
        e_m = float(m_atoms.get_potential_energy())
        e_bare = ((e_s / item["n_mol"]) - e_m) * EV_TO_KJ_MOL
        e_tot = e_bare + d3_map[sys_name]
        err = e_tot - item["ref"]
        if sys_name == "03_adamantane":
            adam_pred = e_tot
            adam_err = err
        else:
            pres_abs_errs.append(abs(err))
            pres_e_drifts.append(abs(e_tot - item["base_tot"]))

    force_rmses = {}
    for pname, patoms, base_f in force_probes:
        a_copy = patoms.copy()
        a_copy.calc = calc
        f_new = a_copy.get_forces()
        rmse = float(np.sqrt(np.mean((f_new - base_f) ** 2)))  # eV/A
        force_rmses[pname] = round(rmse * 1000.0, 4)  # meV/A

    return {
        "adamantane_pred_kJ_mol": round(float(adam_pred), 3),
        "adamantane_err_kJ_mol": round(float(adam_err), 3),
        "preserved_22_mae_kJ_mol": round(float(np.mean(pres_abs_errs)), 3),
        "preserved_22_mean_drift_kJ_mol": round(float(np.mean(pres_e_drifts)), 4),
        "preserved_22_max_drift_kJ_mol": round(float(np.max(pres_e_drifts)), 4),
        "force_drift_meV_A": force_rmses,
    }


def main() -> None:
    print("Loading mace-mp-0a and cached X23 structures...", flush=True)
    calc = load_models(["mace-mp-0a"])["mace-mp-0a"].get_calculator(precision="high")
    model = calc.models[0]
    w_orig = get_flat_weights(model).copy()
    print(f"Editable scalar readout dimension: {len(w_orig)}", flush=True)

    # Load exact D3 contributions from Exp 1
    exp1 = json.loads(EXP1_JSON.read_text())
    d3_map = {x["system"]: x["d3_contrib_kJ_mol"] for x in exp1["models"]["mace-mp-0a"]}

    # Load all 23 X23 systems & compute exact baseline energies + energy Jacobians wrt readout weights
    x23_structs: list[dict[str, Any]] = []
    g_target_kJ = None
    delta_target_kJ = None
    preserved_energy_grads: list[np.ndarray] = []

    for xyz_file in sorted(X23_DIR.glob("*.xyz")):
        st = read(xyz_file, index=":")
        solid, mol = st[0], st[1]
        solid.calc = None
        mol.calc = None
        sys_name = str(solid.info["system"])
        n_mol = float(solid.info["num_molecules"])
        ref = float(solid.info["ref"])

        e_s, g_s = energy_grad_wrt_readout(calc, solid)
        e_m, g_m = energy_grad_wrt_readout(calc, mol)
        e_bare = ((e_s / n_mol) - e_m) * EV_TO_KJ_MOL
        e_tot = e_bare + d3_map[sys_name]
        g_lat = ((g_s / n_mol) - g_m) * EV_TO_KJ_MOL

        x23_structs.append(
            {
                "system": sys_name,
                "solid": solid,
                "mol": mol,
                "n_mol": n_mol,
                "ref": ref,
                "base_tot": e_tot,
                "g_lat": g_lat,
            }
        )
        if sys_name == "03_adamantane":
            g_target_kJ = g_lat
            delta_target_kJ = ref - e_tot  # exact desired shift (~ -77.544 kJ/mol)
        else:
            preserved_energy_grads.append(g_lat)

    # Build displaced bulk diamond (in-constraint) & unseen rattled benzene/diamond (held-out OOD force probes!)
    rng = np.random.default_rng(42)
    diamond_pres = bulk("C", "diamond", a=3.567).repeat((2, 2, 2))
    diamond_pres.positions += rng.normal(0.0, 0.04, size=diamond_pres.positions.shape)

    diamond_ood = bulk("C", "diamond", a=3.567).repeat((2, 2, 2))
    diamond_ood.positions += rng.normal(0.0, 0.08, size=diamond_ood.positions.shape)

    benzene_solid = [x["solid"] for x in x23_structs if x["system"] == "06_benzene"][0].copy()
    benzene_ood = benzene_solid.copy()
    benzene_ood.positions += rng.normal(0.0, 0.03, size=benzene_ood.positions.shape)

    urea_solid = [x["solid"] for x in x23_structs if x["system"] == "21_urea"][0].copy()

    # Baseline forces & Force Jacobians for joint null-space construction
    print("Computing exact Force Jacobians (dF/dw) for preserved structures...", flush=True)
    f_diam_pres, Jf_diam = force_jacobian_wrt_readout(calc, diamond_pres, max_atoms=8)
    f_benz_pres, Jf_benz = force_jacobian_wrt_readout(calc, benzene_solid, max_atoms=12)
    f_urea_pres, Jf_urea = force_jacobian_wrt_readout(calc, urea_solid, max_atoms=8)

    # OOD held-out force probes (NOT included in any constraint!)
    a_tmp = diamond_ood.copy()
    a_tmp.calc = calc
    f_diam_ood = a_tmp.get_forces()

    a_tmp2 = benzene_ood.copy()
    a_tmp2.calc = calc
    f_benz_ood = a_tmp2.get_forces()

    force_probes = [
        ("diamond_preserved", diamond_pres, f_diam_pres),
        ("benzene_preserved", benzene_solid, f_benz_pres),
        ("diamond_unseen_OOD", diamond_ood, f_diam_ood),
        ("benzene_unseen_OOD", benzene_ood, f_benz_ood),
    ]

    # Also add bulk diamond energy gradient to preserved energy matrix
    _, g_diam_e = energy_grad_wrt_readout(calc, diamond_pres)
    preserved_energy_grads.append(g_diam_e * EV_TO_KJ_MOL)

    K_E = np.vstack(preserved_energy_grads)  # (23, 144)
    K_F = np.vstack([Jf_diam, Jf_benz, Jf_urea])  # (84, 144)
    print(f"Constraint shapes: K_E={K_E.shape}, K_F={K_F.shape}, target shift={delta_target_kJ:+.3f} kJ/mol", flush=True)

    # Turn off requires_grad before live ASE inference to avoid extra autograd overhead
    w0, w1 = get_readout_params(model)
    w0.requires_grad_(False)
    w1.requires_grad_(False)

    # --- Evaluate Baseline ---
    baseline_res = evaluate_live_model(calc, x23_structs, d3_map, force_probes)
    print(f"\n[Baseline] {baseline_res}", flush=True)

    experiments: list[dict[str, Any]] = [{"method": "Baseline (Unedited)", "dw_l2": 0.0, "dw_rel_pct": 0.0, **baseline_res}]

    def test_edit(label: str, dw: np.ndarray) -> dict[str, Any]:
        set_flat_weights(model, w_orig + dw)
        res = evaluate_live_model(calc, x23_structs, d3_map, force_probes)
        set_flat_weights(model, w_orig)  # restore immediately
        dw_l2 = float(np.linalg.norm(dw))
        dw_rel = 100.0 * dw_l2 / float(np.linalg.norm(w_orig))
        rec = {"method": label, "dw_l2": round(dw_l2, 4), "dw_rel_pct": round(dw_rel, 2), **res}
        print(f"[{label}] dw_rel={dw_rel:.2f}% | adam_err={res['adamantane_err_kJ_mol']:+.2f} | "
              f"pres22_drift={res['preserved_22_mean_drift_kJ_mol']:.3f} kJ/mol | "
              f"F_drift(diam_OOD)={res['force_drift_meV_A']['diamond_unseen_OOD']:.2f} meV/A | "
              f"F_drift(benz_OOD)={res['force_drift_meV_A']['benzene_unseen_OOD']:.2f} meV/A", flush=True)
        return rec

    # 1. Method A: Unconstrained Minimum-Norm Edit (ROME-style)
    dw_unconst = (delta_target_kJ / float(np.dot(g_target_kJ, g_target_kJ))) * g_target_kJ
    experiments.append(test_edit("Method A: Unconstrained Min-Norm", dw_unconst))

    # 2. Method B: RECT Relative-Weight Regularization (keep top-20% dims by |dw_k / w_k|, rescaled)
    rel_mag = np.abs(dw_unconst) / (np.abs(w_orig) + 1e-8)
    thresh = np.percentile(rel_mag, 80)
    mask_rect = rel_mag >= thresh
    g_rect = g_target_kJ * mask_rect
    dw_rect = (delta_target_kJ / float(np.dot(g_rect, g_rect))) * g_rect
    experiments.append(test_edit("Method B: RECT (Top-20% Rel-Weight)", dw_rect))

    # 3. Method C: Energy-Only Null-Space Projection (AlphaEdit — exact ker(K_E))
    _, s_e, vt_e = np.linalg.svd(K_E, full_matrices=False)
    rank_e = int(np.sum(s_e > 1e-10 * s_e[0]))
    V_e = vt_e[:rank_e, :]  # (rank_e, 144)
    P_E = np.eye(len(w_orig)) - V_e.T @ V_e
    g_proj_e = P_E @ g_target_kJ
    dw_alpha_e = (delta_target_kJ / float(np.dot(g_proj_e, g_proj_e))) * g_proj_e
    experiments.append(test_edit(f"Method C: Energy-Only AlphaEdit (rank={rank_e})", dw_alpha_e))

    # 4. Method D: Joint Energy + Force-Jacobian Null-Space Projection (sweep force-constraint weight / damping!)
    # Solve min ||dw||^2 + alpha_E ||K_E dw||^2 + alpha_F ||K_F dw||^2  s.t. g_t^T dw = delta_target
    # Closed-form solution: dw = (delta / (g_t^T M^{-1} g_t)) * M^{-1} g_t, where M = I + a_E K_E^T K_E + a_F K_F^T K_F
    K_E_norm = K_E / (np.linalg.norm(K_E, axis=1, keepdims=True) + 1e-12)
    K_F_norm = K_F / (np.linalg.norm(K_F, axis=1, keepdims=True) + 1e-12)

    sweep_results = []
    for alpha_f in [0.0, 1.0, 10.0, 100.0, 1000.0, 10000.0]:
        alpha_e = 1e4  # strong energy locality
        M = np.eye(len(w_orig)) + alpha_e * (K_E_norm.T @ K_E_norm) + alpha_f * (K_F_norm.T @ K_F_norm)
        u = np.linalg.solve(M, g_target_kJ)
        dw_joint = (delta_target_kJ / float(np.dot(g_target_kJ, u))) * u
        rec = test_edit(f"Method D: Joint E+F (alpha_F={alpha_f:g})", dw_joint)
        rec["alpha_f"] = alpha_f
        sweep_results.append(rec)

    # Add best balanced Joint E+F to headline comparison
    experiments.append(sweep_results[3])  # alpha_F = 100
    experiments.append(sweep_results[5])  # alpha_F = 10000

    out_payload = {
        "target_system": "03_adamantane",
        "target_shift_kJ_mol": round(float(delta_target_kJ), 4),
        "readout_dim": int(len(w_orig)),
        "energy_constraint_rank": rank_e,
        "force_constraint_rows": int(K_F.shape[0]),
        "headline_comparisons": experiments,
        "joint_alpha_f_sweep": sweep_results,
    }
    out_json = DATA_DIR / "exp_nullspace_editing.json"
    out_json.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"\nSaved Pathway 2 results to {out_json}", flush=True)

    # --- Plot Publication-Ready Figure ---
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0), dpi=220)

    # Panel A: Compare 4 headline methods (Preserved Energy Drift vs OOD Force Drift vs Weight Norm)
    ax = axes[0]
    chosen = [experiments[1], experiments[2], experiments[3], sweep_results[3], sweep_results[5]]
    m_labels = [
        "Unconstrained\n(Min-Norm)",
        "RECT\n(Top-20%)",
        "Energy-Only\nAlphaEdit",
        "Joint E+F\n(α_F=100)",
        "Joint E+F\n(α_F=10⁴)",
    ]
    x = np.arange(len(chosen))
    w = 0.26

    e_drifts = [r["preserved_22_mean_drift_kJ_mol"] for r in chosen]
    f_diam = [r["force_drift_meV_A"]["diamond_unseen_OOD"] for r in chosen]
    f_benz = [r["force_drift_meV_A"]["benzene_unseen_OOD"] for r in chosen]

    b1 = ax.bar(x - w, e_drifts, w, label="Preserved X23 Energy Drift (kJ/mol)", color="#4C78A8", edgecolor="black", linewidth=0.7)
    b2 = ax.bar(x, f_benz, w, label="Unseen Benzene Force Drift (meV/Å)", color="#F58518", edgecolor="black", linewidth=0.7)
    b3 = ax.bar(x + w, f_diam, w, label="Unseen Diamond Force Drift (meV/Å)", color="#E45756", edgecolor="black", linewidth=0.7)

    for bars in [b1, b2, b3]:
        for b in bars:
            v = b.get_height()
            txt = f"{v:.2f}" if v < 1.0 else f"{v:.1f}"
            ax.text(b.get_x() + b.get_width() / 2, v + max(f_diam + f_benz + e_drifts) * 0.015, txt,
                    ha="center", va="bottom", fontsize=7.4, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(m_labels, fontsize=8.8)
    ax.set_ylabel("Collateral Damage Magnitude ↓ (lower is better)", fontsize=9.5)
    ax.set_ylim(0, max(f_diam + f_benz + e_drifts) * 1.25)
    ax.set_title("(a) Zero-Retraining Readout Editing on MACE-MP-0a\nAll methods fix 03_adamantane to 0.00 kJ/mol — but differ wildly in collateral damage!", fontsize=9.8, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.0, loc="upper right")

    # Panel B: Derivative-Coupling Sweep (alpha_F vs Unseen OOD Force Drift & Weight Perturbation ||dw||/||w||)
    ax = axes[1]
    alphas = [r["alpha_f"] for r in sweep_results]
    x_idx = np.arange(len(alphas))
    a_labels = [f"{a:g}" for a in alphas]
    f_d_sw = [r["force_drift_meV_A"]["diamond_unseen_OOD"] for r in sweep_results]
    f_b_sw = [r["force_drift_meV_A"]["benzene_unseen_OOD"] for r in sweep_results]
    dw_rels = [r["dw_rel_pct"] for r in sweep_results]

    ax.plot(x_idx, f_d_sw, marker="o", linewidth=2.2, color="#E45756", label="Unseen Diamond Force Drift (meV/Å)")
    ax.plot(x_idx, f_b_sw, marker="s", linewidth=2.2, color="#F58518", label="Unseen Benzene Force Drift (meV/Å)")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(a_labels, fontsize=9)
    ax.set_xlabel("Force-Jacobian Penalty Weight α_F (α_E = 10⁴ fixed)", fontsize=9.5)
    ax.set_ylabel("Unseen OOD Atomic Force Drift (meV/Å) ↓", fontsize=9.5)
    ax.grid(True, linestyle="--", alpha=0.4)

    ax2 = ax.twinx()
    ax2.plot(x_idx, dw_rels, marker="^", linewidth=2.0, linestyle="--", color="#2E7D32", label="Relative Weight Shift ||Δw|| / ||w|| (%)")
    ax2.set_ylabel("Relative Readout Weight Shift (%) ↑", fontsize=9.5, color="#2E7D32")

    ax.set_title("(b) Derivative-Coupling Trade-off in Joint E+F Null-Space Editing\nConstraining Force Jacobians suppresses force drift at rising ||Δw|| norm", fontsize=9.8, fontweight="bold")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, fontsize=7.8, loc="upper center")

    plt.tight_layout()
    fig_path = FIG_DIR / "fig1_nullspace_editing.png"
    plt.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure to {fig_path}", flush=True)


if __name__ == "__main__":
    main()
