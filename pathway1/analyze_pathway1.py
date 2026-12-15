#!/usr/bin/env python3
"""
Pathway 1 Master Analysis & Publication-Ready Plotting Script
=============================================================
Aggregates all 4 Pathway 1 experiments into JSON + Markdown + 4 high-DPI PNGs:
  - Exp 1: Bare MACE vs MACE+D3 (+ mace-off-24-M control) on X23
  - Exp 2: 7-benchmark saturation (spread, ceiling/floor clipping) & 7x7 Kendall's tau
  - Exp 3: Aggregation metric sensitivity (MAE, P95, MaxAE, Wrong-Sign, Spearman/Kendall on DMC_ICE13)
  - Exp 4: Curated 6-pair diatomic active probe (collapse, force flips, dissociation limit)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import kendalltau, spearmanr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
P1_DIR = Path(__file__).resolve().parent
DATA_DIR = P1_DIR / "data"
FIG_DIR = P1_DIR / "figures"
APP_DATA = PROJECT_ROOT / "ml-peg" / "ml_peg" / "app" / "data"

MODELS_3 = ["mace-mp-0a", "mace-mp-0b3", "mace-mpa-0"]
MODEL_LABELS_3 = ["MACE-MP-0a", "MACE-MP-0b3", "MACE-MPA-0"]
COLORS_3 = ["#4C78A8", "#F58518", "#E45756"]


# ---------------------------------------------------------------------------
# Experiment 2: 7-Benchmark Saturation & Kendall's Tau Matrix
# ---------------------------------------------------------------------------
def run_exp2_analysis() -> dict[str, Any]:
    bench_specs = [
        ("extensivity", APP_DATA / "physicality/extensivity/extensivity_metrics_table.json", "ΔE", "lower"),
        ("rotational_sym", APP_DATA / "physicality/rotational_symmetry/rotational_symmetry_metrics_table.json", "Max ΔE", "lower"),
        ("jacobian_sym", APP_DATA / "physicality/jacobian_symmetry/jacobian_symmetry_metrics_table.json", "mean lambda", "lower"),
        ("lattice_consts", APP_DATA / "bulk_crystal/lattice_constants/lattice_constants_metrics_table.json", "MAE (Experimental)", "lower"),
        ("phonons_diamond", APP_DATA / "bulk_crystal/phonons_diamond/phonons_diamond_bands_table.json", "Band MAE", "lower"),
        ("DMC_ICE13", APP_DATA / "molecular_crystal/DMC_ICE13/dmc_ice13_metrics_table.json", "MAE", "lower"),
        ("X23", APP_DATA / "molecular_crystal/X23/x23_metrics_table.json", "MAE", "lower"),
    ]

    benchmarks: dict[str, Any] = {}
    for bname, path, primary_col, direction in bench_specs:
        raw = json.loads(path.read_text())
        by_id = {r["id"]: r for r in raw["data"] if r.get("id") in MODELS_3}
        scores = [float(by_id[m]["Score"]) for m in MODELS_3]
        metrics = [float(by_id[m][primary_col]) for m in MODELS_3]
        score_spread = float(max(scores) - min(scores))
        metric_ratio = float(max(metrics) / min(metrics)) if min(metrics) > 0 else float("inf")
        # Ranking vector: higher performance = better (negate when lower is better)
        perf_vec = [-v if direction == "lower" else v for v in metrics]
        order = [MODELS_3[i] for i in np.argsort(metrics)]
        benchmarks[bname] = {
            "primary_metric": primary_col,
            "scores": {m: s for m, s in zip(MODELS_3, scores)},
            "metrics": {m: v for m, v in zip(MODELS_3, metrics)},
            "score_spread": score_spread,
            "metric_max_over_min": round(metric_ratio, 3) if np.isfinite(metric_ratio) else None,
            "floor_clipped_count": int(sum(1 for s in scores if s == 0.0)),
            "ceiling_saturated": bool(min(scores) > 0.99),
            "best_to_worst_by_metric": order,
            "perf_vec": perf_vec,
        }

    bnames = [b[0] for b in bench_specs]
    n = len(bnames)
    tau_metric = np.zeros((n, n))
    tau_score = np.zeros((n, n))
    for i, bi in enumerate(bnames):
        for j, bj in enumerate(bnames):
            t_m, _ = kendalltau(benchmarks[bi]["perf_vec"], benchmarks[bj]["perf_vec"])
            s_i = [benchmarks[bi]["scores"][m] for m in MODELS_3]
            s_j = [benchmarks[bj]["scores"][m] for m in MODELS_3]
            t_s, _ = kendalltau(s_i, s_j)
            tau_metric[i, j] = float(t_m) if not np.isnan(t_m) else 0.0
            tau_score[i, j] = float(t_s) if not np.isnan(t_s) else 0.0

    out = {
        "benchmark_names": bnames,
        "benchmarks": benchmarks,
        "kendall_tau_by_raw_metric": np.round(tau_metric, 4).tolist(),
        "kendall_tau_by_mlpeg_score": np.round(tau_score, 4).tolist(),
    }
    (DATA_DIR / "exp2_saturation_and_kendall.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Experiment 3: Aggregation Metric Sensitivity Audit (X23 & DMC_ICE13)
# ---------------------------------------------------------------------------
def run_exp3_analysis(exp1_data: dict[str, Any]) -> dict[str, Any]:
    # --- Part A: X23 (3 MACE-MP +D3 + mace-off-24-M control) ---
    x23_audit: dict[str, Any] = {}
    for m in ["mace-mp-0a", "mace-mp-0b3", "mace-mpa-0", "mace-off-24-M"]:
        items = exp1_data["models"][m]
        refs = np.array([x["ref_kJ_mol"] for x in items])
        preds = np.array([x["total_pred_kJ_mol"] for x in items])
        errs = preds - refs
        abs_errs = np.abs(errs)
        rho, _ = spearmanr(refs, preds)
        tau, _ = kendalltau(refs, preds)
        wrong_sign = [x["system"] for x in items if x["total_pred_kJ_mol"] > 0]
        worst_idx = int(np.argmax(abs_errs))
        x23_audit[m] = {
            "MAE_kJ_mol": round(float(np.mean(abs_errs)), 3),
            "RMSE_kJ_mol": round(float(np.sqrt(np.mean(errs ** 2))), 3),
            "P95_kJ_mol": round(float(np.percentile(abs_errs, 95)), 3),
            "MaxAE_kJ_mol": round(float(np.max(abs_errs)), 3),
            "worst_system": items[worst_idx]["system"],
            "wrong_sign_count": len(wrong_sign),
            "wrong_sign_rate_pct": round(100.0 * len(wrong_sign) / len(items), 2),
            "wrong_sign_systems": wrong_sign,
            "spearman_rho": round(float(rho), 4),
            "kendall_tau": round(float(tau), 4),
        }

    # --- Part B: DMC_ICE13 (13 ice polymorphs) ---
    ice_fig = json.loads((APP_DATA / "molecular_crystal/DMC_ICE13/figure_lattice_energies.json").read_text())
    ice_audit: dict[str, Any] = {}
    ice_per_system: dict[str, list[dict[str, Any]]] = {}

    for tr in ice_fig["data"]:
        m = tr.get("name")
        if m in MODELS_3:
            polys = [c[0] for c in tr["customdata"]]
            refs = np.array(tr["x"], dtype=float)
            preds = np.array(tr["y"], dtype=float)
            errs = preds - refs
            abs_errs = np.abs(errs)
            # Relative stability wrt lowest-energy reference polymorph (or mean-centered!)
            ref_rel = refs - np.min(refs)
            pred_rel = preds - np.min(preds)
            rel_mae = float(np.mean(np.abs(pred_rel - ref_rel)))
            # Mean-shifted MAE (removes pure constant vertical offset)
            shifted_mae = float(np.mean(np.abs((preds - np.mean(errs)) - refs)))

            rho, _ = spearmanr(refs, preds)
            tau, _ = kendalltau(refs, preds)
            wrong_sign = [p for p, y in zip(polys, preds) if y > 0]
            worst_idx = int(np.argmax(abs_errs))

            ice_per_system[m] = [
                {
                    "polymorph": p,
                    "ref_meV": round(float(r), 3),
                    "pred_meV": round(float(y), 3),
                    "err_meV": round(float(y - r), 3),
                }
                for p, r, y in zip(polys, refs, preds)
            ]
            ice_audit[m] = {
                "MAE_meV": round(float(np.mean(abs_errs)), 3),
                "ME_meV": round(float(np.mean(errs)), 3),
                "P95_meV": round(float(np.percentile(abs_errs, 95)), 3),
                "MaxAE_meV": round(float(np.max(abs_errs)), 3),
                "worst_polymorph": polys[worst_idx],
                "wrong_sign_count": len(wrong_sign),
                "mean_shifted_MAE_meV": round(shifted_mae, 3),
                "rel_to_ground_MAE_meV": round(rel_mae, 3),
                "spearman_rho": round(float(rho), 4),
                "kendall_tau": round(float(tau), 4),
                "predicted_ground_polymorph": polys[int(np.argmin(preds))],
                "reference_ground_polymorph": polys[int(np.argmin(refs))],
            }

    # Compute rankings by different metrics across the 3 MACE-MP models
    def rank_lower(d: dict[str, Any], key: str) -> list[str]:
        return sorted(MODELS_3, key=lambda m: d[m][key])

    def rank_higher(d: dict[str, Any], key: str) -> list[str]:
        return sorted(MODELS_3, key=lambda m: d[m][key], reverse=True)

    rankings = {
        "X23_by_MAE": rank_lower(x23_audit, "MAE_kJ_mol"),
        "X23_by_P95": rank_lower(x23_audit, "P95_kJ_mol"),
        "X23_by_MaxAE": rank_lower(x23_audit, "MaxAE_kJ_mol"),
        "X23_by_WrongSign": rank_lower(x23_audit, "wrong_sign_count"),
        "X23_by_Spearman": rank_higher(x23_audit, "spearman_rho"),
        "DMC_ICE13_by_MAE": rank_lower(ice_audit, "MAE_meV"),
        "DMC_ICE13_by_P95": rank_lower(ice_audit, "P95_meV"),
        "DMC_ICE13_by_MaxAE": rank_lower(ice_audit, "MaxAE_meV"),
        "DMC_ICE13_by_MeanShiftedMAE": rank_lower(ice_audit, "mean_shifted_MAE_meV"),
        "DMC_ICE13_by_Spearman": rank_higher(ice_audit, "spearman_rho"),
        "DMC_ICE13_by_Kendall": rank_higher(ice_audit, "kendall_tau"),
    }

    out = {"X23": x23_audit, "DMC_ICE13": ice_audit, "DMC_ICE13_per_system": ice_per_system, "rankings": rankings}
    (DATA_DIR / "exp3_metric_sensitivity.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Publication-Ready Figures (4 Figures)
# ---------------------------------------------------------------------------
def plot_fig1_d3_disentanglement(exp1_data: dict[str, Any]) -> None:
    models = ["mace-mp-0a", "mace-mp-0b3", "mace-mpa-0", "mace-off-24-M"]
    labels = ["MACE-MP-0a\n(PBE)", "MACE-MP-0b3\n(PBE+ZBL)", "MACE-MPA-0\n(PBE+sAlex)", "MACE-OFF24-M\n(Native vdW)"]
    summ = exp1_data["summary"]

    bare_maes = [summ[m]["bare_mae_kJ_mol"] for m in models]
    tot_maes = [summ[m]["total_mae_kJ_mol"] for m in models]
    bare_mes = [summ[m]["bare_me_kJ_mol"] for m in models]
    d3_contribs = [summ[m]["mean_d3_contrib_kJ_mol"] for m in models]
    tot_mes = [summ[m]["total_me_kJ_mol"] for m in models]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=220)
    x = np.arange(len(models))
    w = 0.35

    # Panel A: Bare vs +D3 MAE (showing internal ranking flip!)
    ax = axes[0]
    b1 = ax.bar(x - w / 2, bare_maes, w, label="Bare MLIP (D3 OFF)", color="#6BAED6", edgecolor="black", linewidth=0.7)
    b2 = ax.bar(x + w / 2, tot_maes, w, label="ML-PEG Default (+D3 if non-vdW)", color="#DE2D26", edgecolor="black", linewidth=0.7)
    # Highlight native vdW model bar in green
    b1[3].set_facecolor("#31A354")
    b2[3].set_facecolor("#31A354")
    b2[3].set_hatch("//")

    for b, v in zip(b1, bare_maes):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    for idx, (b, v) in enumerate(zip(b2, tot_maes)):
        lbl = f"{v:.1f}" if idx < 3 else f"{v:.1f}\n(no D3)"
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, lbl, ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#8B0000" if idx < 3 else "#1B5E20")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("X23 Lattice Energy MAE (kJ/mol) ↓", fontsize=10)
    ax.set_ylim(0, 96)
    ax.set_title("(a) Toggling D3 Flips Model Ranking Within X23\nBare: 0b3 < MPA-0 < 0a  vs.  +D3: 0a < 0b3 < MPA-0", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.5, loc="upper left")

    # Panel B: Signed Error Decomposition (Bare ME + D3 = Total ME)
    ax = axes[1]
    ax.axhline(0, color="black", linewidth=1.0)
    ax.bar(x - 0.25, bare_mes, 0.24, label="Bare MLIP Mean Error", color="#4C78A8", edgecolor="black", linewidth=0.7)
    ax.bar(x, d3_contribs, 0.24, label="Post-hoc D3 Contribution (-50.0 kJ/mol)", color="#F58518", edgecolor="black", linewidth=0.7)
    ax.bar(x + 0.25, tot_mes, 0.24, label="Total Composite Mean Error", color="#E45756", edgecolor="black", linewidth=0.7)

    for i in range(len(models)):
        for dx, val in [(-0.25, bare_mes[i]), (0.0, d3_contribs[i]), (0.25, tot_mes[i])]:
            if i == 3 and dx == 0.0:
                continue
            va = "bottom" if val >= 0 else "top"
            pad = 2.0 if val >= 0 else -2.5
            ax.text(i + dx, val + pad, f"{val:+.1f}", ha="center", va=va, fontsize=7.6, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Mean Signed Error (Pred − Ref, kJ/mol)", fontsize=10)
    ax.set_ylim(-95, 62)
    ax.set_title("(b) Error Decomposition: Intrinsic Overbinding vs. D3 Stacking\nMACE-MPA-0 already overbinds bare (-28.8) before D3 (-50.0)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.2, loc="upper right")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_d3_disentanglement.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_saturation_and_kendall(exp2_data: dict[str, Any]) -> None:
    bnames = exp2_data["benchmark_names"]
    nice_names = [
        "Extensivity",
        "Rotational Sym.",
        "Jacobian Sym.",
        "Lattice Consts",
        "Phonons Diamond",
        "DMC_ICE13 (+D3)",
        "X23 (+D3)",
    ]
    spreads = [exp2_data["benchmarks"][b]["score_spread"] for b in bnames]
    tau_mat = np.array(exp2_data["kendall_tau_by_raw_metric"])

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=220, gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Panel A: Benchmark Discriminative Spread (Ceiling & Floor Saturation)
    ax = axes[0]
    y_pos = np.arange(len(bnames))
    bar_colors = []
    for b in bnames:
        info = exp2_data["benchmarks"][b]
        if info["ceiling_saturated"]:
            bar_colors.append("#9E9E9E")  # ceiling saturated
        elif info["floor_clipped_count"] >= 2:
            bar_colors.append("#FF7043")  # floor-clipped
        else:
            bar_colors.append("#1E88E5")

    bars = ax.barh(y_pos, spreads, color=bar_colors, edgecolor="black", linewidth=0.7, height=0.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(nice_names, fontsize=9.5, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("ML-PEG Normalized Score Spread (max − min across 3 MACE models)", fontsize=9.5)
    ax.set_xlim(0, 0.85)
    ax.set_title("(a) Benchmark Distinguishability & Saturation Modes\nGray = Ceiling-Saturated (~1.0); Orange = Floor-Clipped Tie (0.0)", fontsize=10.2, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    for idx, (b, sp) in enumerate(zip(bnames, spreads)):
        info = exp2_data["benchmarks"][b]
        if sp < 1e-4:
            txt = f"{sp:.1e}  [Ceiling ~1.0]"
        elif info["ceiling_saturated"]:
            txt = f"{sp:.4f}  [Ceiling >0.99]"
        elif info["floor_clipped_count"] >= 2:
            txt = f"{sp:.3f}  [2 models clipped to 0.0!]"
        else:
            txt = f"{sp:.3f}"
        ax.text(sp + 0.015, idx, txt, va="center", ha="left", fontsize=8.4, fontweight="bold",
                color="#B71C1C" if info["floor_clipped_count"] >= 2 else "#222222")

    # Panel B: 7x7 Kendall's Tau Rank Correlation Matrix (on raw continuous primary metrics)
    ax = axes[1]
    im = ax.imshow(tau_mat, cmap="RdBu", vmin=-1.0, vmax=1.0)
    ax.set_xticks(range(len(bnames)))
    ax.set_yticks(range(len(bnames)))
    ax.set_xticklabels(nice_names, rotation=38, ha="right", fontsize=8.8)
    ax.set_yticklabels(nice_names, fontsize=8.8)
    for i in range(len(bnames)):
        for j in range(len(bnames)):
            val = tau_mat[i, j]
            color = "white" if abs(val) > 0.65 else "black"
            ax.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=8.5, fontweight="bold", color=color)

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Kendall's τ (Raw Primary Metric Ranking)", fontsize=9)
    ax.set_title("(b) 7×7 Cross-Benchmark Kendall's τ Matrix\nPhonons Inverts (−1.00) vs. Lattice Consts, DMC_ICE13 & X23", fontsize=10.2, fontweight="bold")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_saturation_and_kendall.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_metric_sensitivity(exp3_data: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0), dpi=220)

    # Panel A: X23 Metric Sensitivity (MAE, P95, MaxAE + Wrong-Sign callout)
    ax = axes[0]
    models_x23 = ["mace-mp-0a", "mace-mp-0b3", "mace-mpa-0", "mace-off-24-M"]
    labels_x23 = ["MACE-MP-0a\n(+D3)", "MACE-MP-0b3\n(+D3)", "MACE-MPA-0\n(+D3)", "MACE-OFF24-M\n(Native)"]
    x = np.arange(len(models_x23))
    w = 0.25

    maes = [exp3_data["X23"][m]["MAE_kJ_mol"] for m in models_x23]
    p95s = [exp3_data["X23"][m]["P95_kJ_mol"] for m in models_x23]
    maxs = [exp3_data["X23"][m]["MaxAE_kJ_mol"] for m in models_x23]
    ws = [exp3_data["X23"][m]["wrong_sign_count"] for m in models_x23]

    b1 = ax.bar(x - w, maes, w, label="MAE", color="#4C78A8", edgecolor="black", linewidth=0.7)
    b2 = ax.bar(x, p95s, w, label="P95 Tail Error", color="#F58518", edgecolor="black", linewidth=0.7)
    b3 = ax.bar(x + w, maxs, w, label="MaxAE (Worst Outlier)", color="#E45756", edgecolor="black", linewidth=0.7)

    for bars in [b1, b2, b3]:
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    # Annotate wrong-sign count badges
    for i, c in enumerate(ws):
        badge_col = "#B71C1C" if c > 0 else "#2E7D32"
        txt = f"Wrong-Sign: {c}/23" if c > 0 else "Wrong-Sign: 0/23"
        ax.text(i, max(maes[i], p95s[i], maxs[i]) + 14.0, txt, ha="center", va="bottom",
                fontsize=8.0, fontweight="bold", color=badge_col,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF3E0" if c > 0 else "#E8F5E9", edgecolor=badge_col, lw=0.8))

    ax.set_xticks(x)
    ax.set_xticklabels(labels_x23, fontsize=9)
    ax.set_ylabel("Error Magnitude (kJ/mol) ↓", fontsize=10)
    ax.set_ylim(0, 178)
    ax.set_title("(a) X23: MAE vs. Tail Errors (P95 / MaxAE) & Wrong-Sign Rate\nMaxAE is 4.5× MAE for MACE-MP-0a; Wrong-Sign Flips Ranking!", fontsize=10.2, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.5, loc="upper left")

    # Panel B: DMC_ICE13 Absolute MAE vs Mean-Shifted MAE vs Relative Polymorph Ranking (Spearman rho)
    ax = axes[1]
    ice = exp3_data["DMC_ICE13"]
    x3 = np.arange(len(MODELS_3))
    w3 = 0.32

    ice_mae = [ice[m]["MAE_meV"] for m in MODELS_3]
    ice_shift = [ice[m]["mean_shifted_MAE_meV"] for m in MODELS_3]
    ice_rho = [ice[m]["spearman_rho"] for m in MODELS_3]
    ice_tau = [ice[m]["kendall_tau"] for m in MODELS_3]

    b_abs = ax.bar(x3 - w3 / 2, ice_mae, w3, label="Absolute MAE (meV)", color="#E45756", edgecolor="black", linewidth=0.7)
    b_rel = ax.bar(x3 + w3 / 2, ice_shift, w3, label="Mean-Shifted Relative MAE (meV)", color="#54A24B", edgecolor="black", linewidth=0.7)

    for b in b_abs:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 8, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#8B0000")
    for b in b_rel:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 8, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1B5E20")

    ax2 = ax.twinx()
    ax2.plot(x3, ice_rho, marker="o", markersize=8, linewidth=2.2, color="#1565C0", label="Polymorph Spearman ρ ↑")
    ax2.plot(x3, ice_tau, marker="s", markersize=7, linewidth=1.8, linestyle="--", color="#6A1B9A", label="Polymorph Kendall τ ↑")
    for i, (r_val, t_val) in enumerate(zip(ice_rho, ice_tau)):
        ax2.annotate(f"ρ={r_val:.3f}\nτ={t_val:.3f}", (i, r_val), textcoords="offset points", xytext=(0, 9),
                     ha="center", fontsize=8.2, fontweight="bold", color="#1565C0")

    ax.set_xticks(x3)
    ax.set_xticklabels(MODEL_LABELS_3, fontsize=9.5)
    ax.set_ylabel("Lattice Energy Error (meV/H2O) ↓", fontsize=9.5)
    ax.set_ylim(0, 640)
    ax2.set_ylabel("Relative Polymorph Stability Correlation ↑", fontsize=9.5, color="#1565C0")
    ax2.set_ylim(0.58, 1.06)
    ax.set_title("(b) DMC_ICE13: Absolute MAE vs. Relative Polymorph Ordering\nMassive Constant Offset Hides Strong Relative Ranking!", fontsize=10.2, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    lines1, labs1 = ax.get_legend_handles_labels()
    lines2, labs2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labs1 + labs2, fontsize=7.8, loc="center left", bbox_to_anchor=(0.01, 0.56), framealpha=0.94)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_metric_sensitivity.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig4_diatomics_probe(exp4_data: dict[str, Any]) -> None:
    r = np.array(exp4_data["r_grid_A"])
    pairs = exp4_data["pairs"]

    fig, axes = plt.subplots(2, 3, figsize=(14.0, 7.6), dpi=220, sharex=True)
    axes_flat = axes.flatten()
    styles = {
        "mace-mp-0a": ("#4C78A8", "-", 2.0, "MACE-MP-0a (no ZBL)"),
        "mace-mp-0b3": ("#F58518", "--", 2.0, "MACE-MP-0b3 (+ZBL)"),
        "mace-mpa-0": ("#E45756", ":", 2.2, "MACE-MPA-0 (+ZBL+sAlex)"),
    }

    for idx, pair in enumerate(pairs):
        ax = axes_flat[idx]
        ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.6)
        badge_lines = []
        for m in MODELS_3:
            col, ls, lw, lbl = styles[m]
            eb = np.array(exp4_data["models"][m][pair]["e_bind_eV"])
            s = exp4_data["summary"][m][pair]
            # Plot cleanly on zoomed physical window [-14, +30] eV
            ax.plot(r, np.clip(eb, -16, 35), color=col, linestyle=ls, linewidth=lw, label=lbl if idx == 0 else None)
            tag = "COLLAPSE!" if s["short_range_collapse"] else "ok"
            short_m = m.replace("mace-", "")
            badge_lines.append(f"{short_m}: flips={s['force_flips']} ({tag})")

        ax.set_xlim(0.3, 4.5)
        ax.set_ylim(-14, 30)
        ax.set_title(f"{pair} Diatomic Scan", fontsize=10.5, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        if idx % 3 == 0:
            ax.set_ylabel("E_bind = E(r) − 2E_iso (eV)", fontsize=9.2)
        if idx >= 3:
            ax.set_xlabel("Interatomic Distance r (Å)", fontsize=9.2)

        ax.text(
            0.97, 0.96, "\n".join(badge_lines),
            transform=ax.transAxes, ha="right", va="top", fontsize=7.6, family="monospace",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#BBBBBB", alpha=0.92),
        )

        # Callout extreme collapse values for O-O and Cl-Cl
        if pair == "O-O":
            ax.annotate("0a nuclear collapse:\nE(0.3Å) = −17,649 eV!", xy=(0.35, -14.0), xytext=(1.35, -12.5),
                        arrowprops=dict(arrowstyle="->", color="#B71C1C", lw=1.3),
                        fontsize=7.8, fontweight="bold", color="#B71C1C")
        elif pair == "Cl-Cl":
            ax.annotate("0a nuclear collapse:\nE(0.3Å) = −73,019 eV!", xy=(0.35, -14.0), xytext=(1.35, -12.5),
                        arrowprops=dict(arrowstyle="->", color="#B71C1C", lw=1.3),
                        fontsize=7.8, fontweight="bold", color="#B71C1C")

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=9.8, frameon=True, bbox_to_anchor=(0.5, 0.99))
    fig.suptitle(
        "Active 6-Pair Diatomic Probe (0.3–6.0 Å; Y-axis clipped to [−14, 30] eV): ZBL Cures Collapse but Leaves Spurious Force Flips",
        fontsize=11.5, fontweight="bold", y=1.035,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(FIG_DIR / "fig4_diatomics_probe.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Summary Markdown Report Generator
# ---------------------------------------------------------------------------
def write_summary_md(exp1: dict[str, Any], exp2: dict[str, Any], exp3: dict[str, Any], exp4: dict[str, Any]) -> None:
    lines: list[str] = [
        "# Pathway 1 Experimental Summary: What MLIP Benchmarks Do and Do Not Distinguish",
        "",
        "All experiments ran locally on Apple Silicon M3 (Python 3.12, CPU, `ml-peg 0.8.0`, `mace-torch 0.3.17`, `torch-dftd 0.5.1`).",
        "",
        "---",
        "",
        "## Experiment 1: D3 Confounding Disentanglement on `X23`",
        "",
        "| Model | Native vdW? | Bare MAE (kJ/mol) | Bare ME (kJ/mol) | Mean D3 Contrib (kJ/mol) | Composite (+D3) MAE | Composite ME | Wrong-Sign (Bare / +D3) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in ["mace-mp-0a", "mace-mp-0b3", "mace-mpa-0", "mace-off-24-M"]:
        s = exp1["summary"][m]
        lines.append(
            f"| `{m}` | `{s['trained_on_dispersion']}` | {s['bare_mae_kJ_mol']:.2f} | {s['bare_me_kJ_mol']:+.2f} | "
            f"{s['mean_d3_contrib_kJ_mol']:+.2f} | **{s['total_mae_kJ_mol']:.2f}** | {s['total_me_kJ_mol']:+.2f} | "
            f"{s['bare_wrong_sign_count']} / {s['total_wrong_sign_count']} |"
        )

    lines += [
        "",
        "**Key Finding (Smoking Gun for `mace-mpa-0` Overbinding)**:",
        "- Post-hoc D3 contributes an identical mean shift of **`-49.98 kJ/mol`** across all three inorganic MACE-MP models (geometry-dependent only).",
        "- `mace-mp-0a` behaves like bare PBE (underbinding by `+41.64 kJ/mol`), so stacking D3 creates near-ideal error cancellation (`Total ME = -8.34 kJ/mol`, `MAE = 17.42 kJ/mol`).",
        "- In stark contrast, **`mace-mpa-0` ALREADY overbinds DMC by `-28.78 kJ/mol` even with D3 turned OFF** (a ~70 kJ/mol unphysical shift relative to bare PBE!). Blindly attaching `-49.98 kJ/mol` of D3 amplifies this into `-78.76 kJ/mol` (`36.5%` intrinsic MLIP overbinding + `63.5%` additive D3 stacking).",
        "- **Internal Ranking Flip**: Toggling D3 flips the `X23` ranking completely: Bare (`0b3 < mpa-0 < 0a`) vs. +D3 (`0a < 0b3 < mpa-0`). Meanwhile, native dispersion-trained `mace-off-24-M` achieves **`8.97 kJ/mol`**, outperforming `mace-mpa-0-D3` by **8.8×**.",
        "",
        "---",
        "",
        "## Experiment 2: 7-Benchmark Saturation & 7×7 Kendall's τ Matrix",
        "",
        "| Benchmark | Primary Metric | `mace-mp-0a` (Metric / Score) | `mace-mp-0b3` (Metric / Score) | `mace-mpa-0` (Metric / Score) | Score Spread | Saturation Diagnosis |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
    ]
    for b in exp2["benchmark_names"]:
        info = exp2["benchmarks"][b]
        col = info["primary_metric"]
        cells = []
        for m in MODELS_3:
            mv = info["metrics"][m]
            sv = info["scores"][m]
            mstr = f"{mv:.2e}" if abs(mv) < 1e-2 else f"{mv:.3f}"
            cells.append(f"{mstr} / `{sv:.4f}`")
        sp = info["score_spread"]
        if info["ceiling_saturated"]:
            diag = "**Ceiling-saturated (~1.0)** — zero discriminative power"
        elif info["floor_clipped_count"] >= 2:
            diag = "**Floor-clipped tie (0.0)** — erases 2.1× MAE gap!"
        else:
            diag = "Active discrimination"
        sp_str = f"{sp:.2e}" if sp < 1e-3 else f"{sp:.4f}"
        lines.append(f"| `{b}` | {col} | {cells[0]} | {cells[1]} | {cells[2]} | `{sp_str}` | {diag} |")

    lines += [
        "",
        "**Key Findings**:",
        "- **Two Opposite Modes of Score Saturation**: All 3 `physicality` benchmarks saturate at the ceiling (`Score > 0.993`, spread as tiny as `2.6e-12` on `rotational_symmetry`), while `DMC_ICE13` suffers **floor-clipping saturation**, collapsing both `204.7 meV` (`0b3`) and `429.4 meV` (`mpa-0`) to identical `Score = 0.000`.",
        "- **Cross-Benchmark Rank Inversion**: In the 7×7 Kendall's τ matrix, `phonons_diamond` (`mpa-0 > 0b3 > 0a`) has **`τ = -1.00`** against `lattice_constants`, `DMC_ICE13`, and `X23` (`0a > 0b3 > mpa-0`), proving that single composite leaderboards obscure fundamental physical trade-offs.",
        "",
        "---",
        "",
        "## Experiment 3: Aggregation Metric Sensitivity Audit (`X23` & `DMC_ICE13`)",
        "",
        "### 3A. `X23` Per-System Metric Comparison",
        "",
        "| Model | MAE (kJ/mol) | P95 (kJ/mol) | MaxAE (kJ/mol) | Worst Crystal | Wrong-Sign | Spearman ρ | Kendall τ |",
        "| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: |",
    ]
    for m in ["mace-mp-0a", "mace-mp-0b3", "mace-mpa-0", "mace-off-24-M"]:
        x = exp3["X23"][m]
        lines.append(
            f"| `{m}` | {x['MAE_kJ_mol']:.2f} | {x['P95_kJ_mol']:.2f} | {x['MaxAE_kJ_mol']:.2f} | `{x['worst_system']}` | "
            f"{x['wrong_sign_count']}/23 ({x['wrong_sign_systems']}) | {x['spearman_rho']:.4f} | {x['kendall_tau']:.4f} |"
        )

    lines += [
        "",
        "### 3B. `DMC_ICE13` Absolute MAE vs. Relative Polymorph Stability Ordering",
        "",
        "| Model | Abs. MAE (meV) | P95 (meV) | MaxAE (meV) | Mean-Shifted MAE (meV) | Spearman ρ ↑ | Kendall τ ↑ | Pred. Ground Polymorph (Ref: `" + exp3["DMC_ICE13"]["mace-mp-0a"]["reference_ground_polymorph"] + "`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in MODELS_3:
        x = exp3["DMC_ICE13"][m]
        lines.append(
            f"| `{m}` | {x['MAE_meV']:.2f} | {x['P95_meV']:.2f} | {x['MaxAE_meV']:.2f} | **{x['mean_shifted_MAE_meV']:.2f}** | "
            f"**{x['spearman_rho']:.4f}** | **{x['kendall_tau']:.4f}** | `{x['predicted_ground_polymorph']}` |"
        )

    lines += [
        "",
        "**Key Finding (Metric Choice Flips Rankings!)**:",
        f"- On **`X23`**, ranking by `MAE` gives `{exp3['rankings']['X23_by_MAE']}`, whereas ranking by `Wrong-Sign Rate` demotes `mace-mp-0a` (the only MACE-MP model predicting unbound `+16.53 kJ/mol` for `03_adamantane`), and ranking by `Spearman ρ` gives `{exp3['rankings']['X23_by_Spearman']}`!",
        f"- On **`DMC_ICE13`**, ranking by absolute `MAE` gives `{exp3['rankings']['DMC_ICE13_by_MAE']}` (with `0b3` and `mpa-0` both receiving `Score = 0.000`), whereas removing the constant vertical offset (`Mean-Shifted MAE`) shrinks errors by **>10×**, and ranking by relative polymorph stability (`Spearman ρ` / `Kendall τ`) gives `{exp3['rankings']['DMC_ICE13_by_Spearman']}` / `{exp3['rankings']['DMC_ICE13_by_Kendall']}`!",
        "",
        "---",
        "",
        "## Experiment 4: Curated 6-Pair Diatomic Active Probe (`0.3–6.0 Å`)",
        "",
        "| Pair | `mace-mp-0a`: E(0.3Å) / Collapse / Flips | `mace-mp-0b3`: E(0.3Å) / Collapse / Flips | `mace-mpa-0`: E(0.3Å) / Collapse / Flips | `|E(6Å)-2E_iso|` (all) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for p in exp4["pairs"]:
        c = []
        for m in MODELS_3:
            s = exp4["summary"][m][p]
            col_tag = "**YES**" if s["short_range_collapse"] else "no"
            c.append(f"{s['e_bind_at_0p3A_eV']:+.1f} eV / {col_tag} / **{s['force_flips']}**")
        lines.append(f"| `{p}` | {c[0]} | {c[1]} | {c[2]} | `0.00 meV` |")

    tot_flips = {m: sum(exp4["summary"][m][p]["force_flips"] for p in exp4["pairs"]) for m in MODELS_3}
    tot_col = {m: sum(int(exp4["summary"][m][p]["short_range_collapse"]) for p in exp4["pairs"]) for m in MODELS_3}
    lines += [
        "",
        "**Key Findings**:",
        f"- Total short-range collapses: `mace-mp-0a` = **{tot_col['mace-mp-0a']}/6** (catastrophic `-17,649 eV` on `O-O`, `-73,019 eV` on `Cl-Cl`, and `+25.8M eV` spike on `Fe-Fe`), vs. **`0/6`** for both `mace-mp-0b3` and `mace-mpa-0` thanks to ZBL.",
        f"- Total radial force flips (ideal = 6 across 6 pairs): `mace-mp-0a` = **{tot_flips['mace-mp-0a']}**, `mace-mp-0b3` = **{tot_flips['mace-mp-0b3']}**, `mace-mpa-0` = **{tot_flips['mace-mpa-0']}** — showing that **ZBL fixes nuclear collapse but leaves substantial mid-range spurious force flips** (`N-N`: 6 in `0b3`, 4 in `mpa-0`), and `mace-mpa-0` even regresses on `H-H` (`1 -> 3` flips).",
        "- Dissociation offset `|E(6.0 Å) - 2 E_iso| = 0.00 meV` across all 18 tests because MACE's hard radial cutoff (`6.0 Å`) strictly decouples the dimer graph at `6.0 Å`—showing why dissociation checks must scan *inside* the cutoff and verify against quantum-mechanical reference atomisation energies.",
        "",
        "---",
        "",
        "## Generated Publication-Ready Figures",
        "- `figures/fig1_d3_disentanglement.png`",
        "- `figures/fig2_saturation_and_kendall.png`",
        "- `figures/fig3_metric_sensitivity.png`",
        "- `figures/fig4_diatomics_probe.png`",
    ]

    (P1_DIR / "pathway1_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    exp1 = json.loads((DATA_DIR / "exp1_d3_disentanglement.json").read_text())
    exp4 = json.loads((DATA_DIR / "exp4_diatomics_probe.json").read_text())

    exp2 = run_exp2_analysis()
    exp3 = run_exp3_analysis(exp1)

    plot_fig1_d3_disentanglement(exp1)
    plot_fig2_saturation_and_kendall(exp2)
    plot_fig3_metric_sensitivity(exp3)
    plot_fig4_diatomics_probe(exp4)
    write_summary_md(exp1, exp2, exp3, exp4)

    print("Pathway 1 analysis & all 4 figures generated successfully!")
    print(json.dumps(exp3["rankings"], indent=2))
    print("\nDMC_ICE13 audit:", json.dumps(exp3["DMC_ICE13"], indent=2))
    print("\nX23 wrong-sign systems:", {m: exp3["X23"][m]["wrong_sign_systems"] for m in exp3["X23"]})


if __name__ == "__main__":
    main()
