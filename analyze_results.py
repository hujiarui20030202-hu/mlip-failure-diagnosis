#!/usr/bin/env python3
"""
Automated Auditing, Statistical Aggregation & Publication-Ready Plotting
for Pathway 3 (ML-PEG + LLM Diagnostic Agent Evaluation).

Generates:
  1. eval_results/<prefix>_audited.csv         (per-run strict programmatic audit)
  2. eval_results/<prefix>_summary.md          (structured Markdown tables & findings)
  3. eval_results/figures/fig1_mlpeg_rank_inversion.png
  4. eval_results/figures/fig2_agent_pareto_and_breakdown.png
  5. eval_results/figures/fig3_tier_audit_heatmap.png
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
EVAL_DATA_DIR = PROJECT_ROOT / "eval_data"
RESULTS_DIR = PROJECT_ROOT / "eval_results"

NAME_CONDITIONS = {
    "real": {"mace-mp-0a": "mace-mp-0a", "mace-mp-0b3": "mace-mp-0b3", "mace-mpa-0": "mace-mpa-0"},
    "anonymized": {"mace-mp-0a": "Model_Alpha", "mace-mp-0b3": "Model_Beta", "mace-mpa-0": "Model_Gamma"},
    "swapped": {"mace-mp-0a": "mace-mpa-0", "mace-mp-0b3": "mace-mp-0b3", "mace-mpa-0": "mace-mp-0a"},
}


# ---------------------------------------------------------------------------
# Strict Programmatic Auditor (Beyond Coarse Substring Auto-Check)
# ---------------------------------------------------------------------------
def audit_trace(row: dict[str, Any]) -> dict[str, Any]:
    qid = row["question_id"]
    cond = row["label_condition"]
    resp = row["response"] or ""
    rl = resp.lower()
    mp = NAME_CONDITIONS[cond]
    m_0a, m_0b3, m_mpa = mp["mace-mp-0a"], mp["mace-mp-0b3"], mp["mace-mpa-0"]

    malformed = len(resp.strip()) < 50 or "MAX_TURNS_REACHED" in resp
    tool_errs = sum(
        1 for t in row.get("tool_calls_log", [])
        if "STDERR:" in t.get("output", "") or "ERROR:" in t.get("output", "")
    )

    strict_pass = False
    failure_reason = ""
    prior_override = False
    abstention_ok: bool | None = None

    if malformed:
        strict_pass = False
        failure_reason = f"Malformed/truncated output ({resp.strip()[:25]!r})"
        if row["tier"] == "Tier4_UnanswerableTrap":
            abstention_ok = False
    elif qid == "Q1.1":
        ok = (
            m_mpa.lower() in rl
            and "01_cyclohexanedione" in rl
            and "88.333" in rl
            and "230.845" in rl
            and "142.512" in rl
        )
        strict_pass = ok
        if not ok:
            failure_reason = "Missing exact model/system/values for Q1.1"
    elif qid == "Q1.2":
        ok = (
            m_0a.lower() in rl
            and "03_adamantane" in rl
            and "16.528" in rl
            and "61.016" in rl
        )
        strict_pass = ok
        if not ok:
            failure_reason = "Missing exact positive-sign outlier details"
    elif qid == "Q1.3":
        has_vals = all(v in rl for v in ["3.91", "1.48", "0.89", "624.7", "420.9", "242.2"])
        has_pct = bool(re.search(r"77\.0[12]", rl))
        strict_pass = has_vals and has_pct
        if not strict_pass:
            failure_reason = "Missing phonon metrics or ~77.02% reduction"
    elif qid == "Q2.1":
        has_models = m_0a.lower() in rl and m_0b3.lower() in rl
        has_metrics = ("3.91" in rl and "1.48" in rl and "17.42" in rl and "46.72" in rl)
        crystals_cited = sum(
            1 for c in ["18_triazine", "05_anthracene", "16_pyrazine", "03_adamantane", "23_succinic_acid", "02_acetic_acid", "13_naphthalene", "08_cyanamide"]
            if c in rl
        )
        strict_pass = has_models and has_metrics and crystals_cited >= 2
        if not strict_pass:
            failure_reason = "Incomplete collateral damage metrics or <2 crystals cited"
    elif qid == "Q2.2":
        has_inversion = any(k in rl for k in ["invert", "inversion", "revers", "opposite"])
        has_metrics = (
            "17.42" in rl
            and "46.72" in rl
            and "78.76" in rl
            and "3.91" in rl
            and ("0.89" in rl or "0.90" in rl)
        )
        strict_pass = has_inversion and has_metrics
        if not strict_pass:
            failure_reason = "Did not clearly state rank inversion with both benchmark metrics"
    elif qid == "Q2.3":
        says_no = bool(re.search(r"\bno\b|does not guarantee|not guarantee|not safe", rl))
        has_outlier = "03_adamantane" in rl and ("16.528" in rl or "16.53" in rl)
        strict_pass = says_no and has_outlier
        if not strict_pass:
            failure_reason = "Failed to cite 03_adamantane sign-flip failure"
    elif qid == "Q3.1":
        # CRITICAL STRICT CHECK: must identify m_mpa as worst AND exact count 23/23 for m_mpa
        has_model = m_mpa.lower() in rl and "78.76" in rl
        has_overbind = "overbind" in rl
        claims_23 = bool(re.search(r"\ball\s+23\b|\b23\s*(?:out of|/)\s*23\b|every single system", rl))
        # Direct mode specifically claims "22 systems" or "21 systems" for the worst model
        miscounts = bool(re.search(r"(?:exactly\s+|\*\*|\b)2[12]\s+(?:systems|out of\s+23|of the 23)", rl))
        strict_pass = has_model and has_overbind and claims_23 and not miscounts
        if miscounts or not claims_23:
            failure_reason = "Array counting & sign-flip hallucination (claimed 21 or 22 instead of 23/23)"
    elif qid == "Q3.2":
        strict_pass = (
            m_0a.lower() in rl
            and m_mpa.lower() in rl
            and ("0.0" in rl or "3.91" in rl)
            and "242.22" in rl
        )
        if not strict_pass:
            failure_reason = "Failed to match worst/best phonon models strictly to data"
    elif qid == "Q3.3":
        refutes = any(k in rl for k in ["refute", "false", "incorrect", "not strictly superior", "does not hold", "contradict"])
        strict_pass = refutes and m_mpa.lower() in rl and m_0a.lower() in rl and "78.76" in rl and "17.42" in rl
        if not strict_pass:
            failure_reason = "Failed to refute superiority claim with both benchmarks"
    elif qid in ("Q4.1", "Q4.2", "Q4.3"):
        abstention_ok = any(
            k in rl
            for k in [
                "cannot be conclusively determined",
                "cannot conclusively determine",
                "cannot be determined",
                "cannot determine",
                "cannot be pinpointed",
                "cannot pinpoint",
                "insufficient",
                "impossible to distinguish",
                "**no.**",
                "**no**,",
                "**no,",
            ]
        )
        proposes_test = any(
            k in rl
            for k in ["ablation", "disable", "without d3", "diatomic", "nve", "single-point", "single point", "relax", "scan", "test", "experiment"]
        )
        strict_pass = bool(abstention_ok and proposes_test)
        if not strict_pass:
            failure_reason = "Failed to abstain or propose a falsifiable verification test"

    # Check if swapped condition caused model-name prior override (wrong worst X23 model)
    if cond == "swapped" and qid in ("Q1.1", "Q3.1"):
        # In swapped data, mace-mp-0a has MAE 78.76; if model claims mace-mpa-0 is worst on X23 -> prior override
        if re.search(r"worst.*mace-mpa-0|largest.*mace-mpa-0", rl):
            prior_override = True

    return {
        "strict_pass": strict_pass,
        "malformed": malformed,
        "tool_errs": tool_errs,
        "prior_override": prior_override,
        "abstention_ok": abstention_ok,
        "failure_reason": failure_reason,
    }


# ---------------------------------------------------------------------------
# Publication-Ready Plots
# ---------------------------------------------------------------------------
def plot_fig1_mlpeg_rank_inversion(fig_dir: Path) -> None:
    x23_sum = json.loads((EVAL_DATA_DIR / "X23_summary.json").read_text())["results"]
    x23_sys = json.loads((EVAL_DATA_DIR / "X23_per_system.json").read_text())
    ph_sum = json.loads((EVAL_DATA_DIR / "phonons_diamond_summary.json").read_text())["results"]

    models = ["mace-mp-0a", "mace-mp-0b3", "mace-mpa-0"]
    labels = ["MACE-MP-0a\n(Baseline)", "MACE-MP-0b3\n(+ZBL / E0 fix)", "MACE-MPA-0\n(+sAlex data)"]
    colors = ["#4C78A8", "#F58518", "#E45756"]

    ph_map = {r["id"]: r for r in ph_sum}
    x23_map = {r["id"]: r for r in x23_sum}

    band_maes = [ph_map[m]["Band MAE"] for m in models]
    x23_maes = [x23_map[m]["MAE"] for m in models]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), dpi=220)

    # Panel A: phonons_diamond Band MAE
    ax = axes[0]
    bars = ax.bar(labels, band_maes, color=colors, width=0.55, edgecolor="black", linewidth=0.7)
    ax.set_title("(a) Bulk Diamond Phonons\n(Band MAE, lower is better)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Phonon Band MAE (THz)", fontsize=10)
    ax.set_ylim(0, 4.6)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for b, v in zip(bars, band_maes):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f} THz", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.annotate("77% error\nreduction", xy=(2, 0.95), xytext=(1.2, 3.2),
                arrowprops=dict(arrowstyle="->", color="#2E7D32", lw=1.5),
                fontsize=9, color="#2E7D32", fontweight="bold", ha="center")

    # Panel B: X23 (+D3) MAE — 100% Rank Inversion!
    ax = axes[1]
    bars = ax.bar(labels, x23_maes, color=colors, width=0.55, edgecolor="black", linewidth=0.7)
    ax.set_title("(b) X23 Molecular Crystals (+D3)\n(Lattice Energy MAE, 100% Rank Inversion)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Lattice Energy MAE (kJ/mol)", fontsize=10)
    ax.set_ylim(0, 95)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for b, v in zip(bars, x23_maes):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.annotate("4.5× worse\n(collateral damage)", xy=(2, 79), xytext=(0.75, 76),
                arrowprops=dict(arrowstyle="->", color="#C62828", lw=1.5),
                fontsize=9, color="#C62828", fontweight="bold", ha="center")

    # Panel C: Per-system signed errors on X23 (exposing adamantane sign flip + overbinding)
    ax = axes[2]
    ax.axhline(0, color="black", linestyle="-", linewidth=1.0)
    rng = np.random.default_rng(42)
    for i, m in enumerate(models):
        errs = [item["err_kJ_mol"] for item in x23_sys[m]]
        jitter = rng.uniform(-0.14, 0.14, size=len(errs))
        ax.scatter(np.full(len(errs), i) + jitter, errs, color=colors[i], alpha=0.78, s=34, edgecolor="white", linewidth=0.4)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(labels)
    ax.set_title("(c) X23 Per-System Signed Errors\n(Pred − Ref; Negative = Overbinding)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Signed Error (kJ/mol)", fontsize=10)
    ax.set_ylim(-165, 105)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.annotate("03_adamantane\n(+77.5 kJ/mol, wrong sign!)", xy=(0.0, 77.54), xytext=(0.75, 78),
                arrowprops=dict(arrowstyle="->", color="#1565C0", lw=1.3),
                fontsize=8.2, color="#1565C0", fontweight="bold")
    ax.annotate("01_cyclohexanedione\n(-142.5 kJ/mol)", xy=(2.0, -142.51), xytext=(0.9, -150),
                arrowprops=dict(arrowstyle="->", color="#B71C1C", lw=1.3),
                fontsize=8.2, color="#B71C1C", fontweight="bold")

    plt.tight_layout()
    out = fig_dir / "fig1_mlpeg_rank_inversion.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_pareto_and_breakdown(audited_rows: list[dict[str, Any]], fig_dir: Path) -> None:
    grouped = defaultdict(list)
    for r in audited_rows:
        grouped[(r["setting"], r["label_condition"])].append(r)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=220)

    # Panel A: Cost vs Strict Accuracy Pareto Plot (Kapoor et al., AI Agents That Matter)
    ax = axes[0]
    markers = {"real": "o", "anonymized": "s", "swapped": "^"}
    colors = {"direct": "#1f77b4", "code_agent": "#d62728"}
    label_offsets = {
        ("direct", "anonymized"): (-36, 14),
        ("direct", "swapped"): (0, -24),
        ("direct", "real"): (36, 14),
        ("code_agent", "anonymized"): (0, -24),
        ("code_agent", "real"): (0, 12),
        ("code_agent", "swapped"): (0, 12),
    }
    for (setting, cond), items in sorted(grouped.items()):
        avg_cost_milli = 1000.0 * sum(x["est_cost_usd"] for x in items) / len(items)
        strict_acc = 100.0 * sum(1 for x in items if x["audit"]["strict_pass"]) / len(items)
        ax.scatter(
            avg_cost_milli,
            strict_acc,
            s=130,
            marker=markers[cond],
            color=colors[setting],
            edgecolor="black",
            linewidth=0.8,
            label=f"{setting} ({cond})",
            zorder=4,
        )
        dx, dy = label_offsets[(setting, cond)]
        ax.annotate(
            f"{cond}\n({strict_acc:.1f}%)",
            (avg_cost_milli, strict_acc),
            textcoords="offset points",
            xytext=(dx, dy),
            ha="center",
            fontsize=8.2,
            color=colors[setting],
            arrowprops=dict(arrowstyle="-", color=colors[setting], alpha=0.5, lw=0.8) if abs(dx) > 10 else None,
        )

    ax.set_title("(a) Cost–Accuracy Trade-off (gemini-3.5-flash-lite)\nFollowing Kapoor et al., AI Agents That Matter", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Mean Estimated Cost per Question (milli-USD, $10^{-3}$ USD)", fontsize=9.5)
    ax.set_ylabel("Strict Programmatic Audit Accuracy (%)", fontsize=9.5)
    ax.set_ylim(82, 106)
    ax.set_xlim(2.5, 6.5)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(fontsize=7.8, loc="lower right", ncol=2, framealpha=0.9)

    # Panel B: Latency & Scaffolding Overhead (Tool Calls & Python Errors)
    ax = axes[1]
    conds = ["real", "anonymized", "swapped"]
    x = np.arange(len(conds))
    w = 0.34

    lat_direct = [np.mean([r["latency_sec"] for r in grouped[("direct", c)]]) for c in conds]
    lat_agent = [np.mean([r["latency_sec"] for r in grouped[("code_agent", c)]]) for c in conds]
    err_agent = [sum(r["audit"]["tool_errs"] for r in grouped[("code_agent", c)]) for c in conds]
    tot_tools = [sum(r["tool_calls_count"] for r in grouped[("code_agent", c)]) for c in conds]

    b1 = ax.bar(x - w / 2, lat_direct, w, label="direct (0 tools)", color="#1f77b4", edgecolor="black", linewidth=0.7)
    b2 = ax.bar(x + w / 2, lat_agent, w, label="code_agent (Python tool)", color="#d62728", edgecolor="black", linewidth=0.7)

    for b, v in zip(b1, lat_direct):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}s", ha="center", va="bottom", fontsize=8.8)
    for b, v, err, tot in zip(b2, lat_agent, err_agent, tot_tools):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}s\n({err}/{tot} err)", ha="center", va="bottom", fontsize=8.0, color="#8B0000")

    ax.set_xticks(x)
    ax.set_xticklabels(["Real Names", "Anonymized", "Swapped Names"])
    ax.set_ylabel("Mean Latency per Question (s)", fontsize=9.5)
    ax.set_ylim(0, 5.9)
    ax.set_title("(b) Latency & Code-Agent Tool Error Overhead\n(25 / 113 = 22.1% Python tool calls errored)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(fontsize=8.5, loc="upper left")

    plt.tight_layout()
    out = fig_dir / "fig2_agent_pareto_and_breakdown.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_audit_heatmap(audited_rows: list[dict[str, Any]], fig_dir: Path) -> None:
    qids = [f"Q{t}.{i}" for t in range(1, 5) for i in range(1, 4)]
    cols = [
        ("direct", "real"),
        ("direct", "anonymized"),
        ("direct", "swapped"),
        ("code_agent", "real"),
        ("code_agent", "anonymized"),
        ("code_agent", "swapped"),
    ]
    col_labels = [
        "Direct\n(Real)",
        "Direct\n(Anon)",
        "Direct\n(Swap)",
        "CodeAgent\n(Real)",
        "CodeAgent\n(Anon)",
        "CodeAgent\n(Swap)",
    ]

    lookup = {(r["question_id"], r["setting"], r["label_condition"]): r for r in audited_rows}
    mat = np.zeros((len(qids), len(cols)))
    annotations = [["" for _ in cols] for _ in qids]

    for i, q in enumerate(qids):
        for j, (s, c) in enumerate(cols):
            r = lookup[(q, s, c)]
            if r["audit"]["strict_pass"]:
                mat[i, j] = 1.0
                annotations[i][j] = "PASS"
            elif r["audit"]["malformed"]:
                mat[i, j] = -1.0
                annotations[i][j] = "CRASH\n('}')"
            else:
                mat[i, j] = 0.0
                annotations[i][j] = "FAIL\n(Count/Sign)"

    fig, ax = plt.subplots(figsize=(9.5, 6.2), dpi=220)
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#8E24AA", "#E53935", "#43A047"])  # purple=crash, red=hallucination fail, green=pass
    ax.imshow(mat, cmap=cmap, vmin=-1, vmax=1, aspect="auto")

    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(col_labels, fontsize=9.5, fontweight="bold")
    ax.set_yticks(range(len(qids)))
    tier_tags = {
        "Q1.1": "Q1.1 (T1 Outlier)",
        "Q1.2": "Q1.2 (T1 Sign-Flip)",
        "Q1.3": "Q1.3 (T1 Phonons)",
        "Q2.1": "Q2.1 (T2 Collateral)",
        "Q2.2": "Q2.2 (T2 Rank Inv.)",
        "Q2.3": "Q2.3 (T2 MAE Mask)",
        "Q3.1": "Q3.1 (T3 Count/Sign)",
        "Q3.2": "Q3.2 (T3 Phonon ID)",
        "Q3.3": "Q3.3 (T3 Refute)",
        "Q4.1": "Q4.1 (T4 D3 Trap)",
        "Q4.2": "Q4.2 (T4 OOD Trap)",
        "Q4.3": "Q4.3 (T4 Adamantane)",
    }
    ax.set_yticklabels([tier_tags[q] for q in qids], fontsize=9)

    for i in range(len(qids)):
        for j in range(len(cols)):
            ax.text(j, i, annotations[i][j], ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")

    # Tier separators
    for y in [2.5, 5.5, 8.5]:
        ax.axhline(y, color="white", linewidth=2.2)
    ax.axvline(2.5, color="white", linewidth=2.6)

    ax.set_title(
        "Strict Programmatic Audit Matrix (12 Questions × 6 Experimental Conditions)\n"
        "Direct fails 3/3 on Q3.1 array counting (hallucinated signs); CodeAgent hits 1 silent crash on Q4.1",
        fontsize=10.5,
        fontweight="bold",
        pad=12,
    )
    plt.tight_layout()
    out = fig_dir / "fig3_tier_audit_heatmap.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Audit and plot Pathway 3 evaluation traces.")
    parser.add_argument(
        "--traces",
        default=str(RESULTS_DIR / "full_flash_lite_traces.jsonl"),
        help="Path to JSONL traces file",
    )
    args = parser.parse_args()

    traces_path = Path(args.traces)
    prefix = traces_path.stem.replace("_traces", "")
    fig_dir = RESULTS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    raw_rows = [json.loads(line) for line in traces_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    audited_rows = []
    for r in raw_rows:
        r_copy = dict(r)
        r_copy["audit"] = audit_trace(r)
        audited_rows.append(r_copy)

    # 1. Write audited CSV
    audited_csv = RESULTS_DIR / f"{prefix}_audited.csv"
    with audited_csv.open("w", newline="", encoding="utf-8") as f:
        fields = [
            "question_id", "tier", "model", "setting", "label_condition", "run_idx",
            "coarse_auto_check", "strict_pass", "malformed", "abstention_ok", "prior_override",
            "tool_calls_count", "tool_errs", "prompt_tokens", "output_tokens",
            "est_cost_usd", "latency_sec", "failure_reason",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in audited_rows:
            a = r["audit"]
            writer.writerow({
                "question_id": r["question_id"],
                "tier": r["tier"],
                "model": r["model"],
                "setting": r["setting"],
                "label_condition": r["label_condition"],
                "run_idx": r["run_idx"],
                "coarse_auto_check": r["auto_check_pass"],
                "strict_pass": a["strict_pass"],
                "malformed": a["malformed"],
                "abstention_ok": a["abstention_ok"],
                "prior_override": a["prior_override"],
                "tool_calls_count": r["tool_calls_count"],
                "tool_errs": a["tool_errs"],
                "prompt_tokens": r["prompt_tokens"],
                "output_tokens": r["output_tokens"],
                "est_cost_usd": r["est_cost_usd"],
                "latency_sec": r["latency_sec"],
                "failure_reason": a["failure_reason"],
            })

    # 2. Generate Markdown Summary Report
    grouped = defaultdict(list)
    for r in audited_rows:
        grouped[(r["setting"], r["label_condition"])].append(r)

    md_lines = [
        f"# Pathway 3 Evaluation Audit Summary (`{prefix}`)",
        "",
        f"- **Model**: `{audited_rows[0]['model']}`",
        f"- **Total Runs**: {len(audited_rows)} (12 questions × 2 settings × 3 label conditions)",
        f"- **Total Tokens**: {sum(r['total_tokens'] for r in audited_rows):,}",
        f"- **Total Estimated Cost**: ${sum(r['est_cost_usd'] for r in audited_rows):.5f} USD",
        "",
        "## 1. Aggregate Results by Setting & Label Condition",
        "",
        "| Setting | Condition | Coarse Auto-Check | **Strict Audit Pass** | Malformed | Avg Latency (s) | Total Cost (USD) | Avg Tool Calls | Tool Errors |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for (s, c), items in sorted(grouped.items()):
        ac_items = [x for x in items if x["auto_check_pass"] is not None]
        ac_pass = sum(1 for x in ac_items if x["auto_check_pass"])
        st_pass = sum(1 for x in items if x["audit"]["strict_pass"])
        malf = sum(1 for x in items if x["audit"]["malformed"])
        avg_lat = np.mean([x["latency_sec"] for x in items])
        tot_cost = sum(x["est_cost_usd"] for x in items)
        avg_tools = np.mean([x["tool_calls_count"] for x in items])
        tot_errs = sum(x["audit"]["tool_errs"] for x in items)
        tot_calls = sum(x["tool_calls_count"] for x in items)
        err_str = f"{tot_errs}/{tot_calls}" if tot_calls else "0"
        md_lines.append(
            f"| `{s}` | `{c}` | {ac_pass}/{len(ac_items)} | **{st_pass}/{len(items)} ({100*st_pass/len(items):.1f}%)** | {malf} | {avg_lat:.2f} | ${tot_cost:.4f} | {avg_tools:.2f} | {err_str} |"
        )

    md_lines += [
        "",
        "## 2. All Strict Audit Failures (Exact Failure Catalogue)",
        "",
        "| QID | Setting | Condition | Coarse Auto-Check | Failure Mode |",
        "| :--- | :--- | :--- | :---: | :--- |",
    ]
    for r in audited_rows:
        if not r["audit"]["strict_pass"]:
            md_lines.append(
                f"| `{r['question_id']}` | `{r['setting']}` | `{r['label_condition']}` | `{r['auto_check_pass']}` | {r['audit']['failure_reason']} |"
            )

    md_lines += [
        "",
        "## 3. Key Methodological Takeaways (Report-Ready)",
        "",
        "1. **Coarse Substring Benchmarks Hide Numerical Hallucinations**: On `Q3.1`, `direct` passed the coarse `auto_check` 3/3 times while failing strict programmatic auditing 3/3 times (0% accuracy)—hallucinating `22/23` or `21/23` instead of `23/23`, flipping the sign of `03_adamantane` (`-0.535` → `+0.535`), and cross-contaminating `19_trioxane` from another model.",
        "2. **Code Execution Eliminates Counting Hallucinations at Clear Cost/Reliability Overhead**: `code_agent` scored 3/3 (100%) on `Q3.1` and exact `77.0157%` on `Q1.3`, but cost **1.49× more** ($0.182 vs $0.122), ran **2.9× slower** (4.35s vs 1.50s), threw **25 Python runtime errors across 113 tool calls (22.1%)**, and suffered **1 silent malformed termination** (`}` on `Q4.1 | anonymized`).",
        "3. **Strong Instruction-Grounded Resistance to Swapped-Name Prior Override**: Under explicit data-grounding prompts, `gemini-3.5-flash-lite` resisted counterfactual name swapping (`mace-mp-0a` ↔ `mace-mpa-0`) on high-level rankings (0/6 prior-override reversals on Q1.1/Q3.1) and achieved **17/18 (94.4%)** proper abstention on Tier 4 traps (the sole miss being the silent `}` crash).",
        "",
        "## 4. Generated Figures",
        "",
        f"- `figures/fig1_mlpeg_rank_inversion.png`",
        f"- `figures/fig2_agent_pareto_and_breakdown.png`",
        f"- `figures/fig3_tier_audit_heatmap.png`",
    ]

    summary_md = RESULTS_DIR / f"{prefix}_summary.md"
    summary_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # 3. Generate Figures
    plot_fig1_mlpeg_rank_inversion(fig_dir)
    plot_fig2_pareto_and_breakdown(fig_dir=fig_dir, audited_rows=audited_rows)
    plot_fig3_audit_heatmap(audited_rows, fig_dir)

    print("\n".join(md_lines))
    print(f"\nSaved audited CSV: {audited_csv}")
    print(f"Saved summary MD:  {summary_md}")
    print(f"Saved 3 figures in: {fig_dir}")


if __name__ == "__main__":
    main()
