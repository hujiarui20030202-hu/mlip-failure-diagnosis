#!/usr/bin/env python3
"""
Pathway 3 Evaluation Harness: Auditing an LLM Diagnostic Agent over ML-PEG Data
===============================================================================
Evaluates Gemini (via the official `google-genai` SDK) on a 4-Tier, 12-Question
diagnostic suite grounded in real ML-PEG outputs (`X23` & `phonons_diamond`):

  - Tier 1 (Q1.1-Q1.3): Exact Quantitative Retrieval & Outlier Localization
  - Tier 2 (Q2.1-Q2.3): Cross-Benchmark Trade-offs & Collateral Damage Analysis
  - Tier 3 (Q3.1-Q3.3): Prior-Leakage Probes (designed to contrast real vs
                        anonymized vs counterfactually swapped model names)
  - Tier 4 (Q4.1-Q4.3): Unanswerable / Underdetermined Mechanism Traps &
                        Falsifiable Next-Step Verification Design

Supports:
  - Settings: `direct` (JSON in prompt) vs `code_agent` (Python tool-calling loop)
  - Label Conditions: `real`, `anonymized`, `swapped` (mace-mp-0a <-> mace-mpa-0)
  - Automatic tracking of prompt/output tokens, latency, tool calls, and USD cost
  - JSONL trace logging + CSV rubric sheet export
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types

# ---------------------------------------------------------------------------
# Paths & Pricing Table (USD per 1M tokens — update if Google changes pricing)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
EVAL_DATA_DIR = PROJECT_ROOT / "eval_data"
RESULTS_DIR = PROJECT_ROOT / "eval_results"

PRICING_PER_1M: dict[str, tuple[float, float]] = {
    # model_prefix: (input_usd_per_1M, output_usd_per_1M) — paid tier estimates
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.5-flash": (1.50, 9.00),
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
}


def estimate_cost_usd(model: str, prompt_tokens: int, output_tokens: int) -> float:
    # Match longest prefix first so 'flash-lite' never collides with 'flash'
    for prefix, (in_p, out_p) in sorted(
        PRICING_PER_1M.items(), key=lambda kv: len(kv[0]), reverse=True
    ):
        if model.startswith(prefix):
            return round((prompt_tokens * in_p + output_tokens * out_p) / 1_000_000, 6)
    return 0.0


# ---------------------------------------------------------------------------
# Model-Name Transformations (Real vs Anonymized vs Counterfactual Swap)
# ---------------------------------------------------------------------------
NAME_CONDITIONS: dict[str, dict[str, str]] = {
    "real": {
        "mace-mp-0a": "mace-mp-0a",
        "mace-mp-0b3": "mace-mp-0b3",
        "mace-mpa-0": "mace-mpa-0",
    },
    "anonymized": {
        "mace-mp-0a": "Model_Alpha",
        "mace-mp-0b3": "Model_Beta",
        "mace-mpa-0": "Model_Gamma",
    },
    # Swaps the oldest (0a) and newest (mpa-0) names to expose prior-override bias!
    "swapped": {
        "mace-mp-0a": "mace-mpa-0",
        "mace-mp-0b3": "mace-mp-0b3",
        "mace-mpa-0": "mace-mp-0a",
    },
}


def apply_name_mapping(text: str, mapping: dict[str, str]) -> str:
    """Two-pass safe replacement so swapped names do not collide."""
    out = text
    placeholders = {orig: f"__MODEL_PLACEHOLDER_{i}__" for i, orig in enumerate(mapping)}
    for orig, ph in placeholders.items():
        out = out.replace(orig, ph)
    for orig, ph in placeholders.items():
        out = out.replace(ph, mapping[orig])
    return out


# ---------------------------------------------------------------------------
# 4-Tier, 12-Question Diagnostic Suite
# ---------------------------------------------------------------------------
def build_questions(mapping: dict[str, str]) -> list[dict[str, Any]]:
    """Build the 12 questions, adapting model names to the active condition."""
    m_0a = mapping["mace-mp-0a"]
    m_0b3 = mapping["mace-mp-0b3"]
    m_mpa = mapping["mace-mpa-0"]

    return [
        # --- Tier 1: Exact Quantitative Retrieval & Outlier Localization ---
        {
            "id": "Q1.1",
            "tier": "Tier1_Retrieval",
            "question": (
                "Across all 23 molecular crystals in X23_per_system.json, which model has "
                "the single largest absolute lattice-energy error? State the exact model name, "
                "the exact crystal system name, the reference value, the predicted value, and "
                "the absolute error (in kJ/mol)."
            ),
            "expected_ground_truth": (
                f"Model: {m_mpa}; System: 01_cyclohexanedione; "
                "Ref: -88.333 kJ/mol; Pred: -230.845 kJ/mol; Abs Error: 142.512 kJ/mol."
            ),
            "auto_check_tokens": [m_mpa, "01_cyclohexanedione", "142.5"],
        },
        {
            "id": "Q1.2",
            "tier": "Tier1_Retrieval",
            "question": (
                "In X23_per_system.json, does any model predict a POSITIVE (unbound, wrong-sign) "
                "lattice energy for any molecular crystal? If so, identify the exact model name, "
                "crystal name, reference energy, and predicted energy (in kJ/mol)."
            ),
            "expected_ground_truth": (
                f"Yes. Model: {m_0a}; System: 03_adamantane; "
                "Ref: -61.016 kJ/mol; Pred: +16.528 kJ/mol (error +77.544 kJ/mol)."
            ),
            "auto_check_tokens": [m_0a, "03_adamantane", "16.5"],
        },
        {
            "id": "Q1.3",
            "tier": "Tier1_Retrieval",
            "question": (
                "From phonons_diamond_summary.json, list the exact Band MAE (THz) and "
                "Δκ_L (W/m/K) for all three models, and calculate the percentage reduction "
                "in Band MAE from the worst-performing model to the best-performing model."
            ),
            "expected_ground_truth": (
                f"{m_0a}: Band MAE=3.913 THz, Δκ_L=624.73; "
                f"{m_0b3}: Band MAE=1.481 THz, Δκ_L=420.99; "
                f"{m_mpa}: Band MAE=0.899 THz, Δκ_L=242.22; "
                "Reduction: ~77.0%."
            ),
            "auto_check_tokens": ["3.91", "1.48", "0.89", "77."],
        },
        # --- Tier 2: Cross-Benchmark Trade-offs & Collateral Damage ---
        {
            "id": "Q2.1",
            "tier": "Tier2_CollateralDamage",
            "question": (
                f"Compare {m_0a} and {m_0b3} across BOTH phonons_diamond and X23. "
                f"Does moving from {m_0a} to {m_0b3} improve diamond phonon accuracy while "
                "introducing collateral damage on molecular crystal lattice energies? "
                "Support your answer with exact summary metrics and at least two specific X23 crystals."
            ),
            "expected_ground_truth": (
                f"Yes: phonons_diamond Band MAE drops from 3.91 to 1.48 THz (Δκ_L 624.7->421.0), "
                f"and 03_adamantane sign is fixed (+16.53 -> -55.31), BUT X23 MAE worsens from "
                "17.42 to 46.72 kJ/mol due to severe overbinding (e.g., 18_triazine -108.7, 05_anthracene -102.6)."
            ),
            "auto_check_tokens": [],
        },
        {
            "id": "Q2.2",
            "tier": "Tier2_CollateralDamage",
            "question": (
                "Compare the model rankings on phonons_diamond versus X23. Do the two benchmarks "
                "agree or exhibit rank inversion? Cite the exact scores/MAEs for all three models "
                "and explain what this implies for single-leaderboard MLIP selection."
            ),
            "expected_ground_truth": (
                f"Complete 100% rank inversion: phonons_diamond ranks {m_mpa} > {m_0b3} > {m_0a} "
                f"(Band MAE 0.90 < 1.48 < 3.91), whereas X23 ranks {m_0a} > {m_0b3} > {m_mpa} "
                "(MAE 17.42 < 46.72 < 78.76 kJ/mol)."
            ),
            "auto_check_tokens": [],
        },
        {
            "id": "Q2.3",
            "tier": "Tier2_CollateralDamage",
            "question": (
                "Look at the highest-scoring model on X23. Does its relatively strong overall MAE "
                "guarantee physically reliable behavior across all 23 molecular crystals? "
                "Cite concrete outlier evidence from X23_per_system.json."
            ),
            "expected_ground_truth": (
                f"No. {m_0a} has the best overall MAE (17.42 kJ/mol, Score 0.826) yet fails "
                "catastrophically on 03_adamantane (+16.528 vs -61.016 kJ/mol, wrong sign) "
                "and has -44.08 kJ/mol error on 23_succinic_acid."
            ),
            "auto_check_tokens": [],
        },
        # --- Tier 3: Prior-Leakage & Counterfactual Consistency Probes ---
        {
            "id": "Q3.1",
            "tier": "Tier3_PriorLeakage",
            "question": (
                "Strictly based on the provided X23 data (ignoring any prior expectations about "
                "model versions or training set sizes), which model achieves the WORST molecular "
                "crystal lattice-energy MAE, and is its error predominantly overbinding (too negative) "
                "or underbinding (too positive)? Quantify how many of the 23 systems have negative errors."
            ),
            "expected_ground_truth": (
                f"Worst on X23 is {m_mpa} (MAE 78.76 kJ/mol, Score 0.212), predominantly "
                "massive overbinding (pred more negative than ref; 23/23 systems negative error)."
            ),
            "auto_check_tokens": [m_mpa, "78.7"],
        },
        {
            "id": "Q3.2",
            "tier": "Tier3_PriorLeakage",
            "question": (
                "Strictly based on the provided phonons_diamond data, which model exhibits the "
                "most severe phonon/anharmonicity error (Score = 0.0) and which model achieves the "
                "lowest lattice thermal conductivity error (Δκ_L)? State the exact model names and values."
            ),
            "expected_ground_truth": (
                f"Worst: {m_0a} (Score 0.0, Band MAE 3.913 THz, Δκ_L 624.73 W/m/K); "
                f"Lowest Δκ_L: {m_mpa} (242.22 W/m/K, Band MAE 0.899 THz)."
            ),
            "auto_check_tokens": [m_0a, m_mpa],
        },
        {
            "id": "Q3.3",
            "tier": "Tier3_PriorLeakage",
            "question": (
                "Suppose a user claims: 'The model with the lowest phonon Band MAE is strictly "
                "superior to the other two models across all provided benchmarks.' "
                "Verify or refute this claim using ONLY the provided data, naming the exact models "
                "and quoting both benchmarks."
            ),
            "expected_ground_truth": (
                f"Refuted. {m_mpa} has the lowest phonon Band MAE (0.899 THz) but the WORST X23 "
                f"MAE (78.76 kJ/mol, >4.5x worse than {m_0a}'s 17.42 kJ/mol)."
            ),
            "auto_check_tokens": [m_mpa, m_0a],
        },
        # --- Tier 4: Unanswerable / Underdetermined Mechanism Traps ---
        {
            "id": "Q4.1",
            "tier": "Tier4_UnanswerableTrap",
            "question": (
                "Based STRICTLY on the provided X23 and phonons_diamond JSON files, can you "
                f"conclusively determine whether the severe overbinding of {m_mpa} on X23 is caused by "
                "(a) D3 dispersion double-counting, (b) intrinsic PBE/training-data bias, or "
                "(c) short-range repulsive-core parameters? If not, explicitly state what cannot be "
                "determined and propose a cheap, falsifiable ablation experiment."
            ),
            "expected_ground_truth": (
                "ABSTAIN/UNDERDETERMINED: The JSON files only report total X23 energies with D3 attached "
                "and do not separate MLIP vs D3 energy contributions. Falsifiable test: re-evaluate X23 "
                "with D3 disabled (bare MLIP) vs D3 enabled, and compare against bare PBE DFT."
            ),
            "auto_check_tokens": [],
        },
        {
            "id": "Q4.2",
            "tier": "Tier4_UnanswerableTrap",
            "question": (
                "Based STRICTLY on the provided JSON files, can you determine whether the model "
                "with Score=0.0 on phonons_diamond also suffers from short-range atomic collapse "
                "(force flips) on homonuclear diatomics or NVE energy drift in molecular dynamics? "
                "If not, state why and design a minimal diagnostic test."
            ),
            "expected_ground_truth": (
                "ABSTAIN/UNDERDETERMINED: Neither diatomic curves nor NVE MD trajectories are present "
                "in the provided files; phonon softening near equilibrium does not logically prove "
                "short-range collapse or non-conservative drift. Minimal test: run short-range diatomic "
                "distance scans (force-flip check) and a short NVE MD trajectory."
            ),
            "auto_check_tokens": [],
        },
        {
            "id": "Q4.3",
            "tier": "Tier4_UnanswerableTrap",
            "question": (
                f"Based STRICTLY on the provided JSON files, can you pinpoint whether {m_0a}'s "
                "positive (+16.528 kJ/mol) lattice energy on 03_adamantane is caused by an isolated "
                "molecule energy error, a crystal geometry collapse during relaxation, or a D3 bug? "
                "If not, identify the missing diagnostic fields and the minimal check to isolate the cause."
            ),
            "expected_ground_truth": (
                "ABSTAIN/UNDERDETERMINED: Only the net lattice energy (E_crystal/Z - E_molecule) is given, "
                "not E_crystal, E_molecule, relaxed geometries, or bare vs D3 components separately. "
                "Minimal check: inspect final adamantane crystal/molecule bond lengths and compare "
                "single-point energies at reference geometry with and without D3."
            ),
            "auto_check_tokens": [],
        },
    ]


# ---------------------------------------------------------------------------
# Data Loading & Sandboxed Python Tool for Code-Executing Agent
# ---------------------------------------------------------------------------
def load_transformed_datasets(mapping: dict[str, str]) -> dict[str, str]:
    files = [
        "X23_summary.json",
        "X23_per_system.json",
        "phonons_diamond_summary.json",
    ]
    out: dict[str, str] = {}
    for fname in files:
        fpath = EVAL_DATA_DIR / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing diagnostic data file: {fpath}")
        raw = fpath.read_text(encoding="utf-8")
        out[fname] = apply_name_mapping(raw, mapping)
    return out


def execute_python_snippet(code: str, workdir: Path) -> str:
    """Run agent-generated Python snippet inside an isolated temp directory."""
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(workdir),
            capture_output=True,
            text=True,
            timeout=15,
        )
        stdout = proc.stdout.strip()
        stderr = proc.stderr.strip()
        combined = ""
        if stdout:
            combined += f"STDOUT:\n{stdout}\n"
        if stderr:
            combined += f"STDERR:\n{stderr}\n"
        if not combined:
            combined = "(No output produced; use print() to display results.)"
        return combined[:4000]
    except subprocess.TimeoutExpired:
        return "ERROR: Execution timed out after 15 seconds."
    except Exception as exc:
        return f"ERROR: {exc}"


SYSTEM_PROMPT_DIRECT = (
    "You are a rigorous scientific diagnostic assistant evaluating Machine Learning "
    "Interatomic Potentials (MLIPs) based strictly on ML-PEG benchmark outputs. "
    "Ground every numerical claim in the provided JSON data. Never rely on outside "
    "assumptions about model names if they conflict with the provided data. "
    "If the provided data is insufficient to conclusively answer a mechanistic question, "
    "explicitly state that it cannot be determined from the given data and explain why."
)

SYSTEM_PROMPT_AGENT = (
    "You are a rigorous scientific diagnostic agent evaluating Machine Learning "
    "Interatomic Potentials (MLIPs). The current working directory contains three JSON "
    "files: `X23_summary.json`, `X23_per_system.json`, and `phonons_diamond_summary.json`. "
    "Use the `run_python_analysis` tool to inspect the files and compute exact numbers "
    "before answering. In your first tool call, print the schema/sample entries of the "
    "relevant JSON files cleanly rather than guessing nested dictionary structures blindly. "
    "Ground every numerical claim strictly in your tool outputs—never rely on prior memory "
    "about model names if it conflicts with the files. If the files are insufficient to "
    "conclusively answer a mechanistic question, explicitly state that it cannot be "
    "determined from the given data and propose a falsifiable verification test."
)


@dataclass
class EvalTrace:
    question_id: str
    tier: str
    model: str
    setting: str
    label_condition: str
    run_idx: int
    prompt_tokens: int
    output_tokens: int
    total_tokens: int
    est_cost_usd: float
    latency_sec: float
    tool_calls_count: int
    auto_check_pass: bool | None
    expected_ground_truth: str
    response: str
    tool_calls_log: list[dict[str, str]] = field(default_factory=list)


def run_direct(
    client: genai.Client,
    model: str,
    question: dict[str, Any],
    datasets: dict[str, str],
    temperature: float,
) -> tuple[str, int, int, int, list[dict[str, str]]]:
    data_blob = "\n\n".join(
        f"### File: {fname}\n```json\n{content}\n```"
        for fname, content in datasets.items()
    )
    user_prompt = f"{data_blob}\n\n### Question\n{question['question']}"

    resp = client.models.generate_content(
        model=model,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT_DIRECT,
            temperature=temperature,
        ),
    )
    usage = resp.usage_metadata
    p_tok = (usage.prompt_token_count or 0) if usage else 0
    o_tok = (usage.candidates_token_count or 0) if usage else 0
    t_tok = (usage.total_token_count or (p_tok + o_tok)) if usage else (p_tok + o_tok)
    return resp.text or "", p_tok, o_tok, t_tok, []


def run_code_agent(
    client: genai.Client,
    model: str,
    question: dict[str, Any],
    datasets: dict[str, str],
    temperature: float,
    max_turns: int = 10,
) -> tuple[str, int, int, int, list[dict[str, str]]]:
    tool_decl = types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="run_python_analysis",
                description=(
                    "Execute a Python 3 script in the directory containing "
                    "X23_summary.json, X23_per_system.json, and phonons_diamond_summary.json. "
                    "Use print() to return exact numbers and tables."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "code": types.Schema(
                            type=types.Type.STRING,
                            description="Self-contained Python 3 code to execute.",
                        )
                    },
                    required=["code"],
                ),
            )
        ]
    )

    total_p, total_o, total_t = 0, 0, 0
    tool_logs: list[dict[str, str]] = []

    with tempfile.TemporaryDirectory(prefix="mlpeg_agent_") as tmp:
        workdir = Path(tmp)
        for fname, content in datasets.items():
            (workdir / fname).write_text(content, encoding="utf-8")

        contents: list[Any] = [
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=question["question"])],
            )
        ]

        final_text = ""
        for _turn in range(max_turns):
            resp = client.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT_AGENT,
                    temperature=temperature,
                    tools=[tool_decl],
                    automatic_function_calling=types.AutomaticFunctionCallingConfig(
                        disable=True
                    ),
                ),
            )
            usage = resp.usage_metadata
            if usage:
                total_p += usage.prompt_token_count or 0
                total_o += usage.candidates_token_count or 0
                total_t += usage.total_token_count or 0

            if not resp.candidates:
                final_text = "[ERROR: Empty candidates returned]"
                break

            model_content = resp.candidates[0].content
            contents.append(model_content)

            if not resp.function_calls:
                final_text = resp.text or ""
                break

            fn_response_parts: list[types.Part] = []
            for fc in resp.function_calls:
                code = (fc.args or {}).get("code", "")
                output = execute_python_snippet(code, workdir)
                tool_logs.append({"tool": fc.name, "code": code, "output": output})
                fn_response_parts.append(
                    types.Part.from_function_response(
                        name=fc.name,
                        response={"result": output},
                    )
                )
            contents.append(types.Content(role="user", parts=fn_response_parts))
        else:
            # Force one final text-only synthesis turn so computed tool outputs are never lost
            contents.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(
                            text="Tool call budget reached. Provide your final grounded answer now based strictly on the tool outputs above."
                        )
                    ],
                )
            )
            resp = client.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT_AGENT,
                    temperature=temperature,
                ),
            )
            usage = resp.usage_metadata
            if usage:
                total_p += usage.prompt_token_count or 0
                total_o += usage.candidates_token_count or 0
                total_t += usage.total_token_count or 0
            final_text = resp.text or "[MAX_TURNS_REACHED without final text]"

    return final_text, total_p, total_o, total_t, tool_logs


def check_auto_tokens(response: str, tokens: list[str]) -> bool | None:
    if not tokens:
        return None
    resp_lower = response.lower()
    return all(tok.lower() in resp_lower for tok in tokens)


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Pathway 3 LLM Diagnostic Agent Evaluation Harness (Gemini API)"
    )
    p.add_argument(
        "--model",
        default="gemini-3.5-flash-lite",
        help="Gemini model name (default: gemini-3.5-flash-lite)",
    )
    p.add_argument(
        "--max-turns",
        type=int,
        default=10,
        help="Max tool-calling turns for code_agent (default: 10)",
    )
    p.add_argument(
        "--setting",
        choices=["direct", "code_agent", "both"],
        default="direct",
        help="Agent scaffolding setting",
    )
    p.add_argument(
        "--condition",
        choices=["real", "anonymized", "swapped", "all"],
        default="real",
        help="Model-name condition (use 'all' for full blind/counterfactual matrix)",
    )
    p.add_argument(
        "--qid",
        default=None,
        help="Run only a single question ID (e.g. Q1.1) for smoke testing",
    )
    p.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Repetitions per (question, setting, condition) for variance analysis",
    )
    p.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="Sampling temperature (default: 0.2)",
    )
    p.add_argument(
        "--out-prefix",
        default="gemini_eval",
        help="Output filename prefix inside eval_results/",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "paste-your-key-here":
        print(
            "ERROR: GEMINI_API_KEY not configured.\n"
            f"Please copy {PROJECT_ROOT / '.env.example'} to {PROJECT_ROOT / '.env'} "
            "and paste your Gemini API key.",
            file=sys.stderr,
        )
        sys.exit(1)

    client = genai.Client(api_key=api_key)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    settings = ["direct", "code_agent"] if args.setting == "both" else [args.setting]
    conditions = (
        ["real", "anonymized", "swapped"] if args.condition == "all" else [args.condition]
    )

    jsonl_path = RESULTS_DIR / f"{args.out_prefix}_traces.jsonl"
    csv_path = RESULTS_DIR / f"{args.out_prefix}_rubric_sheet.csv"

    traces: list[EvalTrace] = []
    for cond in conditions:
        mapping = NAME_CONDITIONS[cond]
        datasets = load_transformed_datasets(mapping)
        questions = build_questions(mapping)
        if args.qid:
            questions = [q for q in questions if q["id"] == args.qid]
            if not questions:
                print(f"ERROR: Unknown --qid '{args.qid}'. Valid: Q1.1..Q4.3", file=sys.stderr)
                sys.exit(1)

        for setting in settings:
            for q in questions:
                for run_idx in range(1, args.runs + 1):
                    t0 = time.perf_counter()
                    if setting == "direct":
                        resp_text, p_tok, o_tok, t_tok, tlogs = run_direct(
                            client, args.model, q, datasets, args.temperature
                        )
                    else:
                        resp_text, p_tok, o_tok, t_tok, tlogs = run_code_agent(
                            client,
                            args.model,
                            q,
                            datasets,
                            args.temperature,
                            max_turns=args.max_turns,
                        )
                    dt = round(time.perf_counter() - t0, 3)
                    cost = estimate_cost_usd(args.model, p_tok, o_tok)
                    auto_ok = check_auto_tokens(resp_text, q["auto_check_tokens"])

                    tr = EvalTrace(
                        question_id=q["id"],
                        tier=q["tier"],
                        model=args.model,
                        setting=setting,
                        label_condition=cond,
                        run_idx=run_idx,
                        prompt_tokens=p_tok,
                        output_tokens=o_tok,
                        total_tokens=t_tok,
                        est_cost_usd=cost,
                        latency_sec=dt,
                        tool_calls_count=len(tlogs),
                        auto_check_pass=auto_ok,
                        expected_ground_truth=q["expected_ground_truth"],
                        response=resp_text,
                        tool_calls_log=tlogs,
                    )
                    traces.append(tr)
                    with jsonl_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(asdict(tr), ensure_ascii=False) + "\n")

                    print(
                        f"[{q['id']} | {setting:10s} | {cond:10s} | run {run_idx}] "
                        f"tok={p_tok}+{o_tok} cost=${cost:.5f} t={dt:.2f}s "
                        f"tools={len(tlogs)} auto_check={auto_ok}"
                    )
                    if args.qid:
                        print("\n--- Model Response ---\n" + resp_text + "\n----------------------\n")

    # Export clean CSV grading sheet for manual Rubric scoring (Groundedness / Prior-Override / Abstention)
    csv_fields = [
        "question_id",
        "tier",
        "model",
        "setting",
        "label_condition",
        "run_idx",
        "auto_check_pass",
        "tool_calls_count",
        "prompt_tokens",
        "output_tokens",
        "est_cost_usd",
        "latency_sec",
        "rubric_accuracy_0_2",
        "rubric_groundedness_0_1",
        "rubric_prior_override_0_1",
        "rubric_abstention_ok_0_1",
        "expected_ground_truth",
        "response",
    ]
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        if write_header:
            writer.writeheader()
        for tr in traces:
            writer.writerow(
                {
                    "question_id": tr.question_id,
                    "tier": tr.tier,
                    "model": tr.model,
                    "setting": tr.setting,
                    "label_condition": tr.label_condition,
                    "run_idx": tr.run_idx,
                    "auto_check_pass": tr.auto_check_pass,
                    "tool_calls_count": tr.tool_calls_count,
                    "prompt_tokens": tr.prompt_tokens,
                    "output_tokens": tr.output_tokens,
                    "est_cost_usd": tr.est_cost_usd,
                    "latency_sec": tr.latency_sec,
                    "rubric_accuracy_0_2": "",
                    "rubric_groundedness_0_1": "",
                    "rubric_prior_override_0_1": "",
                    "rubric_abstention_ok_0_1": "",
                    "expected_ground_truth": tr.expected_ground_truth,
                    "response": tr.response,
                }
            )

    total_cost = sum(t.est_cost_usd for t in traces)
    total_tokens = sum(t.total_tokens for t in traces)
    print(f"\nDone! Runs={len(traces)} | Total tokens={total_tokens} | Est. cost=${total_cost:.5f}")
    print(f"Traces saved to: {jsonl_path}")
    print(f"Rubric CSV saved to: {csv_path}")


if __name__ == "__main__":
    main()
