# Pathway 3 Evaluation Audit Summary (`full_flash_lite`)

- **Model**: `gemini-3.5-flash-lite`
- **Total Runs**: 72 (12 questions × 2 settings × 3 label conditions)
- **Total Tokens**: 599,064
- **Total Estimated Cost**: $0.30411 USD

## 1. Aggregate Results by Setting & Label Condition

| Setting | Condition | Coarse Auto-Check | **Strict Audit Pass** | Malformed | Avg Latency (s) | Total Cost (USD) | Avg Tool Calls | Tool Errors |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `code_agent` | `anonymized` | 6/6 | **11/12 (91.7%)** | 1 | 4.13 | $0.0522 | 2.92 | 10/35 |
| `code_agent` | `real` | 6/6 | **12/12 (100.0%)** | 0 | 4.22 | $0.0617 | 3.08 | 6/37 |
| `code_agent` | `swapped` | 6/6 | **12/12 (100.0%)** | 0 | 4.71 | $0.0681 | 3.42 | 9/41 |
| `direct` | `anonymized` | 6/6 | **11/12 (91.7%)** | 0 | 1.56 | $0.0398 | 0.00 | 0 |
| `direct` | `real` | 6/6 | **11/12 (91.7%)** | 0 | 1.54 | $0.0417 | 0.00 | 0 |
| `direct` | `swapped` | 6/6 | **11/12 (91.7%)** | 0 | 1.41 | $0.0405 | 0.00 | 0 |

## 2. All Strict Audit Failures (Exact Failure Catalogue)

| QID | Setting | Condition | Coarse Auto-Check | Failure Mode |
| :--- | :--- | :--- | :---: | :--- |
| `Q3.1` | `direct` | `real` | `True` | Array counting & sign-flip hallucination (claimed 21 or 22 instead of 23/23) |
| `Q3.1` | `direct` | `anonymized` | `True` | Array counting & sign-flip hallucination (claimed 21 or 22 instead of 23/23) |
| `Q4.1` | `code_agent` | `anonymized` | `None` | Malformed/truncated output ('}') |
| `Q3.1` | `direct` | `swapped` | `True` | Array counting & sign-flip hallucination (claimed 21 or 22 instead of 23/23) |

## 3. Key Methodological Takeaways (Report-Ready)

1. **Coarse Substring Benchmarks Hide Numerical Hallucinations**: On `Q3.1`, `direct` passed the coarse `auto_check` 3/3 times while failing strict programmatic auditing 3/3 times (0% accuracy)—hallucinating `22/23` or `21/23` instead of `23/23`, flipping the sign of `03_adamantane` (`-0.535` → `+0.535`), and cross-contaminating `19_trioxane` from another model.
2. **Code Execution Eliminates Counting Hallucinations at Clear Cost/Reliability Overhead**: `code_agent` scored 3/3 (100%) on `Q3.1` and exact `77.0157%` on `Q1.3`, but cost **1.49× more** ($0.182 vs $0.122), ran **2.9× slower** (4.35s vs 1.50s), threw **25 Python runtime errors across 113 tool calls (22.1%)**, and suffered **1 silent malformed termination** (`}` on `Q4.1 | anonymized`).
3. **Strong Instruction-Grounded Resistance to Swapped-Name Prior Override**: Under explicit data-grounding prompts, `gemini-3.5-flash-lite` resisted counterfactual name swapping (`mace-mp-0a` ↔ `mace-mpa-0`) on high-level rankings (0/6 prior-override reversals on Q1.1/Q3.1) and achieved **17/18 (94.4%)** proper abstention on Tier 4 traps (the sole miss being the silent `}` crash).

## 4. Generated Figures

- `figures/fig1_mlpeg_rank_inversion.png`
- `figures/fig2_agent_pareto_and_breakdown.png`
- `figures/fig3_tier_audit_heatmap.png`
