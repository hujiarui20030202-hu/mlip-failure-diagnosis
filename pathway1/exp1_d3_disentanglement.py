#!/usr/bin/env python3
"""
Pathway 1 — Experiment 1: D3 Confounding Disentanglement on X23
===============================================================
Reads the locally cached X23 solid + molecule structures from ML-PEG and
evaluates:
  - Bare MLIP (D3 disabled) vs MLIP+D3 for mace-mp-0a, mace-mp-0b3, mace-mpa-0
  - Native dispersion-trained control: mace-off-24-M (no post-hoc D3)

Decomposes total X23 lattice-energy error into:
  Total_Pred = Bare_MLIP_Pred + D3_Contribution
  Total_Err  = (Bare_MLIP_Pred - Ref_DMC) + D3_Contribution
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from ase import units
from ase.io import read

from ml_peg.models.get_models import load_models

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = Path(__file__).resolve().parent / "data" / "exp1_d3_disentanglement.json"
X23_STRUCT_DIR = (
    PROJECT_ROOT / "ml-peg" / "ml_peg" / "calcs" / "molecular_crystal" / "X23" / "outputs" / "mace-mp-0a"
)

EV_TO_KJ_PER_MOL = units.mol / units.kJ


def compute_x23_lattice_energies(calc: Any, xyz_files: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for xyz_file in xyz_files:
        structs = read(xyz_file, index=":")
        solid, molecule = structs[0], structs[1]
        # Clear any pre-attached SinglePointCalculator from ML-PEG output
        solid.calc = calc
        molecule.calc = calc
        solid.info.setdefault("charge", 0)
        solid.info.setdefault("spin", 1)
        molecule.info.setdefault("charge", 0)
        molecule.info.setdefault("spin", 1)

        e_solid = float(solid.get_potential_energy())
        e_mol = float(molecule.get_potential_energy())
        n_mol = float(solid.info["num_molecules"])
        ref = float(solid.info["ref"])
        system = str(solid.info["system"])

        e_lat = ((e_solid / n_mol) - e_mol) * EV_TO_KJ_PER_MOL
        rows.append(
            {
                "system": system,
                "ref_kJ_mol": round(ref, 4),
                "pred_kJ_mol": round(e_lat, 4),
                "err_kJ_mol": round(e_lat - ref, 4),
                "abs_err_kJ_mol": round(abs(e_lat - ref), 4),
            }
        )
    return rows


def load_existing_mlpeg_x23(model_name: str) -> list[dict[str, Any]] | None:
    model_dir = (
        PROJECT_ROOT / "ml-peg" / "ml_peg" / "calcs" / "molecular_crystal" / "X23" / "outputs" / model_name
    )
    if not model_dir.exists():
        return None
    xyz_files = sorted(model_dir.glob("*.xyz"))
    if len(xyz_files) != 23:
        return None
    rows: list[dict[str, Any]] = []
    for xyz_file in xyz_files:
        structs = read(xyz_file, index=":")
        solid, molecule = structs[0], structs[1]
        e_solid = float(solid.get_potential_energy())
        e_mol = float(molecule.get_potential_energy())
        n_mol = float(solid.info["num_molecules"])
        ref = float(solid.info["ref"])
        system = str(solid.info["system"])
        e_lat = ((e_solid / n_mol) - e_mol) * EV_TO_KJ_PER_MOL
        rows.append(
            {
                "system": system,
                "ref_kJ_mol": round(ref, 4),
                "pred_kJ_mol": round(e_lat, 4),
                "err_kJ_mol": round(e_lat - ref, 4),
                "abs_err_kJ_mol": round(abs(e_lat - ref), 4),
            }
        )
    return rows


def main() -> None:
    xyz_files = sorted(X23_STRUCT_DIR.glob("*.xyz"))
    assert len(xyz_files) == 23, f"Expected 23 X23 files, found {len(xyz_files)}"

    target_models = ["mace-mp-0a", "mace-mp-0b3", "mace-mpa-0", "mace-off-24-M"]
    loaded = load_models(target_models)

    results: dict[str, Any] = {"models": {}, "summary": {}}

    for name in target_models:
        model = loaded[name]
        print(f"Running Bare {name} on X23 (23 systems)...", flush=True)
        bare_calc = model.get_calculator(precision="high")
        bare_rows = compute_x23_lattice_energies(bare_calc, xyz_files)

        if not model.trained_on_dispersion:
            d3_rows = load_existing_mlpeg_x23(name)
            if d3_rows is None:
                print(f"Running {name} + D3 on X23 (23 systems)...", flush=True)
                d3_calc = model.add_d3_calculator(bare_calc)
                d3_rows = compute_x23_lattice_energies(d3_calc, xyz_files)
            else:
                print(f"Loaded existing ML-PEG +D3 outputs for {name}.", flush=True)
        else:
            d3_rows = None

        combined: list[dict[str, Any]] = []
        for idx, b in enumerate(bare_rows):
            entry = {
                "system": b["system"],
                "ref_kJ_mol": b["ref_kJ_mol"],
                "bare_pred_kJ_mol": b["pred_kJ_mol"],
                "bare_err_kJ_mol": b["err_kJ_mol"],
            }
            if d3_rows is not None:
                d = d3_rows[idx]
                d3_contrib = round(d["pred_kJ_mol"] - b["pred_kJ_mol"], 4)
                entry.update(
                    {
                        "d3_contrib_kJ_mol": d3_contrib,
                        "total_pred_kJ_mol": d["pred_kJ_mol"],
                        "total_err_kJ_mol": d["err_kJ_mol"],
                    }
                )
            else:
                entry.update(
                    {
                        "d3_contrib_kJ_mol": 0.0,
                        "total_pred_kJ_mol": b["pred_kJ_mol"],
                        "total_err_kJ_mol": b["err_kJ_mol"],
                    }
                )
            combined.append(entry)

        bare_errs = np.array([x["bare_err_kJ_mol"] for x in combined])
        tot_errs = np.array([x["total_err_kJ_mol"] for x in combined])
        d3_contribs = np.array([x["d3_contrib_kJ_mol"] for x in combined])

        summary = {
            "trained_on_dispersion": bool(model.trained_on_dispersion),
            "bare_mae_kJ_mol": round(float(np.mean(np.abs(bare_errs))), 3),
            "bare_me_kJ_mol": round(float(np.mean(bare_errs)), 3),
            "mean_d3_contrib_kJ_mol": round(float(np.mean(d3_contribs)), 3),
            "total_mae_kJ_mol": round(float(np.mean(np.abs(tot_errs))), 3),
            "total_me_kJ_mol": round(float(np.mean(tot_errs)), 3),
            "bare_wrong_sign_count": int(sum(1 for x in combined if x["bare_pred_kJ_mol"] > 0)),
            "total_wrong_sign_count": int(sum(1 for x in combined if x["total_pred_kJ_mol"] > 0)),
        }
        results["models"][name] = combined
        results["summary"][name] = summary
        print(f"  -> {name}: {summary}", flush=True)

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved Experiment 1 results to {OUT_JSON}")


if __name__ == "__main__":
    main()
