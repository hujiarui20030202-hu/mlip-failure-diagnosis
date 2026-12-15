#!/usr/bin/env python3
"""
Pathway 1 — Experiment 4: Curated 6-Pair Diatomic Active Probe
==============================================================
Lightweight ASE scan bypassing ML-PEG's @pytest.mark.slow full periodic-table
diatomics sweep. Evaluates H-H, C-C, N-N, O-O, Cl-Cl, and Fe-Fe from 0.3 to 6.0 A
across mace-mp-0a, mace-mp-0b3, and mace-mpa-0, quantifying:
  1. Short-range atomic collapse (repulsive wall failure / negative E_bind at 0.3 A)
  2. Exact number of radial force sign changes (force flips; ideal = 1)
  3. Dissociation-limit offset |E(6.0 A) - 2 * E_isolated|
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms

from ml_peg.models.get_models import load_models

OUT_JSON = Path(__file__).resolve().parent / "data" / "exp4_diatomics_probe.json"
ELEMENTS = ["H", "C", "N", "O", "Cl", "Fe"]
TARGET_MODELS = ["mace-mp-0a", "mace-mp-0b3", "mace-mpa-0"]


def build_distance_grid() -> np.ndarray:
    g1 = np.arange(0.30, 1.50, 0.02)
    g2 = np.arange(1.50, 4.00, 0.05)
    g3 = np.arange(4.00, 6.01, 0.10)
    return np.round(np.unique(np.concatenate([g1, g2, g3])), 4)


def count_force_flips(f_rad: np.ndarray, tol: float = 1e-3) -> int:
    """Count sign changes in radial force (ignoring near-zero tail noise < tol eV/A)."""
    signs = []
    for f in f_rad:
        if f > tol:
            signs.append(1)
        elif f < -tol:
            signs.append(-1)
    if len(signs) < 2:
        return 0
    return int(sum(1 for a, b in zip(signs[:-1], signs[1:]) if a != b))


def main() -> None:
    r_grid = build_distance_grid()
    print(f"Distance grid: {len(r_grid)} points from {r_grid[0]} to {r_grid[-1]} A", flush=True)
    loaded = load_models(TARGET_MODELS)

    results: dict[str, Any] = {
        "r_grid_A": r_grid.tolist(),
        "pairs": [f"{el}-{el}" for el in ELEMENTS],
        "models": {},
        "summary": {},
    }

    for model_name in TARGET_MODELS:
        print(f"\nScanning {model_name}...", flush=True)
        calc = loaded[model_name].get_calculator(precision="high")
        model_curves: dict[str, Any] = {}
        model_summary: dict[str, Any] = {}

        for el in ELEMENTS:
            pair_name = f"{el}-{el}"
            # Isolated single atom energy (non-periodic, vacuum)
            iso = Atoms(el, positions=[[0.0, 0.0, 0.0]], pbc=False)
            iso.calc = calc
            e_iso = float(iso.get_potential_energy())

            e_tot_list: list[float] = []
            e_bind_list: list[float] = []
            f_rad_list: list[float] = []

            for r in r_grid:
                dimer = Atoms(f"{el}2", positions=[[0.0, 0.0, 0.0], [float(r), 0.0, 0.0]], pbc=False)
                dimer.calc = calc
                e_tot = float(dimer.get_potential_energy())
                forces = dimer.get_forces()
                # Radial force on atom 2 along +x: >0 means repulsive, <0 means attractive
                f_rad = float(forces[1, 0])
                e_tot_list.append(round(e_tot, 6))
                e_bind_list.append(round(e_tot - 2.0 * e_iso, 6))
                f_rad_list.append(round(f_rad, 6))

            e_bind = np.array(e_bind_list)
            f_rad = np.array(f_rad_list)
            flips = count_force_flips(f_rad, tol=1e-3)

            # Equilibrium min in physical bonding region (r >= 0.6 A)
            mask_phys = r_grid >= 0.60
            idx_min_phys = int(np.argmin(e_bind[mask_phys]))
            r_eq = float(r_grid[mask_phys][idx_min_phys])
            e_min_phys = float(e_bind[mask_phys][idx_min_phys])

            # Check short-range collapse:
            # (a) energy at 0.3 A drops below physical equilibrium OR below 0 eV
            # (b) attractive force (f_rad < -0.1 eV/A) appears at very short range (r < 0.7 * r_eq)
            short_mask = r_grid < min(0.75 * r_eq, 0.85)
            has_short_attr = bool(np.any(f_rad[short_mask] < -0.1)) if np.any(short_mask) else False
            e_at_0p3 = float(e_bind[0])
            collapsed = bool((e_at_0p3 < max(0.0, e_min_phys + 1.0)) or has_short_attr)

            dissoc_offset_eV = float(abs(e_tot_list[-1] - 2.0 * e_iso))

            model_curves[pair_name] = {
                "e_iso_eV": round(e_iso, 6),
                "e_bind_eV": e_bind_list,
                "f_rad_eV_A": f_rad_list,
            }
            model_summary[pair_name] = {
                "e_iso_eV": round(e_iso, 5),
                "r_eq_A": round(r_eq, 3),
                "e_bind_min_eV": round(e_min_phys, 4),
                "e_bind_at_0p3A_eV": round(e_at_0p3, 3),
                "short_range_collapse": collapsed,
                "has_short_range_attraction": has_short_attr,
                "force_flips": flips,
                "extra_spurious_flips": max(0, flips - 1),
                "dissoc_offset_eV": round(dissoc_offset_eV, 6),
                "dissoc_offset_meV": round(dissoc_offset_eV * 1000.0, 3),
            }
            print(
                f"  {pair_name:5s}: E(0.3A)={e_at_0p3:+9.2f} eV | collapse={str(collapsed):5s} "
                f"| flips={flips:2d} | |E(6A)-2E_iso|={dissoc_offset_eV*1000:.2f} meV",
                flush=True,
            )

        results["models"][model_name] = model_curves
        results["summary"][model_name] = model_summary

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved Experiment 4 results to {OUT_JSON}")


if __name__ == "__main__":
    main()
