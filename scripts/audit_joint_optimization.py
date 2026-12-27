#!/usr/bin/env python3
"""Preselected multistart sensitivity audit; does not modify inference code.

Select the first five replicate IDs in each of two declared null scenarios,
without using test results. Reconstruct the datasets from their recorded seeds.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import scipy
from joint_inference import bootstrap_test, simulate_two_conditions


SCENARIOS = {"null_biased_interior": (2.0, 2.0),
             "null_capture_boundary": (4.0, 4.0)}
RESAMPLES = 199
ALPHA = 0.05


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize_fit(fit: dict) -> dict:
    observed = fit["fitted"]
    return {
        "observed_lr": fit["statistic"],
        "p_bootstrap": fit["p_bootstrap"],
        "exceedances": fit["exceedances"],
        "reject_at_alpha_0_05": bool(fit["p_bootstrap"] <= ALPHA),
        "alternative_deviance": observed["alternative"]["deviance"],
        "null_deviance": observed["null"]["deviance"],
        "null_capture_ratio": observed["null"]["capture_ratio_signed"],
        "null_rho_at_boundary": observed["null"]["rho_on_bound"],
        "bootstrap_alternative_boundary_count": fit["bootstrap_alternative_boundary_count"],
        "bootstrap_statistics": fit["bootstrap_statistics"].tolist(),
    }


def run_case(row: dict) -> dict:
    start = time.perf_counter()
    seed, n = int(row["seed"]), int(row["trials_per_sample"])
    data, _ = simulate_two_conditions(seed=seed, n=n, capture=SCENARIOS[row["scenario"]])
    fits = []
    for starts, bootstrap_starts in [(2, 1), (6, 4)]:
        fits.append(bootstrap_test(data, gamma=4.0, resamples=RESAMPLES,
                                   seed=seed + 1, starts=starts,
                                   bootstrap_starts=bootstrap_starts))
    low, high = fits
    differences = high["bootstrap_statistics"] - low["bootstrap_statistics"]
    # Equal RNG seeds do not automatically imply equal Binomial samples when
    # the fitted generating probabilities differ. Check the actual counts.
    generated = []
    for fit in fits:
        rng = np.random.default_rng(seed + 1 + 1327)
        generated.append(np.asarray([rng.binomial(data.trials, fit["fitted"]["null"]["probability"])
                                     for _ in range(RESAMPLES)]))
    count_differences = generated[1] - generated[0]
    low_event = low["bootstrap_statistics"] >= low["statistic"] - 1e-9
    high_event = high["bootstrap_statistics"] >= high["statistic"] - 1e-9
    return {
        "scenario": row["scenario"], "replicate": int(row["replicate"]),
        "simulation_seed": seed, "bootstrap_seed": seed + 1,
        "trials_per_sample": n, "status": "ok",
        "recorded_main": {"observed_lr": float(row["lr"]),
                          "p_bootstrap": float(row["p_bootstrap"])},
        "original_setting": summarize_fit(low),
        "expanded_setting": summarize_fit(high),
        "original_vs_main_lr_abs_difference": abs(low["statistic"] - float(row["lr"])),
        "original_vs_main_p_abs_difference": abs(low["p_bootstrap"] - float(row["p_bootstrap"])),
        "observed_lr_abs_difference": abs(high["statistic"] - low["statistic"]),
        "p_abs_difference": abs(high["p_bootstrap"] - low["p_bootstrap"]),
        "bootstrap_lr_max_abs_difference": float(np.max(abs(differences))),
        "bootstrap_lr_median_abs_difference": float(np.median(abs(differences))),
        "bootstrap_lr_differences_above_1e_5": int(np.sum(abs(differences) > 1e-5)),
        "bootstrap_lr_differences_above_1e_3": int(np.sum(abs(differences) > 1e-3)),
        "bootstrap_exceedance_classification_changes": int(np.sum(low_event != high_event)),
        "rejection_classification_changed": bool((low["p_bootstrap"] <= ALPHA) !=
                                                (high["p_bootstrap"] <= ALPHA)),
        "generating_null_probability_max_abs_difference": float(np.max(abs(
            high["fitted"]["null"]["probability"] - low["fitted"]["null"]["probability"]))),
        "bootstrap_count_arrays_identical": bool(not np.any(count_differences)),
        "bootstrap_resamples_with_changed_counts": int(np.sum(np.any(count_differences != 0, axis=1))),
        "bootstrap_changed_count_entries": int(np.sum(count_differences != 0)),
        "bootstrap_max_abs_count_difference": int(np.max(abs(count_differences))),
        "runtime_seconds": time.perf_counter() - start,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    started = time.perf_counter()
    source = ROOT / "results/phase2/main_replicates.csv"
    module = ROOT / "src/joint_inference.py"
    source_hash, module_hash = digest(source), digest(module)
    with source.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    selected = []
    for scenario in SCENARIOS:
        candidates = sorted((r for r in rows if r["scenario"] == scenario),
                            key=lambda r: int(r["replicate"]))
        chosen = candidates[:5]
        if len(chosen) != 5 or [int(r["replicate"]) for r in chosen] != list(range(5)):
            raise ValueError(f"Expected replicate IDs 0--4 for {scenario}")
        if any(r["status"] != "ok" or int(r["bootstrap_resamples"]) != RESAMPLES for r in chosen):
            raise ValueError("Selected benchmark record failed or uses a different resample count")
        selected.extend(chosen)
    print(json.dumps({"selection_before_fitting": [
        {k: r[k] for k in ["scenario", "replicate", "seed"]} for r in selected]}), flush=True)
    cases = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_case, row): row for row in selected}
        for future in as_completed(futures):
            row = futures[future]
            try:
                result = future.result()
            except Exception as error:
                result = {"scenario": row["scenario"], "replicate": int(row["replicate"]),
                          "simulation_seed": int(row["seed"]), "status": "failed",
                          "error_type": type(error).__name__, "error": str(error)}
            cases.append(result)
            print(json.dumps({"completed": len(cases), "total": len(selected),
                              "scenario": result["scenario"], "replicate": result["replicate"],
                              "status": result["status"],
                              "elapsed_seconds": round(time.perf_counter() - started, 1)}), flush=True)
    cases.sort(key=lambda r: (list(SCENARIOS).index(r["scenario"]), r["replicate"]))
    ok = [r for r in cases if r["status"] == "ok"]
    assert digest(source) == source_hash and digest(module) == module_hash
    result = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "selection_rule": "Replicate IDs 0--4 in null_biased_interior and null_capture_boundary, fixed before fitting; not selected by p-value",
        "design": {"gamma": 4.0, "resamples": RESAMPLES, "alpha": ALPHA,
                   "original": {"starts": 2, "bootstrap_starts": 1},
                   "expanded": {"starts": 6, "bootstrap_starts": 4},
                   "both_use_seed": "recorded simulation seed + 1",
                   "scenario_capture": SCENARIOS, "workers": args.workers},
        "provenance": {"source_csv_sha256": source_hash, "joint_inference_sha256": module_hash,
                       "script_sha256": digest(Path(__file__)), "numpy_version": np.__version__,
                       "scipy_version": scipy.__version__, "python_version": sys.version},
        "summary": {
            "selected_cases": len(selected), "completed_cases": len(ok),
            "failed_cases": len(cases) - len(ok),
            "max_original_vs_main_lr_difference": max((r["original_vs_main_lr_abs_difference"] for r in ok), default=None),
            "max_original_vs_main_p_difference": max((r["original_vs_main_p_abs_difference"] for r in ok), default=None),
            "max_observed_lr_abs_difference": max((r["observed_lr_abs_difference"] for r in ok), default=None),
            "max_p_abs_difference": max((r["p_abs_difference"] for r in ok), default=None),
            "max_bootstrap_lr_abs_difference": max((r["bootstrap_lr_max_abs_difference"] for r in ok), default=None),
            "rejection_classification_changes": sum(r["rejection_classification_changed"] for r in ok),
            "bootstrap_exceedance_classification_changes": sum(r["bootstrap_exceedance_classification_changes"] for r in ok),
            "all_bootstrap_count_arrays_identical": all(r["bootstrap_count_arrays_identical"] for r in ok),
        },
        "cases": cases, "runtime_seconds": time.perf_counter() - started,
        "scope": "Numerical multistart sensitivity in ten preselected null realizations. Does not establish global optima, validate all scenarios, or give finite-sample statistical guarantees.",
    }
    output = ROOT / "results/phase2/optimization_audit.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["summary"], indent=2), flush=True)
    if len(ok) != len(selected):
        raise SystemExit("Some audit cases failed; inspect optimization_audit.json")


if __name__ == "__main__":
    main()
