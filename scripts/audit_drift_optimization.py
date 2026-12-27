#!/usr/bin/env python3
"""Audit six fixed drift-benchmark cases without changing inference modules."""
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
from joint_inference import simulate_two_conditions
from drift_inference import bootstrap_test

SCENARIOS = ("drift_shared_null", "drift_selection", "drift_variable_capture_null")
RESAMPLES, GAMMA, DELTA, ALPHA = 199, 4.0, 0.3, 0.05


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit_summary(fit):
    observed = fit["fitted"]
    return dict(
        observed_lr=fit["statistic"], p_bootstrap=fit["p_bootstrap"],
        exceedances=fit["exceedances"], reject_at_alpha_0_05=bool(fit["p_bootstrap"] <= ALPHA),
        alternative_deviance=observed["alternative"]["deviance"],
        null_deviance=observed["null"]["deviance"],
        null_rho_each=observed["null"]["rho_each"].tolist(),
        null_rho_on_bound=observed["null"]["rho_on_bound"],
        null_drift_on_bound=observed["null"]["drift_on_bound"],
        bootstrap_alternative_boundary_count=fit["bootstrap_alternative_boundary_count"],
        bootstrap_null_boundary_count=fit["bootstrap_null_boundary_count"],
        bootstrap_statistics=fit["bootstrap_statistics"].tolist(),
    )


def run_case(row, settings):
    started = time.perf_counter()
    seed = int(row["seed"])
    data, _ = simulate_two_conditions(seed=seed, n=int(row["trials_per_sample"]), **settings)
    fits = [bootstrap_test(data, gamma=GAMMA, delta=DELTA, resamples=RESAMPLES,
                           seed=seed + 1, starts=starts, bootstrap_starts=boot_starts)
            for starts, boot_starts in ((2, 1), (6, 4))]
    original, expanded = fits
    differences = expanded["bootstrap_statistics"] - original["bootstrap_statistics"]
    # Common RNG seeds alone are insufficient if fitted generating probabilities
    # change. Explicitly reconstruct and compare the sampled count arrays.
    draws = []
    for fit in fits:
        rng = np.random.default_rng(seed + 1 + 1327)
        draws.append(np.asarray([rng.binomial(data.trials, fit["fitted"]["null"]["probability"])
                                 for _ in range(RESAMPLES)]))
    draw_difference = draws[1] - draws[0]
    exceed = [fit["bootstrap_statistics"] >= fit["statistic"] - 1e-9 for fit in fits]
    return dict(
        scenario=row["scenario"], replicate=int(row["replicate"]), status="ok",
        simulation_seed=seed, bootstrap_seed=seed + 1,
        trials_per_sample=int(row["trials_per_sample"]), settings=settings,
        recorded_main=dict(observed_lr=float(row["lr"]), p_bootstrap=float(row["p_bootstrap"])),
        original_setting=fit_summary(original), expanded_setting=fit_summary(expanded),
        original_vs_main_lr_abs_difference=abs(original["statistic"] - float(row["lr"])),
        original_vs_main_p_abs_difference=abs(original["p_bootstrap"] - float(row["p_bootstrap"])),
        observed_lr_abs_difference=abs(expanded["statistic"] - original["statistic"]),
        p_abs_difference=abs(expanded["p_bootstrap"] - original["p_bootstrap"]),
        rejection_classification_changed=bool((expanded["p_bootstrap"] <= ALPHA) !=
                                             (original["p_bootstrap"] <= ALPHA)),
        bootstrap_lr_max_abs_difference=float(np.max(abs(differences))),
        bootstrap_lr_median_abs_difference=float(np.median(abs(differences))),
        bootstrap_lr_differences_above_1e_5=int(np.sum(abs(differences) > 1e-5)),
        bootstrap_exceedance_classification_changes=int(np.sum(exceed[0] != exceed[1])),
        generating_null_probability_max_abs_difference=float(np.max(abs(
            expanded["fitted"]["null"]["probability"] - original["fitted"]["null"]["probability"]))),
        bootstrap_count_arrays_identical=bool(not np.any(draw_difference)),
        bootstrap_resamples_with_changed_counts=int(np.sum(np.any(draw_difference != 0, axis=1))),
        bootstrap_changed_count_entries=int(np.sum(draw_difference != 0)),
        runtime_seconds=time.perf_counter() - started,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        parser.error("workers must be between 1 and 4")
    started = time.perf_counter()
    source = ROOT / "results/phase2/drift_main_replicates.csv"
    design_path = ROOT / "results/phase2/drift_main_design.json"
    protected = [source, design_path, ROOT / "src/joint_inference.py", ROOT / "src/drift_inference.py"]
    hashes = {str(path.relative_to(ROOT)): sha256(path) for path in protected}
    design = json.loads(design_path.read_text())
    if design["gamma"] != GAMMA or design["arguments"]["delta"] != DELTA:
        raise ValueError("Benchmark design does not match requested gamma/delta")
    settings = {item["name"]: item["settings"] for item in design["scenarios"]}
    if set(settings) != set(SCENARIOS):
        raise ValueError("Expected exactly the three predeclared drift scenarios")
    with source.open(newline="") as stream:
        records = list(csv.DictReader(stream))
    selected = []
    for scenario in SCENARIOS:
        cases = sorted((row for row in records if row["scenario"] == scenario),
                       key=lambda row: int(row["replicate"]))[:2]
        if [int(row["replicate"]) for row in cases] != [0, 1]:
            raise ValueError(f"Missing replicate 0 or 1 in {scenario}")
        if any(row["status"] != "ok" or int(row["bootstrap_resamples"]) != RESAMPLES for row in cases):
            raise ValueError("Selected source record failed or used a different resample count")
        selected.extend(cases)
    print(json.dumps({"selection_before_fitting": [
        {key: row[key] for key in ("scenario", "replicate", "seed")} for row in selected]}), flush=True)
    cases = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        jobs = {executor.submit(run_case, row, settings[row["scenario"]]): row for row in selected}
        for future in as_completed(jobs):
            row = jobs[future]
            try:
                result = future.result()
            except Exception as error:
                result = dict(scenario=row["scenario"], replicate=int(row["replicate"]),
                              simulation_seed=int(row["seed"]), status="failed",
                              error_type=type(error).__name__, error=str(error))
            cases.append(result)
            print(json.dumps({"completed": len(cases), "total": 6, "status": result["status"],
                              "scenario": result["scenario"], "replicate": result["replicate"],
                              "elapsed_seconds": round(time.perf_counter() - started, 1)}), flush=True)
    cases.sort(key=lambda row: (SCENARIOS.index(row["scenario"]), row["replicate"]))
    ok = [row for row in cases if row["status"] == "ok"]
    for path in protected:
        if sha256(path) != hashes[str(path.relative_to(ROOT))]:
            raise RuntimeError(f"Protected input changed during audit: {path}")
    summary = dict(selected_cases=6, completed_cases=len(ok), failed_cases=6-len(ok))
    for key in ("original_vs_main_lr_abs_difference", "original_vs_main_p_abs_difference",
                "observed_lr_abs_difference", "p_abs_difference", "bootstrap_lr_max_abs_difference"):
        summary["max_" + key] = max((row[key] for row in ok), default=None)
    summary.update(
        rejection_classification_changes=sum(row["rejection_classification_changed"] for row in ok),
        bootstrap_exceedance_classification_changes=sum(row["bootstrap_exceedance_classification_changes"] for row in ok),
        all_bootstrap_count_arrays_identical=bool(ok) and all(row["bootstrap_count_arrays_identical"] for row in ok),
    )
    result = dict(
        created_utc=datetime.now(timezone.utc).isoformat(),
        selection_rule="Replicate IDs 0 and 1 of all three drift scenarios, fixed before fitting; not selected by p-value",
        design=dict(gamma=GAMMA, delta=DELTA, resamples=RESAMPLES, alpha=ALPHA, workers=args.workers,
                    original=dict(starts=2, bootstrap_starts=1),
                    expanded=dict(starts=6, bootstrap_starts=4),
                    bootstrap_seed="recorded simulation seed + 1"),
        provenance=dict(protected_input_sha256=hashes, script_sha256=sha256(Path(__file__)),
                        numpy_version=np.__version__, scipy_version=scipy.__version__, python_version=sys.version),
        summary=summary, cases=cases, runtime_seconds=time.perf_counter()-started,
        scope="Numerical multistart sensitivity in six preselected realizations; not a certificate of global optimization, validation of all scenarios, or a finite-sample statistical guarantee.",
    )
    (ROOT / "results/phase2/drift_optimization_audit.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    if len(ok) != 6:
        raise SystemExit("Some cases failed; inspect drift_optimization_audit.json")


if __name__ == "__main__":
    main()
