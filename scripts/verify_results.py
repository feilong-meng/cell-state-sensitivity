#!/usr/bin/env python3
"""Check archived benchmark arithmetic and source versions without refitting."""
from pathlib import Path
import csv
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parents[1]


def read_json(relative):
    return json.loads((ROOT / relative).read_text())


def check_hashes(mapping):
    for name, expected in mapping.items():
        content = (ROOT / name).read_bytes()
        if hashlib.sha256(content).hexdigest() == expected:
            continue
        # The archived extension run used the earlier output-directory name.
        # Undo only that exact path edit before checking its original source hash.
        if name == 'scripts/run_extensions_benchmark.py':
            current = b"out = ROOT / 'results/count_benchmarks'"
            original = b"out = ROOT / 'results/phase2'"
            assert content.count(current) == 1, name
            content = content.replace(current, original, 1)
        assert hashlib.sha256(content).hexdigest() == expected, name


def main():
    count = 0
    for label in ("main", "drift_main", "bb_main"):
        prefix = f"results/count_benchmarks/{label}"
        report = read_json(prefix + "_summary.json")
        design = read_json(prefix + "_design.json")
        check_hashes(design.get("implementation_sha256", {}))
        with (ROOT / (prefix + "_replicates.csv")).open(newline="") as handle:
            records = list(csv.DictReader(handle))
        assert len({(r["scenario"], r["replicate"]) for r in records}) == len(records)
        for summary in report["summaries"]:
            all_rows = [r for r in records if r["scenario"] == summary["scenario"]]
            rows = [r for r in all_rows if r["status"] == "ok"]
            # The archived rule reuses some random streams across scenarios.
            # Replicates within each scenario must have distinct data seeds.
            assert len({r["seed"] for r in all_rows}) == len(all_rows)
            assert len(all_rows) == design["arguments"]["replicates"]
            assert len(rows) == summary["completed"]
            assert len(all_rows) - len(rows) == summary["failures"]
            rejections = sum(float(r["p_bootstrap"]) <= .05 for r in rows)
            assert rejections == summary["rejections"]
            assert math.isclose(rejections / len(rows), summary["rejection_fraction"])
            for row in rows:
                p, b = float(row["p_bootstrap"]), int(row["bootstrap_resamples"])
                assert b == design["arguments"]["resamples"]
                assert 0 < p <= 1 and abs(p * (b + 1) - round(p * (b + 1))) < 1e-8
                assert math.isfinite(float(row["lr"])) and float(row["lr"]) >= 0
                if row.get("exceedances"):
                    assert math.isclose(p, (int(row["exceedances"]) + 1) / (b + 1))
        count += len(records)
        print(f"{label}: {len(records)} records verified")
    report = read_json("results/comparison/main_summary.json")
    check_hashes(report["design"]["source_sha256"])
    records = read_json("results/comparison/main_replicates.json")
    assert len({tuple(r["data_seed_entropy"]) for r in records}) == len(records)
    for summary in report["summaries"]:
        all_rows = [r for r in records if r["scenario"] == summary["scenario"]]
        rows = [r for r in all_rows if r["status"] == "ok"]
        assert len(all_rows) == report["design"]["arguments"]["replicates"]
        assert len(rows) == summary["completed"]
        assert len(all_rows) - len(rows) == summary["failures"]
        for name, expected in summary["methods"].items():
            assert sum(r[name]["p"] <= .05 for r in rows) == expected["rejections"]
            for row in rows:
                assert len(row["observations"]) == 40
                assert 0 <= row[name]["p"] <= 1 and math.isfinite(row[name]["lr"]) and row[name]["lr"] >= 0
                assert row["alternative_nll_difference_between_methods"] < 1e-5
                if "bootstrap" in name:
                    assert row[name]["p"] == (row[name]["exceedances"] + 1) / (row[name]["resamples"] + 1)
    print(f"Gaussian comparison: {len(records)} records verified")
    count += len(records)
    real = read_json("results/comparison/real_data_comparison.json")
    with (ROOT / "data/processed/sw620_reported_means.csv").open() as handle:
        sw_rows = list(csv.DictReader(handle))
    lookup = {(r["initial_population"], int(r["time_days"])): float(r["reported_mean_fraction"]) for r in sw_rows}
    sw = real["sw620"]
    assert len(lookup) == len(sw["values"]) == 24
    for t, p0, value in zip(sw["time_days"], sw["initial_fraction"], sw["values"]):
        population = "CD133-positive" if p0 == 1 else "CD133-negative"
        assert abs(lookup[population, int(t)] - value) < 1e-12
    with (ROOT / "data/processed/hcc38/hcc38_fig5e_postbaseline.csv").open() as handle:
        hcc_rows = list(csv.DictReader(handle))
    assert hcc_rows == real["hcc38"]["observations_in_input_order"]
    assert len(hcc_rows) == 60
    print(f"PASS: {count} benchmark records, 24 SW620 means and 60 HCC38 post-baseline fractions")
    print("No simulations or optimisation were rerun; tests are a separate command.")


if __name__ == "__main__":
    main()
