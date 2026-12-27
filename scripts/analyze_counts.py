#!/usr/bin/env python3
"""Analyze explicitly supplied state counts under an independent-sample model.

This interface validates count structure, not experimental independence or the
biological adequacy of the model. It never reconstructs counts from percentages.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import scipy
from joint_inference import BinomialSeries

REQUIRED = ("condition", "time", "initial", "successes", "trials")
ALLOWED = set(REQUIRED) | {"sample_id"}


def finite_number(value: str, field: str, line: int) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"CSV line {line}: {field} must be numeric") from error
    if not math.isfinite(number):
        raise ValueError(f"CSV line {line}: {field} must be finite")
    return number


def exact_count(value: str, field: str, line: int) -> int:
    try:
        number = Decimal(value.strip())
    except (AttributeError, InvalidOperation) as error:
        raise ValueError(f"CSV line {line}: {field} must be an explicit integer count") from error
    if not number.is_finite() or number != number.to_integral_value():
        raise ValueError(f"CSV line {line}: {field} must be a finite integer count")
    if not 0 <= number <= 2**53:
        raise ValueError(f"CSV line {line}: {field} must be between 0 and 2**53")
    return int(number)


def read_counts(raw: bytes):
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError("Input must be a UTF-8 comma-separated CSV") from error
    reader = csv.DictReader(io.StringIO(text, newline=""), strict=True)
    fields = reader.fieldnames
    if fields is None or len(fields) != len(set(fields)):
        raise ValueError("CSV requires a header with no duplicate column names")
    missing, extra = set(REQUIRED) - set(fields), set(fields) - ALLOWED
    if missing or extra:
        raise ValueError(f"Invalid CSV header; missing={sorted(missing)}, unsupported={sorted(extra)}")
    mapping, rows, seen_ids = {}, [], set()
    for raw_row in reader:
        line = reader.line_num
        if None in raw_row or any(value is None for value in raw_row.values()):
            raise ValueError(f"CSV line {line}: wrong number of columns")
        condition = raw_row["condition"].strip()
        if not condition:
            raise ValueError(f"CSV line {line}: condition must be nonempty")
        if condition not in mapping:
            mapping[condition] = len(mapping)
        sample_id = raw_row.get("sample_id")
        if sample_id is not None:
            sample_id = sample_id.strip()
            if not sample_id or sample_id in seen_ids:
                raise ValueError(f"CSV line {line}: supplied sample_id must be nonempty and unique")
            seen_ids.add(sample_id)
        rows.append(dict(
            csv_line=line, sample_id=sample_id, condition=condition,
            condition_index=mapping[condition],
            time=finite_number(raw_row["time"], "time", line),
            initial=finite_number(raw_row["initial"], "initial", line),
            successes=exact_count(raw_row["successes"], "successes", line),
            trials=exact_count(raw_row["trials"], "trials", line),
        ))
    if not rows:
        raise ValueError("CSV contains no observations")
    # Reuse the inference module's bounds, shape, time, and group-size checks.
    data = BinomialSeries(
        condition=np.asarray([r["condition_index"] for r in rows], dtype=int),
        time=np.asarray([r["time"] for r in rows], dtype=float),
        initial=np.asarray([r["initial"] for r in rows], dtype=float),
        successes=np.asarray([r["successes"] for r in rows], dtype=np.int64),
        trials=np.asarray([r["trials"] for r in rows], dtype=np.int64),
    )
    if sum(r["trials"] for r in rows) > 2**53:
        raise ValueError("Sum of trials must not exceed 2**53 for this numerical implementation")
    return data, mapping, rows


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def numerical_warnings(fit: dict, model: str) -> dict:
    """Limited numerical screening, not a validity or convergence guarantee."""
    reasons = []
    details = {"projected_gradient_screening_threshold": 1e-3}
    if model == "beta-binomial":
        fitted = fit["fitted"]
        observed_boundary = any(fitted[name].get("diagnostics", {}).get("kappa_on_computational_bound", False)
                                for name in ("alternative", "null"))
        counts = fit.get("bootstrap_boundary_counts", {})
        bootstrap_boundary = int(counts.get("alternative_kappa", 0)) + int(counts.get("null_kappa", 0))
        bootstrap_gradient = float(fit.get("bootstrap_optimization", {}).get("maximum_projected_gradient", 0.0))
        observed_gradient = float(fitted.get("maximum_projected_gradient", 0.0))
        if observed_boundary or bootstrap_boundary:
            reasons.append("Beta-Binomial concentration reached a computational bound in an observed or bootstrap fit.")
        if bootstrap_gradient > 1e-3:
            reasons.append("Bootstrap maximum projected gradient exceeds the 1e-3 numerical screening threshold.")
        if observed_gradient > 1e-3:
            reasons.append("Observed-fit maximum projected gradient exceeds the 1e-3 numerical screening threshold.")
        details.update(observed_kappa_boundary=bool(observed_boundary),
                       bootstrap_kappa_boundary_hits=bootstrap_boundary,
                       bootstrap_maximum_projected_gradient=bootstrap_gradient,
                       observed_maximum_projected_gradient=observed_gradient)
    return {"needs_numerical_review": bool(reasons), "reasons": reasons, "screening": details,
            "scope": "This numerical screen is not a statistical guarantee; false does not certify accuracy or applicability. The original p-value is retained.",
            "beta_binomial_limit_caution": "Reliability near the Binomial limit is not established; concentration bounds and optimization stagnation can affect results." if model == "beta-binomial" else None}


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(text)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="CSV of supplied integer counts")
    parser.add_argument("--output", type=Path, required=True, help="Full analysis JSON; replaced on success")
    parser.add_argument("--gamma", type=float, required=True, help="Capture-ratio bound, finite and >=1")
    parser.add_argument("--model", choices=("binomial", "beta-binomial"), default="binomial")
    parser.add_argument("--delta", type=float, default=0.0,
                        help="Allowed between-condition log capture difference; not a time-drift rate")
    parser.add_argument("--resamples", type=int, default=199)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--starts", type=int, default=3)
    args = parser.parse_args()
    if not math.isfinite(args.gamma) or args.gamma < 1:
        parser.error("--gamma must be finite and >= 1")
    if not math.isfinite(50.0 * args.gamma):
        parser.error("--gamma is too large for the computational rate bounds")
    if not math.isfinite(args.delta) or args.delta < 0:
        parser.error("--delta must be finite and >= 0")
    if args.model == "beta-binomial" and args.delta > 0:
        parser.error("Beta-Binomial with capture drift is not supported; use --delta 0")
    if args.resamples < 19 or args.starts < 1 or args.seed < 0:
        parser.error("Require --resamples >= 19, --starts >= 1, and --seed >= 0")
    try:
        source, destination = args.input.resolve(), args.output.resolve()
        if source == destination or (destination.exists() and source.samefile(destination)):
            raise ValueError("--output must not overwrite the input CSV")
        raw = source.read_bytes()
        data, mapping, rows = read_counts(raw)
        if args.delta > 0 and data.conditions != 2:
            raise ValueError("--delta > 0 requires exactly two conditions and --model binomial")
        extra = {}
        if args.model == "beta-binomial":
            from overdispersed_inference import bootstrap_test
            backend = "overdispersed_inference"
        elif args.delta > 0:
            from drift_inference import bootstrap_test
            backend, extra = "drift_inference", {"delta": args.delta}
        else:
            from joint_inference import bootstrap_test
            backend = "joint_inference"
        fit = bootstrap_test(data, gamma=args.gamma, resamples=args.resamples,
                             seed=args.seed, starts=args.starts, bootstrap_starts=1, **extra)
        warnings = numerical_warnings(fit, args.model)
        result = {
            "schema_version": 1,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "input": {"path": str(source), "sha256": hashlib.sha256(raw).hexdigest(),
                      "bytes": len(raw), "observations": len(rows), "conditions": data.conditions,
                      "condition_mapping": mapping, "condition_mapping_order": "first appearance after trimming whitespace",
                      "rows": rows},
            "analysis": {"model": args.model, "backend": backend, "gamma": args.gamma,
                         "delta": args.delta, "resamples": args.resamples, "seed": args.seed,
                         "starts": args.starts, "bootstrap_starts": 1,
                         "positive_state": "state 1, as defined by the supplied successes counts",
                         "capture_orientation": "d = detection_efficiency_state_1 / detection_efficiency_state_2",
                         "delta_definition": "abs(log(d_condition_0)-log(d_condition_1)) <= delta; ratios remain fixed in time"},
            "parameter_units": {
                "input_time_unit": "unspecified user-supplied unit; must be consistent throughout CSV",
                "time_scale_T": data.time_scale, "fitted_time_coordinate": "time / max(time)",
                "full_parameter_order_per_condition": ["log(b*T)", "log(c*T)", "a*T"],
                "matrix_in_inverse_input_time_units": "B = [[theta[2]/T, exp(theta[0])/T], [exp(theta[1])/T, 0]]",
                "scalar_growth_gauge": "B[1,1]=0; a common growth offset is not identified from compositions",
                "rho": "natural log of a dimensionless capture ratio",
                "kappa_if_present": "dimensionless common Beta-Binomial concentration; estimated separately under null and alternative",
            },
            "assumptions_required_not_verified": [
                "Rows are independent observations under the selected count model; sample_id is only a row identifier, not a verified culture or biological-replicate ID.",
                "Binomial: known-size count samples around deterministic trajectories. Beta-Binomial: independent overdispersed counts with one common concentration; it does not model culture or temporal correlation.",
                "Each initial is a known fixed observed state-1 fraction for that trajectory. Finite initial-count uncertainty is not propagated by this interface.",
                "The state definition and counted population are consistent; trials is the actual gated denominator for successes, not a culture total or a denominator inferred from percentages.",
                "Constant dynamics within each condition and the specified fixed-in-time bounded detection mechanism are adequate over the supplied time interval.",
                "Bootstrap calibration is fitted-null and numerical, not an exact finite-sample guarantee. Computational boundaries and failure diagnostics require review.",
            ],
            "interpretation_limit": "Joint model compatibility only. Rejection does not identify biological selection versus detection changes or model error; non-rejection does not prove equal growth.",
            "warnings": warnings,
            "software": {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__},
            "fit": fit,
        }
        encoded = json.dumps(result, default=json_value, indent=2, allow_nan=False) + "\n"
        atomic_write(destination, encoded)
    except (OSError, csv.Error, ValueError, TypeError, ArithmeticError, RuntimeError) as error:
        parser.exit(2, f"analysis failed: {error}\nNo new analysis JSON was written.\n")
    print(json.dumps({"output": str(destination), "model": args.model, "backend": backend,
                      "observations": len(rows), "statistic": fit["statistic"],
                      "p_bootstrap": fit["p_bootstrap"],
                      "needs_numerical_review": warnings["needs_numerical_review"],
                      "interpretation": "Joint model compatibility under stated assumptions; no biological mechanism conclusion"}))


if __name__ == "__main__":
    main()
