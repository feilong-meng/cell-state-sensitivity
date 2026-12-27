#!/usr/bin/env python3
"""Reproduce GFL measurement-error equations and compare real-data fit criteria.

Reads existing local data only. This does not run the authors' MATLAB code,
fit their full branching-process covariance model, or compute HCC38 p-values.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gaussian_comparison import (  # noqa: E402
    GaussianSeries, fit_alternative, fit_null, physical_parameters,
)
from joint_inference import probability_jacobian  # noqa: E402

MODEL_ORDER = ("free_growth", "equal_growth_gamma1", "shared_bias_equal_growth_gamma4")
LABELS = ("Free growth", r"Equal growth, $\Gamma=1$", r"Equal growth, shared $\Gamma=4$")
COLORS = ("#0072B2", "#D55E00", "#009E73")
STYLES = ("-", "--", "-.")


def plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    return value


def source_info(path):
    return {"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def read_sw620_script(path):
    """Use literal author-script arrays, not alternate rounded source tables."""
    text = path.read_text()
    values = []
    for initial in (1, 2):
        match = re.search(r"data_frac\(" + str(initial) + r",1,:,1\)\s*=\s*\[([^\]]+)\]", text)
        if match is None:
            raise ValueError(f"Cannot find exact author array in {path}")
        values.append(np.fromstring(match.group(1), sep=","))
    if any(value.shape != (12,) for value in values):
        raise ValueError("Expected two author-script arrays with 12 time points")
    if not re.search(r"T\s*=\s*\[2:2:24\]", text):
        raise ValueError("Unexpected author-script time grid")
    if not re.search(r"alpha\s*=\s*\[1,0;0,1\]", text):
        raise ValueError("Unexpected author-script initial condition")
    return np.concatenate(values)


def fit_models(data, starts, seed):
    free = fit_alternative(data, starts=starts, seed=seed)
    equal = fit_null(data, free, gamma=1., starts=starts, seed=seed+1)
    biased = fit_null(data, free, gamma=4., starts=starts, seed=seed+2,
                      warm=np.r_[equal["parameters"], 0.])
    if min(equal["nll"], biased["nll"]) < free["nll"]-1e-6:
        raise ArithmeticError("Alternative failed numerical nesting; inspect module")
    if biased["nll"] > equal["nll"]+1e-6:
        raise ArithmeticError("Gamma-4 fit failed numerical nesting; inspect module")
    return dict(zip(MODEL_ORDER, (free, equal, biased)))


def describe_fit(data, fit, names):
    record = dict(fit)
    record["parameters_if_capture_ratio_is_one"] = physical_parameters(fit, data.time_scale)
    if "capture_ratio" in fit:
        parameters = physical_parameters(fit, data.time_scale)
        d = fit["capture_ratio"]
        record["equal_growth_parameters_at_fitted_capture_ratio"] = {
            "nu21_per_day": parameters["nu21"]/d,
            "nu12_per_day": parameters["nu12"]*d,
            "lambda2_minus_lambda1_per_day": np.zeros(data.conditions),
        }
    record["by_condition"] = [
        {"condition": name, "n_scalar_values": len(ix),
         "sse": fit["sse_by_condition"][e],
         "rmse": np.sqrt(fit["sse_by_condition"][e]/len(ix))}
        for e, (name, ix) in enumerate(zip(names, data.groups))
    ]
    record["gaussian_profile_score_without_constant"] = (
        2*fit["nll"]-len(data.value)*np.log(2*np.pi))
    return record


def information_criteria(fit, n, k):
    aic = 2*fit["nll"]+2*k
    bic = 2*fit["nll"]+k*np.log(n)
    omitted = n*np.log(2*np.pi)
    return {"number_estimated_parameters_including_sigma": k,
            "full_gaussian": {"AIC": aic, "BIC": bic},
            "author_convention": {"AIC": aic-omitted, "BIC": bic-omitted},
            "author_omitted_constant_n_log_2pi": omitted}


def save_figure(fig, directory, name):
    for extension in ("png", "pdf"):
        fig.savefig(directory / f"{name}.{extension}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_sw620(data, fits, directory):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9), sharex=True, sharey=True)
    time = np.linspace(0, data.time_scale, 241)
    for axis, initial in zip(axes, (1., 0.)):
        selected = data.initial == initial
        axis.scatter(data.time[selected], data.value[selected], s=27,
                     facecolors="white", edgecolors="#333333", zorder=4,
                     label="Author-script mean")
        for key, label, color, style in zip(MODEL_ORDER[:2], ("Model Ia", "Model IIa"), COLORS, STYLES):
            predicted = probability_jacobian(fits[key]["full_parameters"][0],
                                            np.full(time.shape, initial), time/data.time_scale)[0]
            axis.plot(time, predicted, color=color, linestyle=style, linewidth=1.8, label=label)
        axis.set(title=f"Pure initial CD133+ fraction = {initial:.0f}", xlabel="Time (days)",
                 ylim=(0, 1.03), xlim=(0, 24.4))
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("CD133+ fraction")
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    capture = fits[MODEL_ORDER[2]]["capture_ratio"]
    fig.suptitle("SW620: equation-based Python reproduction of GFL models", fontsize=12)
    fig.text(.5, .015, f"24 reported means, one condition, shared Gaussian variance. "
             f"Equal growth at d = {capture:.3f} exactly matches Model Ia.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .05, 1, .95))
    save_figure(fig, directory, "sw620_gfl_reproduction")


def plot_hcc38(data, rows, fits, names, directory):
    fig, axes = plt.subplots(2, 3, figsize=(11.4, 6.7))
    time = np.linspace(0, data.time_scale, 241)
    for e, (name, indices, axis) in enumerate(zip(names, data.groups, axes.flat)):
        source_orders = sorted(set(rows[i]["source_row_order"] for i in indices))
        initial_values = []
        for order, marker in zip(source_orders, ("o", "s", "^")):
            selected = np.array([i for i in indices if rows[i]["source_row_order"] == order])
            initial_values.append(data.initial[selected[0]])
            axis.scatter(data.time[selected], data.value[selected], s=22,
                         marker=marker, color="#666666", alpha=.7, zorder=4)
        for key, label, color, style in zip(MODEL_ORDER, LABELS, COLORS, STYLES):
            prediction = np.mean([
                probability_jacobian(fits[key]["full_parameters"][e],
                                     np.full(time.shape, initial), time/data.time_scale)[0]
                for initial in initial_values], axis=0)
            axis.plot(time, prediction, color=color, linestyle=style, linewidth=1.7, label=label)
        axis.set(title=name, xlabel="Time (days)", xlim=(0, 12.2), ylim=(0, .215))
        if e % 3 == 0:
            axis.set_ylabel("EpCAM− fraction within Venus+")
        axis.spines[["top", "right"]].set_visible(False)
    axis = axes.flat[-1]
    gaps = [2*(fits[key]["nll"]-fits[MODEL_ORDER[0]]["nll"]) for key in MODEL_ORDER]
    axis.barh(np.arange(3), gaps, color=COLORS, alpha=.85)
    axis.set_yticks(np.arange(3), ["Free", r"Equal, $\Gamma=1$", r"Equal, $\Gamma=4$"])
    for i, value in enumerate(gaps):
        axis.text(value+.5, i, f"{value:.2f}", va="center", fontsize=9)
    axis.set(xlim=(0, max(gaps)*1.2), xlabel="Profile score gap from free model",
             title="Descriptive compatibility cost")
    axis.invert_yaxis()
    axis.spines[["top", "right"]].set_visible(False)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(.5, .055), ncol=3, frameon=False, fontsize=9)
    fig.suptitle("HCC38: matched Gaussian fitting criterion across three models", fontsize=12)
    fig.text(.5, .018, "60 reported fractions; symbols preserve source-row order, not verified culture IDs. "
             "Curves average the three observed initial fractions.\n"
             "Descriptive only: no p-values. Two free fits hit the rate cap; "
             r"the shared $\Gamma=4$ fit reaches $d=1/4$.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .10, 1, .96))
    save_figure(fig, directory, "hcc38_gfl_matched_comparison")


def write_explanation(result, output_path):
    """Write a compact, public-facing numerical report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Real-data comparison", "", 
             "SW620: 24 reported means, two idealised pure initial states, one dynamical condition.",
             "Model Ia/IIa equations are reimplemented in Python; the upstream MATLAB is read for inputs only.",
             "", "HCC38: 60 post-baseline fractions, five treatments; descriptive profiled Gaussian fits.",
             "", "| Model | SSE | RMSE | Profiled criterion gap |", "|---|---:|---:|---:|"]
    for key, fit in result["hcc38"]["models"].items():
        lines.append(f"| {key} | {fit['sse']:.8g} | {fit['rmse']:.8g} | {fit['profile_score_gap_from_free']:.8g} |")
    lines += ["", "Full parameters, numerical boundary diagnostics and source hashes are in `real_data_comparison.json`.",
              "HCC38 source rows do not establish independent cultures or time-point independence; these fit gaps are descriptive, not p-values.", ""]
    output_path.write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--starts", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261222)
    args = parser.parse_args()
    if args.starts < 1 or args.seed < 0:
        parser.error("starts must be positive and seed nonnegative")
    directory = ROOT / "results/comparison"
    directory.mkdir(parents=True, exist_ok=True)
    paths = [ROOT / "data/reference/gfl2023" / f"Script_fractional_Model_{model}.m"
             for model in ("Ia", "IIa")]
    if not all(path.is_file() for path in paths):
        raise SystemExit("Missing upstream input scripts. Run: python scripts/fetch_reference_data.py --dataset gfl")
    values = read_sw620_script(paths[0])
    if not np.array_equal(values, read_sw620_script(paths[1])):
        raise ValueError("Author Ia and IIa script arrays differ")
    sw = GaussianSeries(np.zeros(24), np.tile(np.arange(2., 25., 2.), 2),
                        np.repeat([1., 0.], 12), values)
    sw_fits = fit_models(sw, args.starts, args.seed)
    sw_models = {key: describe_fit(sw, fit, ["SW620"]) for key, fit in sw_fits.items()}
    for key, k in zip(MODEL_ORDER[:2], (4, 3)):
        sw_models[key]["information_criteria"] = information_criteria(sw_fits[key], 24, k)
    reported = {"free_growth": {"nu21": .157, "nu12": .057, "delta": .084, "AIC": -119.4, "BIC": -114.7},
                "equal_growth_gamma1": {"nu21": .134, "nu12": .072, "delta": 0., "AIC": -119.8, "BIC": -116.3}}
    checks = {}
    for key, target in reported.items():
        p = sw_models[key]["parameters_if_capture_ratio_is_one"]
        observed = {"nu21": p["nu21"][0], "nu12": p["nu12"][0],
                    "delta": p["lambda2_minus_lambda1_under_d1"][0],
                    **sw_models[key]["information_criteria"]["author_convention"]}
        checks[key] = {field: {"published": value, "fitted": observed[field],
                              "matches_reported_rounding": round(float(observed[field]), 1 if field in ("AIC", "BIC") else 3) == value}
                       for field, value in target.items()}
    if not all(item["matches_reported_rounding"] for model in checks.values() for item in model.values()):
        raise ArithmeticError("SW620 published rounded estimates were not reproduced")
    max_prediction_difference = float(np.max(np.abs(sw_fits[MODEL_ORDER[0]]["prediction"]-
                                                    sw_fits[MODEL_ORDER[2]]["prediction"])))
    if max_prediction_difference > 1e-12:
        raise ArithmeticError("Expected exact single-condition Gamma-4 compatibility")
    hcc_path = ROOT / "data/processed/hcc38/hcc38_fig5e_postbaseline.csv"
    with hcc_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 60:
        raise ValueError("Expected the existing 60 HCC38 post-baseline fractions")
    names = list(dict.fromkeys(row["condition"] for row in rows))
    hcc = GaussianSeries(np.array([names.index(row["condition"]) for row in rows]),
                         np.array([float(row["time_days"]) for row in rows]),
                         np.array([float(row["observed_p0_M_within_Venus"]) for row in rows]),
                         np.array([float(row["fraction_M_within_Venus"]) for row in rows]))
    hcc_fits = fit_models(hcc, args.starts, args.seed)
    hcc_models = {key: describe_fit(hcc, fit, names) for key, fit in hcc_fits.items()}
    for key, fit in hcc_models.items():
        fit["profile_score_gap_from_free"] = 2*(fit["nll"]-hcc_fits[MODEL_ORDER[0]]["nll"])
    bound_conditions = [name for name, diagnostic in zip(names, hcc_fits[MODEL_ORDER[0]]["diagnostics"])
                        if any(diagnostic["active_bounds"])]
    result = {
        "implementation": "Equation-based Python reproduction of GFL 2023 measurement-error Model Ia/IIa, not execution of author MATLAB; shared-capture multi-condition extension is ours.",
        "configuration": {"starts": args.starts, "seed": args.seed,
                          "time_unit": "days", "internal_time_unit": "t/max(t)",
                          "variance_convention": "One profiled sigma per condition, shared across every initial fraction, source row and time within that condition",
                          "bounds": {"observed_off_diagonals_per_day": [1e-7, 5.],
                                     "observed_diagonal_difference_per_day": [-40., 40.]}},
        "sources": [source_info(path) for path in paths+[hcc_path, ROOT / "src/gaussian_comparison.py", ROOT / "src/joint_inference.py", ROOT / "src/cellstate_bias.py"]],
        "sw620": {"scope": "Conditional reproduction using 24 author-script means and pure initial states. Not new biological evidence or reconstructed experimental replicates.",
                  "condition_names": ["SW620"], "n_scalar_values": 24,
                  "time_days": sw.time, "initial_fraction": sw.initial, "values": sw.value,
                  "models": sw_models, "published_rounding_checks": checks,
                  "gamma4_exact_compatibility": {"max_prediction_difference": max_prediction_difference,
                                                 "profile_score_gap": 2*(sw_fits[MODEL_ORDER[2]]["nll"]-sw_fits[MODEL_ORDER[0]]["nll"])}},
        "hcc38": {"scope": "Descriptive Gaussian profile criterion only; no calibrated p-value, confidence interval or biological-mechanism determination.",
                  "condition_names": names, "n_scalar_values": len(rows),
                  "observation_population": "EpCAM-negative fraction within Venus-positive descendants",
                  "observations_in_input_order": rows, "models": hcc_models,
                  "compatibility_increment": {
                      "profile_score_reduction_gamma1_to_gamma4": 2*(hcc_fits[MODEL_ORDER[1]]["nll"]-hcc_fits[MODEL_ORDER[2]]["nll"]),
                      "sse_reduction_gamma1_to_gamma4": hcc_fits[MODEL_ORDER[1]]["sse"]-hcc_fits[MODEL_ORDER[2]]["sse"],
                      "note": "Criterion optimized is sum n_e log(SSE_e/n_e), not total SSE; per-condition SSE need not be monotone across jointly constrained fits."},
                  "warnings": {"unrestricted_fit_conditions_at_computational_bound": bound_conditions,
                               "gamma4_capture_at_hypothesis_boundary": bool(np.isclose(abs(hcc_fits[MODEL_ORDER[2]]["rho"]), np.log(4.))),
                               "source_rows_are_not_verified_culture_ids": True,
                               "time_and_condition_dependence_not_verified": True,
                               "initial_fraction_uncertainty_not_modelled": True,
                               "biological_rates_not_reliably_identified": True,
                               "no_event_denominator_inferred": True}},
    }
    result = plain(result)
    (directory / "real_data_comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    plot_sw620(sw, sw_fits, directory)
    plot_hcc38(hcc, rows, hcc_fits, names, directory)
    write_explanation(result, directory / "real_data_comparison.md")
    print(json.dumps({"sw620_rounding_checks_passed": True,
                      "sw620_gamma4_max_prediction_difference": max_prediction_difference,
                      "hcc38_fit_metrics": {key: {field: hcc_models[key][field] for field in ("sse", "rmse", "profile_score_gap_from_free")} for key in MODEL_ORDER},
                      "hcc38_warnings": result["hcc38"]["warnings"]}, indent=2))


if __name__ == "__main__":
    main()
