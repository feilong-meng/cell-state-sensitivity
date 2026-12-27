#!/usr/bin/env python3
"""Rebuild the strictly defined Fig5e dataset offline, without changing old data.

Source row numbers are retained as row identities, not asserted culture IDs.
Only the measured M fraction is exported: its E complement is not new data.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
from pathlib import Path
import statistics

from xlsx_values import DATA, read_xlsx


SOURCE = DATA / "raw/emt/Experimetal Data/Yamamoto et al. 2017/EMT2017-data.xlsx"
OUTPUT = DATA / "processed/hcc38"
BLOCKS = [
    (4, "control_IgG", "control_IgG"),
    (8, "anti_TGFbeta", "control_IgG"),
    (12, "DMSO", "DMSO"),
    (16, "LGK974", "DMSO"),
    (20, "AG490", "DMSO"),
]


def encode(rows: list[dict]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def tables() -> dict[str, list[dict]]:
    sheet = read_xlsx(SOURCE)["Fig5e"]
    assert [sheet[c + "3"] for c in "CDEFG"] == [0, 3, 6, 9, 12]
    observations, trajectories = [], []
    for start, condition, control in BLOCKS:
        for offset in range(3):
            row = start + offset
            values = [sheet[c + str(row)] / 100 for c in "CDEFG"]
            assert all(0 <= value <= 1 for value in values)
            meta = dict(
                dataset="HCC38_Yamamoto2017_Fig5e",
                initial_sort="EpCAM_positive_Venus_positive",
                background="ninefold_excess_unlabeled_EpCAM_negative",
                nominal_initial_labeled_fraction=0.1,
                condition=condition,
                matched_control=control,
                source_row_order=offset + 1,
                within_condition_series_id=f"Fig5e_{condition}_source_row_{row}",
                source_sheet="Fig5e",
                source_row=row,
            )
            trajectories.append(meta | {f"fraction_M_day_{day}": value
                for day, value in zip([0, 3, 6, 9, 12], values)})
            for column, day, value in zip("CDEFG", [0, 3, 6, 9, 12], values):
                observations.append(meta | dict(
                    time_days=day,
                    fraction_M_within_Venus=value,
                    observed_p0_M_within_Venus=values[0],
                    source_cell=f"{column}{row}",
                    is_baseline=int(day == 0),
                    baseline_value_group=f"Fig5e_identical_t0_source_row_order_{offset + 1}",
                    observation_population="Venus_positive_subpopulation",
                    event_count_N="",
                    temporal_sampling_design="not_reported_in_main_article",
                    cross_condition_row_pairing="not_verified",
                ))
    # Numeric identity across arms does not prove a physical pairing of cultures.
    for offset in range(3):
        assert len({o["fraction_M_within_Venus"] for o in observations
                    if o["source_row_order"] == offset + 1 and o["is_baseline"]}) == 1
    summaries = []
    for _, condition, control in BLOCKS:
        for day in [0, 3, 6, 9, 12]:
            values = [o["fraction_M_within_Venus"] for o in observations
                      if o["condition"] == condition and o["time_days"] == day]
            summaries.append(dict(dataset="HCC38_Yamamoto2017_Fig5e",
                condition=condition, matched_control=control, time_days=day,
                fraction_M_mean=statistics.mean(values),
                fraction_M_sample_sd=statistics.stdev(values), source_rows=3,
                notes="Descriptive summary; time and cross-arm dependence not identified"))
    assert len(observations) == 75 and len(trajectories) == 15 and len(summaries) == 25
    return {
        "hcc38_fig5e_observations.csv": observations,
        "hcc38_fig5e_postbaseline.csv": [o for o in observations if not o["is_baseline"]],
        "hcc38_fig5e_trajectories.csv": trajectories,
        "hcc38_fig5e_summary.csv": summaries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare saved bytes without writing")
    args = parser.parse_args()
    source_before = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    if source_before != "f3883c0329c75be98c2306f5e1e695170330fdadb90b629ed451471766a34bd2":
        raise ValueError("HCC38 workbook does not match the pinned source version")
    differences = []
    for name, rows in tables().items():
        content = encode(rows)
        target = OUTPUT / name
        identical = target.exists() and target.read_bytes() == content
        if not identical:
            differences.append(name)
        if not args.check:
            OUTPUT.mkdir(exist_ok=True)
            target.write_bytes(content)
        status = "identical" if identical else "DIFFERS" if args.check else "written"
        print(f"{name}: {len(rows)} rows, {status}, sha256={hashlib.sha256(content).hexdigest()}")
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == source_before
    print("All 75 Fig5e values extracted from the pinned workbook; source XLSX unchanged.")
    if args.check and differences:
        raise SystemExit("Differences: " + ", ".join(differences))


if __name__ == "__main__":
    main()
