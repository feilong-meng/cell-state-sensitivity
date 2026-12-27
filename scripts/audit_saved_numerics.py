"""Check the released numerical-audit records without refitting or writing files."""
from pathlib import Path
import csv
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(relative_path):
    return hashlib.sha256((ROOT / relative_path).read_bytes()).hexdigest()


def read_json(relative_path):
    return json.loads((ROOT / relative_path).read_text())


def read_csv(relative_path):
    with (ROOT / relative_path).open(newline='') as handle:
        return list(csv.DictReader(handle))


def main():
    expected = {'optimization_audit': ('audit_joint_optimization.py', 10),
                'drift_optimization_audit': ('audit_drift_optimization.py', 6),
                'bb_optimization_fixed_audit': ('audit_bb_optimization.py', 6)}
    reports = {}
    for name, (script, count) in expected.items():
        report = read_json(f'results/phase2/{name}.json')
        require(len(report['cases']) == count, f'{name}: case count differs')
        require(all(case['status'] == 'ok' for case in report['cases']),
                f'{name}: a saved case failed')
        require(report['summary']['completed_cases'] == count and
                report['summary']['failed_cases'] == 0, f'{name}: summary differs')
        require(report['summary']['rejection_classification_changes'] == 0,
                f'{name}: multistart rejection decisions changed')
        provenance = report['provenance']
        require(digest(f'scripts/{script}') == provenance['script_sha256'],
                f'{name}: audit script differs from the saved run')
        if 'protected_input_sha256' in provenance:
            for path, value in provenance['protected_input_sha256'].items():
                require(digest(path) == value, f'{name}: input differs: {path}')
        else:
            require(digest('src/joint_inference.py') == provenance['joint_inference_sha256'],
                    f'{name}: inference module differs')
            require(digest('results/phase2/main_replicates.csv') == provenance['source_csv_sha256'],
                    f'{name}: main records differ')
        reports[name] = report
    bb = reports['bb_optimization_fixed_audit']
    maximum = max(case['bootstrap_lr_max_abs_difference_identical_draws']
                  for case in bb['cases'])
    require(maximum < 2.8e-7, 'Matched-draw beta-binomial LR discrepancy exceeds the reported bound')

    old = read_csv('results/audits/bb_initial_replicates.csv')
    current = read_csv('results/phase2/bb_main_replicates.csv')
    key = lambda row: (row['scenario'], int(row['replicate']))
    indexed = {key(row): row for row in old}
    require(len(old) == len(current) == len(indexed) == 600, 'Expected 600 paired beta-binomial records')
    require(set(indexed) == {key(row) for row in current}, 'Beta-binomial case identities differ')
    changed_p = changed_decisions = 0
    for row in current:
        prior = indexed[key(row)]
        require(row['status'] == prior['status'] == 'ok', 'A beta-binomial record failed')
        require(row['seed'] == prior['seed'], 'Paired beta-binomial seeds differ')
        changed_p += float(row['p_bootstrap']) != float(prior['p_bootstrap'])
        changed_decisions += (float(row['p_bootstrap']) <= .05) != (float(prior['p_bootstrap']) <= .05)
    require(changed_decisions == 0, 'Beta-binomial rerun changed a rejection decision')
    for prefix, rows in [('results/audits/bb_initial', old), ('results/phase2/bb_main', current)]:
        summary = read_json(prefix+'_summary.json')
        for block in summary['summaries']:
            selected = [row for row in rows if row['scenario'] == block['scenario']]
            require(len(selected) == block['completed'] == 200, 'Beta-binomial summary size differs')
            require(sum(float(row['p_bootstrap']) <= .05 for row in selected) == block['rejections'],
                    'Beta-binomial summary rejection count differs')

    restart = read_json('results/phase2/bb_concentration_restart_audit.json')
    fixture = read_json('tests/data/bb_high_kappa_start_cases.json')
    require(digest('src/overdispersed_inference.py') == restart['repaired_source_sha256'],
            'Current beta-binomial module differs from the repaired audit version')
    require(len(restart['cases']) == len(fixture['cases']) == 2, 'Expected two concentration regression cases')
    for recorded, regression in zip(restart['cases'], fixture['cases']):
        require(recorded['successes'] == regression['successes'], 'Concentration regression counts differ')

    starts = read_json('results/audits/hcc38_bound_starting_fits.json')
    require(digest(starts['observations']) == starts['observations_sha256'], 'HCC38 audit input differs')
    records = read_json('results/phase2/hcc38_bound_sensitivity.json')['records']
    conditions = {row['condition'] for row in starts['individual_conditions']}
    require(len(conditions) == 5 and len(records) == 15, 'Expected five HCC38 conditions and three rate caps')
    require({(row['condition'], row['offdiagonal_rate_cap_per_day']) for row in records} ==
            {(condition, cap) for condition in conditions for cap in (1., 5., 25.)},
            'HCC38 bound-sensitivity design differs')
    require(all(row['optimizer_success'] and all(math.isfinite(row[key]) for key in
                ('rmse', 'sse', 'gamma_star', 'b_per_day', 'c_per_day', 'a_per_day'))
                for row in records), 'HCC38 numerical record is invalid')
    print(json.dumps({
        'status': 'saved_numerical_audits_verified',
        'multistart_cases': 22,
        'beta_binomial_matched_draw_maximum_lr_difference': maximum,
        'beta_binomial_paired_reruns': 600,
        'beta_binomial_p_values_changed': changed_p,
        'beta_binomial_rejection_decisions_changed': changed_decisions,
        'concentration_regression_cases': 2,
        'hcc38_bound_sensitivity_records': 15,
        'verification': 'Saved records, source hashes and arithmetic; no optimisation was rerun.',
    }, indent=2))


if __name__ == '__main__':
    main()
