"""Check the completed comparison tables, pairing and source provenance."""
from pathlib import Path
import json, hashlib, math, datetime
import numpy as np
ROOT = Path(__file__).resolve().parents[1]


def main():
    out = ROOT/'results/comparison'
    records = json.loads((out/'main_replicates.json').read_text())
    summary = json.loads((out/'main_summary.json').read_text())
    assert len({tuple(r['data_seed_entropy']) for r in records}) == len(records)
    for name, digest in summary['design']['source_sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest
    for block in summary['summaries']:
        rows = [r for r in records if r['scenario'] == block['scenario'] and r['status'] == 'ok']
        assert len(rows) == block['completed']
        assert len({r['replicate'] for r in rows}) == len(rows)
        for name, expected in block['methods'].items():
            assert sum(r[name]['p'] <= .05 for r in rows) == expected['rejections']
            for r in rows:
                assert len(r['observations']) == 40
                assert 0 <= r[name]['p'] <= 1 and math.isfinite(r[name]['lr']) and r[name]['lr'] >= 0
                if 'bootstrap' in name:
                    assert r[name]['p'] == (r[name]['exceedances']+1)/(r[name]['resamples']+1)
    successful = [r for r in records if r['status'] == 'ok']
    max_alt_difference = max(r['alternative_nll_difference_between_methods'] for r in successful)
    # Common alternative fit must agree between methods before attributing LR differences to constraints.
    assert max_alt_difference < 1e-5
    paths = list((out).glob('*'))+list((ROOT/'data/reference/gfl2023').rglob('*'))
    paths += [ROOT/'src/gaussian_comparison.py', ROOT/'tests/test_gaussian_comparison.py']
    paths += list((ROOT/'scripts').glob('*gfl*'))

    result = {'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'status': 'saved_results_and_source_versions_verified',
              'datasets': len(records), 'completed': len(successful),
              'failures': len(records)-len(successful),
              'maximum_alternative_nll_difference_between_methods': max_alt_difference,
              'outside_unit_interval_observed': sum(r['observations_outside_unit_interval'] for r in records),
              'test_run': 'Not executed by this command; run python -m pytest -q separately',
              'checks': ['scenario sizes and rejection counts', 'unique seed entropy per observed dataset',
                         'same saved observations used by all methods', 'bootstrap exceedance arithmetic',
                         'same alternative optimum to numerical tolerance', 'frozen benchmark source hashes'],
              'not_claimed': ['original MATLAB execution', 'global optimization proof',
                              'real-data independence or biological truth', 'finite-sample error guarantee'],
              'sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in sorted(set(paths)) if p.is_file() and p.name != 'verification.json'}}
    (out/'verification.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'sha256'}, indent=2))


if __name__ == '__main__':
    main()
