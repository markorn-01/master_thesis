"""Report ALL saved online/offline pilot differences without rerunning hydro.

The original strict policy is retained: histograms and discrete fields exact;
other floating fields rtol=1e-6, atol=1e-8, with matching NaN/Inf patterns.
This is saved-product readback, not a full-state comparison or a tolerance fix.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def array_difference(actual, reference, *, exact=False):
    a, b = np.asarray(actual), np.asarray(reference)
    result = dict(shape_actual=list(a.shape), shape_reference=list(b.shape),
                  dtype_actual=str(a.dtype), dtype_reference=str(b.dtype), policy='exact' if exact else 'rtol=1e-6, atol=1e-8')
    if a.shape != b.shape or a.dtype.kind != b.dtype.kind:
        return dict(result, passed=False, reason='shape_or_dtype_kind_mismatch')
    floating = a.dtype.kind in 'fc'
    equal = np.array_equal(a, b, equal_nan=True) if floating else np.array_equal(a, b)
    result['exact'] = bool(equal)
    if not floating:
        bad = a != b
        return dict(result, passed=bool(equal), mismatched_elements=int(bad.sum()), elements=int(a.size))
    finite = np.isfinite(a) & np.isfinite(b)
    special_equal = (np.isnan(a) & np.isnan(b)) | ((a == b) & ~finite)
    pattern_match = bool(np.all(finite | special_equal))
    dtype = np.complex128 if a.dtype.kind == 'c' else np.float64
    aa, bb = a[finite].astype(dtype), b[finite].astype(dtype)
    error, scale = np.abs(aa-bb), np.abs(bb)
    bound = 1e-8+1e-6*scale
    nz = scale > 0
    finite_bad = error != 0 if exact else error > bound
    count = int(finite_bad.sum())+int((~finite & ~special_equal).sum())
    return dict(result, passed=bool(count == 0), finite_pattern_matches=pattern_match,
        elements=int(a.size), mismatched_elements=count,
        max_absolute_difference=float(error.max(initial=0)),
        max_relative_difference_nonzero_reference=float((error[nz]/scale[nz]).max(initial=0)),
        max_strict_tolerance_ratio=float((error/bound).max(initial=0)),
        max_absolute_difference_zero_reference=float(error[~nz].max(initial=0)))


def compare_saved(root, actual_side='online', reference_side='offline_reference'):
    root = Path(root)
    results, problems, fingerprints = [], [], {}
    metadata = json.loads((root/'metadata.json').read_text()) if (root/'metadata.json').exists() else {}
    expected_events = len(metadata.get('requested_times', []))

    def remember(path):
        fingerprints[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()

    for name in ('metadata.json', 'equivalence.json', 'checks.json'):
        path = root/name
        if path.exists(): remember(path)
    for prefix in ('surfaces', 'histograms', 'slice'):
        files = [set(p.name for p in (root/side).glob(prefix+'_*.npz'))
                 for side in (actual_side, reference_side)]
        if not files[0] or files[0] != files[1]:
            problems.append(dict(product=prefix, reason='missing_or_different_event_files',
                                 online=sorted(files[0]), offline=sorted(files[1])))
        if expected_events:
            expected = {f'{prefix}_{i:04d}.npz' for i in range(expected_events)}
            if files[0] != expected or files[1] != expected:
                problems.append(dict(product=prefix, reason='event_files_do_not_match_requested_schedule'))
        for name in sorted(files[0] & files[1]):
            paths = [root/side/name for side in (actual_side, reference_side)]
            for path in paths: remember(path)
            with np.load(paths[0]) as a, np.load(paths[1]) as b:
                if set(a.files) != set(b.files):
                    problems.append(dict(product=name, reason='different_array_keys'))
                for key in sorted(set(a.files) & set(b.files)):
                    item = array_difference(a[key], b[key], exact=prefix == 'histograms' or a[key].dtype.kind not in 'fc')
                    results.append(dict(product=name, field=key, category=prefix, **item))
    for name in ('history.csv', 'flow_history.csv'):
        tables = []
        for side in (actual_side, reference_side):
            path = root/side/name
            if not path.exists():
                problems.append(dict(product=str(path), reason='missing_table'))
                break
            remember(path)
            with path.open(newline='') as stream: tables.append(list(csv.DictReader(stream)))
        if len(tables) != 2: continue
        a, b = tables
        if expected_events and (len(a) != expected_events or len(b) != expected_events):
            problems.append(dict(product=name, reason='table_does_not_match_requested_event_count'))
        if not a or len(a) != len(b) or a[0].keys() != b[0].keys():
            problems.append(dict(product=name, reason='different_table_shape_or_headers'))
            continue
        for key in a[0]:
            x, y = [np.asarray([float(row[key]) for row in table]) for table in tables]
            results.append(dict(product=name, field=key, category=name,
                                **array_difference(x, y)))
    failures = [r for r in results if not r['passed']]
    discrete = [r for r in failures if r['category']=='histograms' or r.get('dtype_actual', '').startswith(('int','uint','bool','str','<U'))]
    saved_equivalence = json.loads((root/'equivalence.json').read_text()) if (root/'equivalence.json').exists() else {}
    summary = dict(saved_products_pass_strict_policy=bool(results and not problems and not failures),
        original_run_status=metadata.get('status'), compared_fields=len(results),
        structural_problems=len(problems), failed_fields=len(failures),
        histogram_and_discrete_fields_match=bool(results and not problems and not discrete),
        final_state_comparison_available='final_gas_state_matches' in saved_equivalence,
        full_state_agreement_established=saved_equivalence.get('final_gas_state_matches', False),
        physics_or_tolerances_changed=False)
    return dict(summary=summary, actual_side=actual_side, reference_side=reference_side,
                structural_problems=problems, failed_comparisons=failures,
                comparisons=results, input_sha256=fingerprints,
                scope='All available saved products; no hydro rerun, no tolerance relaxation, no independent full-state check.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    report = compare_saved(args.root)
    path = args.root/'comparison_audit.json'
    path.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(**report['summary'], failures=[dict(product=r['product'], field=r['field'],
          mismatched_elements=r.get('mismatched_elements'), max_absolute_difference=r.get('max_absolute_difference'),
          max_strict_tolerance_ratio=r.get('max_strict_tolerance_ratio')) for r in report['failed_comparisons']]), indent=2))
    print('Full report:',path)


if __name__ == '__main__':
    main()
