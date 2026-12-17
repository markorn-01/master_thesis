"""Separate gas evolution, identical-input analysis and repeatability checks.

All comparisons retain the original tolerances. Diagnostic state files are
validation-only and must not be included in online storage/runtime claims.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.turbulence.audit_pilot_comparison import array_difference, compare_saved


def compact_verification(root, online_final, stored_final):
    """Check all saved products and the final state, without new host recording.

    Intermediate complete online states are unavailable in compact mode. Never
    infer full-trajectory equality from final-state equality or saved slices.
    """
    root = Path(root)
    products = compare_saved(root)
    for key in ('original_run_status','final_state_comparison_available','full_state_agreement_established'):
        products['summary'].pop(key,None)
    final = state_difference(online_final, stored_final,
                            ['density','velocity_x','velocity_y','velocity_z','pressure'])
    rows = products['comparisons']
    def category_passes(category):
        selected = [r for r in rows if r['category']==category]
        return bool(selected and not products['structural_problems'] and all(r['passed'] for r in selected))
    summary = dict(passed=bool(products['summary']['saved_products_pass_strict_policy'] and final['passed']),
        compared_fields=len(rows), saved_products_match=products['summary']['saved_products_pass_strict_policy'],
        histogram_counts_exact=category_passes('histograms'),
        surface_catalogs_match=category_passes('surfaces'),
        background_slices_match=category_passes('slice'),
        flow_histories_match=category_passes('flow_history.csv'),
        scalar_histories_match=category_passes('history.csv'),
        final_gas_state_matches=final['passed'], final_gas_state_exact=final['exact'],
        final_full_state_comparison_completed=True, intermediate_full_state_comparison_completed=False,
        physics_or_tolerances_changed=False, rtol=1e-6, atol=1e-8,
        scope='Compact output and final full-state comparison; intermediate online full states are not captured.')
    (root/'verification_detailed.json').write_text(json.dumps(dict(summary=summary,
        saved_products=products,final_states=final),indent=2,allow_nan=False)+'\n')
    return summary


def state_difference(actual, reference, variables):
    """Compare complete physical gas states, component by component."""
    a, b = np.asarray(actual), np.asarray(reference)
    if a.shape != b.shape or a.ndim != 4 or a.shape[0] != len(variables):
        return dict(passed=False, exact=False, reason='invalid_or_different_full_state_shapes')
    fields = {name: array_difference(a[i], b[i]) for i, name in enumerate(variables)}
    finite = bool(np.isfinite(a).all() and np.isfinite(b).all())
    return dict(passed=finite and all(x['passed'] for x in fields.values()),
        exact=bool(np.array_equal(a, b)), finite=finite, fields=fields,
        actual_sha256=hashlib.sha256(a.tobytes(order='C')).hexdigest(),
        reference_sha256=hashlib.sha256(b.tobytes(order='C')).hexdigest())


def state_sequence(actual, reference, actual_times, reference_times, variables):
    if len(actual) != len(reference) or len(actual) != len(actual_times) or len(reference) != len(reference_times) or not len(actual):
        return dict(passed=False, exact=False, reason='different_or_empty_state_sequences')
    timing = array_difference(np.asarray(actual_times), np.asarray(reference_times))
    rows = [dict(event=i, time=float(actual_times[i]), **state_difference(a, b, variables))
            for i, (a, b) in enumerate(zip(actual, reference))]
    return dict(passed=timing['passed'] and all(x['passed'] for x in rows),
        exact=timing['exact'] and all(x['exact'] for x in rows), timing=timing, events=rows)


def diagnose(evolution, same_state, repeated_solver, repeated_analyzer, independent=None):
    """Name observed differences without attributing them to a physics bug."""
    findings = []
    if not repeated_solver['exact']:
        findings.append('stored_solver_not_bitwise_repeatable')
    if not repeated_analyzer['exact']:
        findings.append('standalone_analyzer_not_bitwise_repeatable')
    if not evolution['passed']:
        findings.append('online_and_stored_evolving_states_exceed_strict_tolerance')
    if not same_state['summary']['saved_products_pass_strict_policy']:
        findings.append('in_loop_and_standalone_analysis_of_identical_states_exceed_strict_tolerance')
    if independent is not None and not independent['summary']['saved_products_pass_strict_policy']:
        findings.append('independent_workflow_products_exceed_strict_tolerance')
    if not findings:
        findings.append('evolution_and_identical_input_analysis_pass_strict_checks')
    return findings


def full_verification(root, online, offline, replay, replay_repeat, stored, stored_repeat,
                      online_final, variables):
    root = Path(root)
    on_times = [r['time'] for r in online.flow]
    off_times = [r['time'] for r in offline.flow]
    repeats = np.asarray(stored_repeat.states)
    repeated_times = np.asarray(stored_repeat.time_points)
    evolution = state_sequence(online.states, offline.states, on_times, off_times, variables)
    solver_repeat = state_sequence(offline.states, repeats, off_times, repeated_times, variables)
    solver_repeat['iteration_counts'] = [int(stored.num_iterations), int(stored_repeat.num_iterations)]
    solver_repeat['iteration_counts_exact'] = bool(stored.num_iterations == stored_repeat.num_iterations)
    solver_repeat['passed'] &= solver_repeat['iteration_counts_exact']
    solver_repeat['exact'] &= solver_repeat['iteration_counts_exact']
    sequence_final = dict(
        online=state_difference(online_final, online.states[-1], variables),
        stored=state_difference(stored.final_state, offline.states[-1], variables),
        stored_repeat=state_difference(stored_repeat.final_state, repeats[-1], variables))
    final = state_difference(online_final, stored.final_state, variables)
    products = {}
    for label, actual, reference in (
        ('independent_workflows','online','offline_reference'),
        ('identical_online_states','online','same_state_reference'),
        ('standalone_analyzer_repeat','same_state_reference','same_state_repeat')):
        report = compare_saved(root, actual, reference)
        # The report above compares saved products. Full-state checks are
        # supplied separately below, never inferred from a prior JSON file.
        for key in ('original_run_status','final_state_comparison_available','full_state_agreement_established'):
            report['summary'].pop(key, None)
        report['exact'] = bool(not report['structural_problems'] and report['comparisons']
                               and all(x.get('exact', False) for x in report['comparisons']))
        products[label] = report
    repeat_analyzer = products['standalone_analyzer_repeat']
    expected_inputs = [hashlib.sha256(np.asarray(a).tobytes(order='C')).hexdigest() for a in online.states]
    lineage_valid = replay.input_hashes == expected_inputs and replay_repeat.input_hashes == expected_inputs
    lineage = dict(replay_input_states_bitwise_equal_to_online=lineage_valid,
                   standalone_replay_repeated_on_same_arrays=lineage_valid,
                   online_state_sha256=expected_inputs,
                   replay_input_sha256=replay.input_hashes, repeated_replay_input_sha256=replay_repeat.input_hashes)
    snapshots = root/'validation_states/stored_repeat'
    snapshots.mkdir(parents=True, exist_ok=False)
    for i, (time, physical) in enumerate(zip(repeated_times, repeats)):
        np.savez_compressed(snapshots/f'state_{i:04d}.npz', time=time, state=physical)
    passed = bool(lineage_valid and evolution['passed'] and final['passed'] and solver_repeat['exact']
        and all(x['exact'] for x in sequence_final.values()) and repeat_analyzer['exact']
        and all(x['summary']['saved_products_pass_strict_policy'] for x in products.values()))
    summary = dict(passed=passed, events=len(on_times),
        full_state_comparison_completed=True, evolving_states_match=evolution['passed'],
        final_gas_state_matches=final['passed'], final_gas_state_exact=final['exact'],
        identical_input_analysis_matches=products['identical_online_states']['summary']['saved_products_pass_strict_policy'],
        independent_workflow_products_match=products['independent_workflows']['summary']['saved_products_pass_strict_policy'],
        repeated_stored_solver_exact=solver_repeat['exact'], repeated_standalone_analyzer_exact=repeat_analyzer['exact'],
        replay_input_states_bitwise_equal_to_online=lineage_valid, physics_or_tolerances_changed=False,
        rtol=1e-6, atol=1e-8,
        findings=(diagnose(evolution, products['identical_online_states'], solver_repeat, repeat_analyzer,
                           products['independent_workflows'])
                  if lineage_valid else ['identical_input_check_invalid_replay_inputs_differ']))
    report = dict(summary=summary, input_lineage=lineage, evolving_states=evolution, final_states=final,
        captured_final_states=sequence_final, stored_solver_repeat=solver_repeat, product_comparisons=products,
        scope='Explicit small verification run with full-state capture; no acceptance tolerance relaxation.')
    (root/'verification_detailed.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    hashes = {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
              for p in (root/'validation_states').rglob('*.npz')}
    (root/'validation_states/manifest.json').write_text(json.dumps(dict(
        validation_only=True, events_per_workflow=len(on_times), variables=variables,
        files_sha256=hashes), indent=2)+'\n')
    return summary
