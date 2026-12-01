"""Protect experiment fairness and reject incomplete benchmark evidence."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from experiments.turbulence.benchmark_tracking import (
    argument_parser, check_consistency, check_delta, check_product_events,
    experiment_plan, gpu_query_command, summarize, worker_command)


def results():
    args = argument_parser().parse_args(['--output-dir', 'unused'])
    data = {}
    for mode, seconds in (('diagnostics', 2.), ('tracked', 3.)):
        trial = dict(total_workflow_seconds=seconds, construction_seconds=.1,
            integration_seconds=seconds-.3, finalization_seconds=.2,
            final_state_sha256='same-gas', driving_state_sha256=[{'key':'same-key'}],
            segment_iterations=[3]*80, iterations=240, actual_times=[i/160 for i in range(81)],
            events=81, final_time=.5, primary_output_bytes=100,
            tracking_output_bytes=20 if mode == 'tracked' else 0,
            output_payload_bytes=120 if mode == 'tracked' else 100)
        data[mode] = dict(mode=mode, source={'commit':'test', 'sha256':{}}, plan=experiment_plan(args),
            hostname='test-host', backend='gpu', device_kinds=['test-gpu'], cuda_visible_devices='5',
            preallocate='false', python='test', jax='test', numpy='test', requested_times=trial['actual_times'],
            num_analysis=81, t_end=.5, compile_seconds=100, process_wall_seconds=200,
            sampled_peak_gpu_process_mib=None, worker_peak_host_rss_bytes=1000,
            warmup=dict(trial, total_workflow_seconds=999., integration_seconds=998.7),
            trials=[deepcopy(trial) for _ in range(3)])
    return data


class TurbulenceTrackingBenchmarkTests(unittest.TestCase):
    def test_summary_excludes_compilation_and_warmup_and_keeps_added_bytes(self):
        data = results(); check_consistency(data)
        rows = summarize(data)
        self.assertEqual(rows[1]['median_workflow_seconds'], 3.)
        self.assertEqual(rows[1]['added_seconds_vs_diagnostics'], 1.)
        self.assertEqual(rows[1]['overhead_vs_diagnostics_percent'], 50.)
        self.assertEqual(rows[1]['median_tracking_output_bytes'], 20)
        self.assertEqual(rows[1]['compile_seconds'], 100)
        self.assertIsNone(rows[1]['sampled_peak_gpu_process_mib'])

    def test_even_a_warmup_gas_or_driver_difference_rejects_the_comparison(self):
        for key in ('final_state_sha256', 'driving_state_sha256', 'segment_iterations', 'actual_times'):
            data = results(); data['tracked']['warmup'][key] = 'changed'
            with self.assertRaisesRegex(AssertionError, 'Warmup/trial'):
                check_consistency(data)

    def test_settings_hardware_and_source_changes_are_rejected(self):
        for key, value in (('device_kinds', ['different']), ('source', {'commit':'different'}),
                           ('plan', {'pressure':.05}), ('requested_times', [0., .5])):
            data = results(); data['tracked'][key] = value
            with self.assertRaisesRegex(AssertionError, 'settings, hardware'):
                check_consistency(data)

    def test_missing_repetitions_events_or_incorrect_time_accounting_is_rejected(self):
        data = results(); data['tracked']['trials'].pop()
        with self.assertRaisesRegex(AssertionError, 'repetition'):
            check_consistency(data)
        data = results(); data['tracked']['trials'][0]['events'] = 80
        with self.assertRaisesRegex(AssertionError, 'Missing events'):
            check_consistency(data)
        data = results(); data['tracked']['trials'][0]['integration_seconds'] = 10.
        with self.assertRaisesRegex(AssertionError, 'components'):
            check_consistency(data)

    def test_child_command_preserves_the_physical_setup_and_gpu_requirement(self):
        args = argument_parser().parse_args(['--output-dir', 'unused', '--require-gpu',
            '--pressure', '.7', '--cfl', '.3', '--seed', '7'])
        command = worker_command(args, 'tracked', Path('/tmp/test-worker'))
        for flag, value in (('--pressure', '0.7'), ('--cfl', '0.3'), ('--seed', '7'),
                            ('--num-analysis', '81'), ('--mode', 'tracked')):
            self.assertEqual(command[command.index(flag)+1], value)
        self.assertIn('--require-gpu', command)

    def test_gpu_memory_query_targets_only_the_selected_physical_board(self):
        self.assertEqual(gpu_query_command('nvidia-smi', '5')[-2:], ['-i', '5'])
        self.assertNotIn('-i', gpu_query_command('nvidia-smi', None))

    def test_replay_roundoff_does_not_permit_changing_a_tracking_decision(self):
        before = dict(nodes=[{'segment_id':1}], adjacent_records=[{'score':1.}])
        after = deepcopy(before); after['adjacent_records'][0]['score'] += 1e-15
        self.assertLess(check_delta(after, before), 1e-12)
        after['nodes'][0]['segment_id'] = 2
        with self.assertRaisesRegex(AssertionError, 'decisions'):
            check_delta(after, before)

    def test_even_equally_missing_event_files_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            for prefix in ('surfaces', 'histograms', 'slice'):
                for index in range(3):
                    (path/f'{prefix}_{index:04d}.npz').write_bytes(b'test-presence-only')
            for name in ('history.csv', 'flow_history.csv'):
                (path/name).write_text('time\n0.0\n0.1\n0.2\n')
            check_product_events(path, [0., .1, .2])
            (path/'histograms_0001.npz').unlink()
            with self.assertRaisesRegex(AssertionError, 'missing or extra'):
                check_product_events(path, [0., .1, .2])


if __name__ == '__main__':
    unittest.main()
