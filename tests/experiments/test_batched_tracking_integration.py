"""Protect explicit backend selection, live input and cross-backend verification."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from experiments.turbulence.benchmark_tracking import (
    argument_parser as benchmark_parser, check_consistency, compare_tracking,
    experiment_plan, selected_modes, summarize, worker_command)
from experiments.turbulence.run_tracked_pilot import argument_parser, attach_tracker, run
from experiments.turbulence.streaming_history import PeriodicStreamingShockHistory
from experiments.turbulence.tracking_products import PeriodicTrackingProducts, verify_saved_replay
from experiments.wind_bubble.run_two_bubbles import CollisionWriter
from tests.experiments.test_periodic_tracking_runner import periodic_fields, plane_catalog
from tests.experiments.test_turbulence_tracking_benchmark import results


class BatchedTrackingIntegrationTests(unittest.TestCase):
    def test_reference_remains_default_and_fast_option_cannot_silently_run_untracked(self):
        self.assertEqual(argument_parser().parse_args([]).support_backend,'reference')
        args=argument_parser().parse_args(['--support-backend','batched'])
        with patch('experiments.turbulence.run_tracked_pilot.untracked_run') as old:
            with self.assertRaisesRegex(ValueError,'requires --track-shocks'):run(args)
            old.assert_not_called()
        with self.assertRaises(ValueError):PeriodicStreamingShockHistory(support_backend='unknown')

    def test_both_live_backends_use_current_catalog_without_disk_readback(self):
        centers,fields=periodic_fields()
        with tempfile.TemporaryDirectory() as temporary:
            directories=[]
            for backend in ('reference','batched'):
                primary=CollisionWriter(Path(temporary)/backend,centers,1/16,sources=(),periodic_box=(1,1,1))
                attach_tracker(SimpleNamespace(primary=primary),support_backend=backend)
                self.assertEqual(primary.tracking.tracker.support_backend,backend)
                with patch('numpy.load',side_effect=AssertionError('live path must not load a catalog')):
                    primary.receive(0.,*fields);primary.receive(.01,*fields)
                primary.close();directories.append(primary.directory/'tracking')
                meta=json.loads((directories[-1]/'metadata.json').read_text())
                self.assertEqual(meta['support_backend'],backend)
                self.assertFalse(meta['input_catalogs_read_from_disk'])
            self.assertEqual(compare_tracking(directories[0],directories[1],2),0.)

    def test_batched_online_verification_replays_reference_not_batched(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);(root/'online').mkdir();(root/'offline_reference').mkdir()
            writer=PeriodicTrackingProducts(root/'online/tracking',support_backend='batched')
            for i in range(3):
                current=plane_catalog(i);writer.receive(current)
                for side in ('online','offline_reference'):
                    np.savez_compressed(root/side/f'surfaces_{i:04d}.npz',**current)
            writer.close();result=verify_saved_replay(root)
            self.assertTrue(result['passed'])
            self.assertEqual(result['online_support_backend'],'batched')
            self.assertEqual(result['replay_support_backend'],'reference')
            self.assertTrue(result['tracking_full_records_exact'])

    def three_modes(self):
        data=results()
        args=benchmark_parser().parse_args(['--output-dir','unused','--compare-batched-support'])
        for result in data.values():result['plan']=experiment_plan(args)
        data['batched']=deepcopy(data['tracked'])
        data['batched'].update(mode='batched',tracking_support_backend='batched')
        return data

    def test_three_fresh_workers_are_explicit_and_flag_is_forwarded_to_children(self):
        args=benchmark_parser().parse_args(['--output-dir','unused'])
        self.assertEqual(selected_modes(args),('diagnostics','tracked'))
        args.compare_batched_support=True
        self.assertEqual(selected_modes(args),('diagnostics','tracked','batched'))
        self.assertIn('--compare-batched-support',worker_command(args,'batched',Path('/tmp/worker')))
        data=self.three_modes();check_consistency(data)
        self.assertEqual([r['mode'] for r in summarize(data)],['diagnostics','tracked','batched'])

    def test_missing_or_misidentified_candidate_worker_is_rejected(self):
        data=self.three_modes();del data['batched']
        with self.assertRaisesRegex(AssertionError,'every declared'):check_consistency(data)
        data=self.three_modes();data['batched']['tracking_support_backend']='reference'
        with self.assertRaisesRegex(AssertionError,'support backend'):check_consistency(data)

    def test_candidate_cannot_change_gas_driving_or_iteration_fingerprints(self):
        for key in ('final_state_sha256','driving_state_sha256','segment_iterations'):
            data=self.three_modes();data['batched']['trials'][0][key]='changed'
            with self.assertRaisesRegex(AssertionError,'Warmup/trial'):check_consistency(data)


if __name__=='__main__':unittest.main()
