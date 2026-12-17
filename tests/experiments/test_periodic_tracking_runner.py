"""Verify live catalog-hook wiring, terminal failure flags and replay products."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from experiments.turbulence.run_tracked_pilot import argument_parser,attach_tracker,run,validate_tracking_mode
from experiments.turbulence.tracking_products import PeriodicTrackingProducts,load_delta,verify_saved_replay
from experiments.wind_bubble.run_two_bubbles import CollisionWriter
from tests.experiments.test_periodic_streaming_history import catalog


def plane_catalog(event):
    return catalog(event,[[.4+event*.002,y,z] for y in (.2,.205,.21,.215,.22) for z in (.4,.405,.41,.415)])


def periodic_fields():
    n=16;shape=(n,)*3
    centers=np.stack(np.meshgrid(*([(np.arange(n)+.5)/n]*3),indexing='ij'),axis=-1)
    mask=np.zeros(shape,bool);mask[7,4:8,3:8]=True
    zero=np.zeros(shape);one=np.ones(shape);normals=np.zeros((3,*shape));normals[0]=1
    coordinates=np.stack(np.meshgrid(*([np.arange(n)+16]*3),indexing='ij')).astype(float)
    direction=np.array([1.,0,0])[:,None,None,None]
    fields=(mask,zero,normals,2*one,one,2*one,one,one.astype(bool),one,one,
            coordinates,coordinates+direction,coordinates-direction,np.ones((n,n)),np.ones((n,n)))
    return centers,fields


class PeriodicTrackingRunnerTests(unittest.TestCase):
    def test_flag_is_opt_in_and_default_delegates_to_accepted_runner(self):
        args=argument_parser().parse_args([])
        self.assertFalse(args.track_shocks)
        with patch('experiments.turbulence.run_tracked_pilot.untracked_run',return_value='accepted runner') as old:
            self.assertEqual(run(args),'accepted runner');old.assert_called_once_with(args)
        for flags in (['--track-shocks'],['--periodic-analysis','--track-shocks','--num-cells','8'],
                      ['--periodic-analysis','--track-shocks','--audit-verification'],
                      ['--periodic-analysis','--track-shocks','--trace-evolution'],
                      ['--periodic-analysis','--track-shocks','--hydro-driving-barrier']):
            with self.assertRaises(ValueError):validate_tracking_mode(argument_parser().parse_args(flags))

    def test_actual_catalog_writer_hook_tracks_without_reading_source_files(self):
        centers,fields=periodic_fields()
        with tempfile.TemporaryDirectory() as directory:
            primary=CollisionWriter(Path(directory)/'online',centers,1/16,sources=(),periodic_box=(1,1,1))
            writer=SimpleNamespace(primary=primary);attach_tracker(writer)
            with patch('numpy.load',side_effect=AssertionError('live path must not read catalog files')):
                primary.receive(0.,*fields);primary.receive(.01,*fields)
            self.assertEqual(primary.tracking.events,2)
            primary.close()
            metadata=json.loads((primary.directory/'tracking/metadata.json').read_text())
            self.assertEqual(metadata['status'],'complete')
            self.assertFalse(metadata['input_catalogs_read_from_disk'])
            first=load_delta(primary.directory/'tracking',0);second=load_delta(primary.directory/'tracking',1)
            self.assertEqual(first['group_statistics'][0]['surface_samples'],20)
            self.assertTrue(second['nodes'][0]['inherited'])

    def test_attachment_rejects_nonperiodic_or_already_occupied_hook(self):
        for primary in (SimpleNamespace(periodic_box=None,tracking=None),
                        SimpleNamespace(periodic_box=(1,1,1),tracking=object())):
            with self.assertRaises(ValueError):attach_tracker(SimpleNamespace(primary=primary))

    def test_failed_or_aborted_writer_is_never_marked_complete_and_releases_tracker(self):
        with tempfile.TemporaryDirectory() as directory:
            writer=PeriodicTrackingProducts(Path(directory)/'bad_input')
            bad=plane_catalog(0);bad['normals'][:]=0
            with self.assertRaises(ValueError):writer.receive(bad)
            writer.close();writer.close()
            self.assertEqual(writer.metadata['status'],'failed');self.assertIsNone(writer.tracker)
            with self.assertRaises(ValueError):writer.receive(plane_catalog(0))
            aborted=PeriodicTrackingProducts(Path(directory)/'aborted')
            aborted.receive(plane_catalog(0));aborted.close(success=False)
            self.assertEqual(aborted.metadata['status'],'failed');self.assertIsNone(aborted.tracker)
            self.assertEqual(aborted.metadata['footprint']['retained_geometry_bytes'],0)

    def test_write_failure_is_terminal_and_cannot_be_retried_as_success(self):
        with tempfile.TemporaryDirectory() as directory:
            writer=PeriodicTrackingProducts(Path(directory)/'writer')
            with patch('experiments.turbulence.tracking_products.np.savez_compressed',side_effect=OSError('test write failure')):
                with self.assertRaises(OSError):writer.receive(plane_catalog(0))
            self.assertTrue(writer.failed)
            with self.assertRaises(ValueError):writer.receive(plane_catalog(1))
            writer.close();self.assertEqual(writer.metadata['status'],'failed')

    def test_in_memory_products_match_post_run_saved_catalog_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'online').mkdir();(root/'offline_reference').mkdir()
            writer=PeriodicTrackingProducts(root/'online/tracking')
            for i in range(3):
                current=plane_catalog(i)
                writer.receive(current)
                for side in ('online','offline_reference'):
                    np.savez_compressed(root/side/f'surfaces_{i:04d}.npz',**current)
            writer.close()
            result=verify_saved_replay(root)
            self.assertTrue(result['passed']);self.assertTrue(result['tracking_full_records_exact'])
            self.assertEqual(result['compared_tracking_events'],3)
            self.assertEqual(result['compared_group_observations'],3)
            self.assertEqual(result['segment_count'],1)
            self.assertFalse(result['online_catalogs_read_from_disk'])
            self.assertEqual(result['final_tracking_geometry_bytes'],0)
            reference=json.loads((root/'offline_tracking_reference/metadata.json').read_text())
            self.assertTrue(reference['input_catalogs_read_from_disk'])


if __name__=='__main__':unittest.main()
