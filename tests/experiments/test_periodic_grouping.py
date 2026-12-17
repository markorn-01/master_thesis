"""Periodic topology must not change the established signed-normal graph rules."""
import unittest

import numpy as np

from experiments.astrolink.shock_connectivity import connectivity_partition
from experiments.turbulence.group_periodic import canonical_membership,reference_edges,sorted_edges
from experiments.turbulence.animate_groups import ranked_groups


class PeriodicGroupingTests(unittest.TestCase):
    def test_face_and_corner_neighbors_connect_without_ghost_duplicates(self):
        for p in (np.array([[.98,.5,.5],[.02,.5,.5]]),np.array([[.99,.99,.99],[.01,.01,.01]])):
            n=np.tile([0.,0.,1.],(2,1))
            native=connectivity_partition(p,n,.1,.5,60,1)
            periodic=connectivity_partition(p,n,.1,.5,60,1,periodic_box=[1,1,1])
            self.assertEqual(len(native['component_sizes']),2)
            np.testing.assert_array_equal(periodic['component_sizes'],[2])
            self.assertEqual(len(periodic['edges']),1)

    def test_opposite_normals_still_separate_nearby_periodic_sheets(self):
        p=np.array([[.98,.5,.5],[.02,.5,.5]])
        n=np.array([[0.,0.,1.],[0.,0.,-1.]])
        r=connectivity_partition(p,n,.1,.5,60,1,periodic_box=[1,1,1])
        self.assertEqual(len(r['component_sizes']),2);self.assertEqual(len(r['edges']),0)

    def test_native_interior_graph_and_explicit_none_are_unchanged(self):
        p=np.array([[.4,.4,.4],[.42,.4,.4],[.7,.7,.7]])
        n=np.tile([0.,0.,1.],(3,1))
        base=connectivity_partition(p,n,.02,1.5,60,1)
        for box in (None,[1,1,1]):
            actual=connectivity_partition(p,n,.02,1.5,60,1,periodic_box=box)
            for key in base:np.testing.assert_array_equal(base[key],actual[key])

    def test_minimum_size_is_applied_after_periodic_component_union(self):
        p=np.array([[x,y,.5] for x in (.99,.01) for y in np.arange(12)*.01+.4])
        n=np.tile([0.,0.,1.],(24,1))
        native=connectivity_partition(p,n,.02,1.5,60,20)
        periodic=connectivity_partition(p,n,.02,1.5,60,20,periodic_box=[1,1,1])
        self.assertTrue((native['labels']==-1).all())
        self.assertTrue((periodic['labels']>=0).all())
        np.testing.assert_array_equal(periodic['component_sizes'],[24])

    def test_rectangular_box_matches_independent_all_pairs_distances(self):
        rng=np.random.default_rng(42);box=np.array([1.,2.,3.])
        p=rng.random((80,3))*box;n=rng.normal(size=p.shape)
        result=connectivity_partition(p,n,.1,2.,60,1,periodic_box=box)
        expected=reference_edges(p,n,.1,box,radius_cells=2.,normal_angle=60.)
        np.testing.assert_array_equal(sorted_edges(result['edges']),expected)

    def test_translation_repeated_images_and_row_permutation_preserve_membership(self):
        p=np.array([[.98,.4,.4],[.01,.4,.4],[.04,.4,.4],[.5,.7,.7],[.52,.7,.7]])
        n=np.tile([0.,0.,1.],(len(p),1));order=np.array([3,0,4,2,1])
        base=connectivity_partition(p,n,.03,1.5,60,1,periodic_box=[1,1,1])
        for shift in ([.5,0,0],[.25,.25,.25],[2.,-3.,1.]):
            actual=connectivity_partition((p+shift)[order],n[order],.03,1.5,60,1,periodic_box=[1,1,1])
            restored=np.empty_like(actual['raw_labels']);restored[order]=actual['raw_labels']
            np.testing.assert_array_equal(canonical_membership(base['raw_labels']),canonical_membership(restored))

    def test_invalid_normals_keep_their_excluded_status(self):
        p=np.array([[.99,.5,.5],[.01,.5,.5],[.5,.5,.5]])
        n=np.array([[0.,0.,1.],[0.,0.,0.],[np.nan,0,1.]])
        result=connectivity_partition(p,n,.1,.5,60,1,periodic_box=[1,1,1])
        np.testing.assert_array_equal(result['raw_labels'],[0,-2,-2])
        np.testing.assert_array_equal(result['eligible_rows'],[0])

    def test_invalid_box_is_rejected_even_for_an_empty_catalog(self):
        p=np.empty((0,3))
        for box in ([1,1],[1,1,0],[1,np.nan,1]):
            with self.subTest(box=box),self.assertRaises(ValueError):
                connectivity_partition(p,p,.1,periodic_box=box)

    def test_display_ranks_are_local_not_persistent_group_ids(self):
        self.assertEqual(ranked_groups(np.array([2,2,2,7,7,-1,-2])),[(2,3),(7,2)])
        self.assertEqual(ranked_groups(np.array([2,7,7,7,-1,-2])),[(7,3),(2,1)])


if __name__=='__main__':
    unittest.main()
