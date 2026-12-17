"""Known periodic motions and topology events must retain the old acceptance rules."""
import copy
import unittest

import numpy as np

from experiments.astrolink.event_tracking import event_tracking
from experiments.astrolink.expanded_event_tracking import expanded_tracking
from experiments.astrolink.periodic_geometry import minimum_image_displacement
from experiments.astrolink.delayed_support import delayed_support


def signature(result):
    return [(e['kind'],e['parents'],e['children']) for e in result['events']]


def plane(x):
    p=np.array([[x,y,z] for y in (.25,.375,.5) for z in (.25,.375,.5)])
    return p,np.tile([1.,0.,0.],(len(p),1)),np.zeros(len(p),dtype=int)


class PeriodicEventTrackingTests(unittest.TestCase):
    def test_surface_crossing_a_face_retains_continuation_and_short_cost(self):
        a,na,la=plane(.98);b,nb,lb=plane(.02)
        native=event_tracking(a,na,la,b,nb,lb,.05)
        periodic=event_tracking(a,na,la,b,nb,lb,.05,periodic_box=[1,1,1])
        self.assertEqual(native['events'],[])
        self.assertEqual(signature(periodic),[('continuation',[0],[0])])
        self.assertAlmostEqual(periodic['events'][0]['score'],2-.25*2*.04/.05)

    def test_signed_displacement_follows_the_short_periodic_motion(self):
        np.testing.assert_allclose(minimum_image_displacement([.02-.98,0,0],[1,1,1]),[.04,0,0],atol=1e-15)
        np.testing.assert_allclose(minimum_image_displacement([.98-.02,0,0],[1,1,1]),[-.04,0,0],atol=1e-15)
        np.testing.assert_allclose(minimum_image_displacement([2.04,-3.04,0],[1,1,1]),[.04,-.04,0],atol=1e-15)

    def test_opposite_normals_are_not_matched_across_the_seam(self):
        a,na,la=plane(.98);b,nb,lb=plane(.02)
        result=event_tracking(a,na,la,b,-nb,lb,.05,periodic_box=[1,1,1])
        self.assertEqual(result['candidates'],[]);self.assertEqual(result['events'],[])

    def test_equal_competing_parents_remain_ambiguous(self):
        a,na,la=plane(.98);b,nb,lb=plane(.02)
        result=expanded_tracking(np.vstack([a,a]),np.vstack([na,na]),np.repeat([0,1],len(a)),
            b,nb,lb,.05,periodic_box=[1,1,1])
        self.assertEqual(result['events'],[])
        self.assertTrue(all(r['status']=='ambiguous' for r in result['parents']))
        self.assertEqual(result['children'][0]['status'],'ambiguous')

    def test_combination_and_separation_cross_the_periodic_cut(self):
        a=np.array([[.99,y,z] for y in (.2,.25,.7,.75) for z in (.4,.5)])
        b=a.copy();b[:,0]=.01;n=np.tile([1.,0.,0.],(len(a),1))
        pieces=np.repeat([0,1],4);one=np.full(len(a),10)
        forward=expanded_tracking(a,n,pieces,b,n,one,.04,periodic_box=[1,1,1])
        backward=expanded_tracking(b,n,one,a,n,pieces,.04,periodic_box=[1,1,1])
        self.assertEqual(signature(forward),[('combination',[0,1],[10])])
        self.assertEqual(signature(backward),[('separation',[10],[0,1])])

    def test_five_parent_limit_and_exclusivity_are_preserved(self):
        a=np.array([[.99,y,.4+z*.01] for y in (.1,.3,.5,.7,.9) for z in range(4)])
        b=a.copy();b[:,0]=.01;n=np.tile([1.,0.,0.],(len(a),1))
        result=expanded_tracking(a,n,np.repeat(np.arange(5),4),b,n,np.full(len(a),10),.04,periodic_box=[1,1,1])
        self.assertEqual(signature(result),[('combination',[0,1,2,3,4],[10])])
        self.assertEqual(result['parameters']['max_partners'],5)

    def test_translation_preserves_events_coverage_and_cost(self):
        a,na,la=plane(.98);b,nb,lb=plane(.02)
        base=event_tracking(a,na,la,b,nb,lb,.05,periodic_box=[1,1,1])
        for shift in ([.5,0,0],[.25,.25,.25],[2.,-3.,1.]):
            actual=event_tracking(np.mod(a+shift,1),na,la,np.mod(b+shift,1),nb,lb,.05,periodic_box=[1,1,1])
            self.assertEqual(signature(base),signature(actual))
            self.assertEqual(base['events'][0]['node_coverages'],actual['events'][0]['node_coverages'])
            self.assertAlmostEqual(base['events'][0]['score'],actual['events'][0]['score'],places=12)

    def test_none_keeps_legacy_output_and_inputs_are_not_mutated(self):
        a,na,la=plane(.4);b,nb,lb=plane(.42)
        args=[a,na,la,b,nb,lb];before=copy.deepcopy(args)
        self.assertEqual(event_tracking(*args,.05),event_tracking(*args,.05,periodic_box=None))
        event_tracking(*args,.05,periodic_box=[1,1,1])
        for x,y in zip(args,before):np.testing.assert_array_equal(x,y)

    def test_independent_catalog_row_orders_preserve_the_same_periodic_match(self):
        a,na,la=plane(.98);b,nb,lb=plane(.02)
        rng=np.random.default_rng(42);ia=rng.permutation(len(a));ib=rng.permutation(len(b))
        base=event_tracking(a,na,la,b,nb,lb,.05,periodic_box=[1,1,1])
        actual=event_tracking(a[ia],na[ia],la[ia],b[ib],nb[ib],lb[ib],.05,periodic_box=[1,1,1])
        self.assertEqual(signature(base),signature(actual))
        self.assertAlmostEqual(base['events'][0]['score'],actual['events'][0]['score'],places=12)

    def test_empty_appearance_and_invalid_box(self):
        a,na,la=plane(.02);empty=np.empty((0,3));labels=np.empty(0,dtype=int)
        r=event_tracking(empty,empty,labels,a,na,la,.05,periodic_box=[1,1,1])
        self.assertEqual(r['events'],[]);self.assertEqual(r['children'][0]['status'],'unmatched')
        for box in ([1,1],[1,0,1],[np.nan,1,1]):
            with self.subTest(box=box),self.assertRaises(ValueError):
                event_tracking(empty,empty,labels,empty,empty,labels,.05,periodic_box=box)

    def test_unported_delayed_motion_rejects_periodic_results_explicitly(self):
        a,na,la=plane(.98);b,nb,lb=plane(.02)
        catalogs=[dict(positions=a,normals=na,labels=la),dict(positions=b,normals=nb,labels=lb)]
        periodic=expanded_tracking(a,na,la,b,nb,lb,.05,periodic_box=[1,1,1])
        with self.assertRaisesRegex(ValueError,'not yet ported'):
            delayed_support(catalogs,[0.,1.],periodic)
        legacy=expanded_tracking(a,na,la,b,nb,lb,.05)
        with self.assertRaisesRegex(ValueError,'not yet ported'):
            delayed_support([*catalogs,catalogs[-1]],[0.,1.,2.],legacy,[periodic])


if __name__=='__main__':
    unittest.main()
