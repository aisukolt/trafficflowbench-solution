import unittest
import contextlib
import io
import json
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from scipy import sparse
from src.solution.physics_ablation import conservation_system,conservation_project,fd_project
from src.solution.queue_learning import (window_features,scores,macro_iou,summarize,
    causal_history,select_origins,decode,fitting_mask,train)
from src.solution.odme_ablation import kl_solve


class AdvancedTest(unittest.TestCase):
    def test_queue_training_preserves_condition_settings_for_build(self):
        network=pd.DataFrame({'free_speed_kmh':[100.]*3,'capacity_vph':[2000.]*3})
        speed=np.full((3,13),100.)
        future=np.ones((3,6)); future[1,-1]=.4
        windows=[dict(panel='p',date=date,condition=condition,speed=speed,vf=np.full(3,100.),
                      x=window_features(speed,np.full((3,13),1000.),network,100),future=future)
                 for date in ['2030-11-01','2030-12-01','2031-01-01']
                 for condition in ['onset','ongoing']]
        with TemporaryDirectory() as directory:
            root=Path(directory)
            with (root/'Dtest.pkl').open('wb') as f: pickle.dump(windows,f)
            with contextlib.redirect_stdout(io.StringIO()): train(root)
            selected=json.loads((root/'selection.json').read_text())
            for condition in ['onset','ongoing']:
                self.assertIn('threshold',selected[condition])
                self.assertIn('use_model',selected[condition])
            self.assertTrue((root/'final_models.pkl').exists())

    def test_queue_origin_is_allowed_but_future_cannot_change_features(self):
        origin=pd.Timestamp('2031-01-01T01:00:00Z')
        history=pd.DataFrame({'link_id':['a'],'timestamp':['2031-01-01T00:55:00Z'],
            'speed_kmh':[90.],'flow_vph':[1000.],'pct_observed':[100.]})
        released=pd.DataFrame({'link_id':['a']*3,
            'timestamp':['2031-01-01T00:55:00Z','2031-01-01T01:00:00Z','2031-01-01T01:05:00Z'],
            'speed_kmh':[80.,60.,1.],'flow_vph':[800.,600.,1.],'pct_observed':[100.]*3})
        speed,flow=causal_history(history,released,origin,['a'])
        self.assertEqual(speed.shape,(1,13))
        np.testing.assert_array_equal(speed[0,-2:],[90.,60.])
        released.loc[2,['speed_kmh','flow_vph']]=999999.
        changed=causal_history(history,released,origin,['a'])
        np.testing.assert_array_equal(changed[0],speed)
        np.testing.assert_array_equal(changed[1],flow)
        with self.assertRaisesRegex(ValueError,'after forecast origin'):
            causal_history(released,history,origin,['a'])
        released.loc[1,'pct_observed']=50.
        self.assertTrue(np.isnan(causal_history(history,released,origin,['a'])[0][0,-1]))

    def test_queue_selector_and_decoder_respect_onset_last_horizon(self):
        latent=np.ones((3,60)); latent[1,24:36]=.4
        choices=select_origins(latent,latent*100.,np.full(3,100.))
        self.assertEqual(choices[0],(18,'onset'))
        self.assertEqual(choices[1][1],'ongoing')
        pred=decode(np.ones((3,6)),.5,'raw','onset')
        self.assertFalse(pred[:,:5].any()); self.assertTrue(pred[:,5].all())
        self.assertTrue(decode(np.ones((3,6)),.5,'raw','ongoing').all())
        valid=fitting_mask({'condition':'onset','future':np.ones((3,6))})
        self.assertFalse(valid[:,:5].any()); self.assertTrue(valid[:,5].all())

    def test_queue_features_include_origin_and_tcn_keeps_channels(self):
        try:
            from src.solution.queue_tcn import tensors,QueueTCN
        except ImportError:
            self.skipTest('Optional Torch dependency is not installed')
        network=pd.DataFrame({'free_speed_kmh':[100.]*3,'capacity_vph':[2000.]*3})
        speed=np.full((3,13),100.); speed[:,-1]=50.
        x=window_features(speed,np.full((3,13),1000.),network,100)
        self.assertEqual(x.shape,(18,41))
        sequence,context=tensors({'x':x,'speed':speed})
        self.assertEqual(tuple(sequence.shape),(3,4,13))
        np.testing.assert_allclose(sequence[:,0,-1].numpy(),.5)
        self.assertEqual(tuple(QueueTCN()(sequence,context).shape),(3,6))

    def test_queue_panel_weight_does_not_depend_on_window_count(self):
        report=pd.DataFrame({'panel':['a']*9+['b'], 'condition':['onset']*10,
            'threshold':[.6]*10, 'month':['2031-01']*10, 'IoU':[1.]*9+[0.]})
        self.assertEqual(macro_iou(report),.5)
        self.assertEqual(summarize(report,['month','threshold']).iloc[0],.5)

    def test_conservation_changes_targets_only_and_reduces_residual(self):
        b=sparse.csr_matrix([[1.,-1.,0.]])
        field=np.array([[100.,1000.],[100.,900.],[100.,800.]])
        result=conservation_project(b,np.array([0.]),np.array([100.]),field,
                                     np.array([False,True,False]),np.ones(3),.1)
        np.testing.assert_array_equal(result[[0,2]],field[[0,2]])
        self.assertLess(abs((b@result[:,1])[0]),abs((b@field[:,1])[0]))

    def test_missing_attached_ramp_excludes_transition(self):
        with TemporaryDirectory() as directory:
            p=Path(directory); (p/'network').mkdir()
            pd.DataFrame({'mainline_link_id':['a','b','c'], 'incoming_link_ids':['','a','b'],
                'outgoing_link_ids':['b','c',''], 'on_ramp_link_ids':['','r',''],
                'off_ramp_link_ids':['','',''], 'length_km':[1]*3,'capacity_vph':[2000]*3}).to_csv(
                p/'network/lwr_mainline_topology.csv',index=False)
            frame=pd.DataFrame({'link_id':['a','b','c']*2,
                'timestamp':['2031-01-01T00:00:00Z']*3+['2031-01-01T00:05:00Z']*3,
                'speed_kmh':[100.]*6,'flow_vph':[1000.]*6})
            b,rhs,_,_=conservation_system(frame,frame[['speed_kmh','flow_vph']].to_numpy(),
                np.zeros(6,bool),p,None)
            self.assertEqual(len(rhs),0)

    def test_vectorized_conservation_matches_single_transition_equation(self):
        with TemporaryDirectory() as directory:
            p=Path(directory); (p/'network').mkdir()
            pd.DataFrame({'mainline_link_id':['a','b','c'], 'incoming_link_ids':['','a','b'],
                'outgoing_link_ids':['b','c',''], 'on_ramp_link_ids':['','',''],
                'off_ramp_link_ids':['','',''], 'length_km':[1]*3,
                'capacity_vph':[2400]*3}).to_csv(p/'network/lwr_mainline_topology.csv',index=False)
            frame=pd.DataFrame({'link_id':['a','b','c']*2,
                'timestamp':['2031-01-01T00:00:00Z']*3+['2031-01-01T00:05:00Z']*3,
                'speed_kmh':[100.,80.,100.,100.,100.,100.],
                'flow_vph':[1100.,1000.,900.,1100.,1200.,900.]})
            b,rhs,scale,field=conservation_system(frame,frame[['speed_kmh','flow_vph']].to_numpy(),
                np.zeros(6,bool),p,None)
            self.assertEqual(b.shape,(1,6))
            np.testing.assert_allclose(b.toarray()[0],[-1/12,-1/80,1/12,0,1/100,0])
            np.testing.assert_allclose(b@field[:,1]-rhs,[1200/100-1000/80+(900-1100)/12])
            np.testing.assert_allclose(scale,[200.])

    def test_queue_features_history_only_and_labels_mask_missing(self):
        network=pd.DataFrame({'free_speed_kmh':[100.]*3,'capacity_vph':[2000.]*3})
        speed=np.full((3,12),100.); flow=np.full((3,12),1000.)
        x=window_features(speed,flow,network,100)
        self.assertEqual(x.shape,(18,39))
        np.testing.assert_array_equal(x[:6,-1],np.arange(1,7))
        window={'panel':'p','date':'2031-01-01','condition':'onset','future':np.array([[.5,np.nan]])}
        result=scores([window],[np.array([[True,True]])])
        np.testing.assert_allclose(result.IoU,1)

    def test_kl_solution_is_finite_and_fits_counts_better_than_prior(self):
        a=sparse.csr_matrix([[1.,0.,1.],[0.,1.,1.]])
        c=np.array([10.,15.]); b=np.array([1.,2.,3.])
        result=kl_solve(a,c,b)
        self.assertTrue(np.isfinite(result).all() and (result>=0).all())
        self.assertLess(np.linalg.norm(a@result-c),np.linalg.norm(a@b-c))

    def test_fd_projection_never_increases_high_speed_or_flow(self):
        params=pd.DataFrame({'free_speed_kmh':[100.],'capacity_vph':[2000.],'k_jam':[100.]})
        source=np.array([[120.,3000.]])
        result=fd_project(source,params)
        self.assertTrue((result<=source).all() and (result>=0).all())
