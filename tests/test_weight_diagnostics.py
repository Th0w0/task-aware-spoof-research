import importlib.util
import json
from pathlib import Path
import sys
import unittest

SCRIPTS=Path(__file__).resolve().parents[1]/'scripts/weight_diagnostics'
sys.path.insert(0,str(SCRIPTS))
from run import completed_state, validate_samples


class ProtocolTests(unittest.TestCase):
    def test_frozen_cohort_is_disjoint_balanced_and_reuses_same_ffn_units(self):
        path=SCRIPTS.parents[1]/'configs/weight_diagnostics.samples.json'
        manifest=validate_samples(path)
        self.assertEqual(len(manifest['samples']['calibration']),48)
        self.assertEqual(len(manifest['samples']['evaluation']),96)

    def test_incomplete_training_is_rejected(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'state.json'
            path.write_text(json.dumps(dict(num_epochs=100,next_epoch=99)))
            with self.assertRaisesRegex(ValueError,'not complete'): completed_state(path)
            path.write_text(json.dumps(dict(num_epochs=100,next_epoch=100)))
            self.assertEqual(completed_state(path)['next_epoch'],100)


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ('torch','numpy','scipy')), 'ML runtime unavailable')
class NumericControlTests(unittest.TestCase):
    def test_reciprocal_scaling_keeps_function_but_changes_movement(self):
        import torch
        from metrics import gauge_check
        key='encoder.layers.0.self_attn.'
        initial={key+'v_proj.weight':torch.eye(4,dtype=torch.float64),
                 key+'v_proj.bias':torch.tensor([.1,.2,.3,.4],dtype=torch.float64),
                 key+'out_proj.weight':torch.eye(4,dtype=torch.float64)*2}
        tuned={k:v*1.1 for k,v in initial.items()}
        checks=gauge_check(initial,tuned,scale=10.,layers=(0,),head_dim=2)
        self.assertEqual(len(checks),2)
        self.assertTrue(all(r['relative_max_error']<1e-12 for r in checks))
        a,b=initial[key+'v_proj.weight'][:2],tuned[key+'v_proj.weight'][:2]
        o,p=initial[key+'out_proj.weight'][:,:2],tuned[key+'out_proj.weight'][:,:2]
        bias1,bias2=initial[key+'v_proj.bias'][:2],tuned[key+'v_proj.bias'][:2]
        raw=(a-b).abs().sum()+(o-p).abs().sum()+(bias1-bias2).abs().sum()
        transformed=10*(a-b).abs().sum()+.1*(o-p).abs().sum()+10*(bias1-bias2).abs().sum()
        self.assertGreater(transformed,raw)

    def test_mean_does_not_normalize_initial_weight_scale(self):
        import torch
        from metrics import stats
        a=torch.tensor([[.1]*100,[1.]*100],dtype=torch.float64)
        b=a*1.1
        values=stats([(a,b)])
        self.assertAlmostEqual(values[1,3]/values[0,3],10.)
        self.assertAlmostEqual((values[1,3]/values[1,0])/(values[0,3]/values[0,0]),10.)
        self.assertAlmostEqual(values[1,3]/values[1,1],values[0,3]/values[0,1])


if __name__=='__main__':unittest.main()
