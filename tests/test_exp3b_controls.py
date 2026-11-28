import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from mamrl.study_exp2b import SYM_OBS_DIM, SymmetricRecurrentQNet, encode_sym_obs_batch
from mamrl.agents.equivariant_drqn import EquivariantRecurrentQNet
from mamrl.study_exp3b_controls import encode_control_tokens, permute_batch, run_study


class ControlsTest(unittest.TestCase):
    def test_permutation(self):
        obs = {'prev_self_action': np.array([1, 2]), 'prev_opp_action': np.array([3, 0]), 'prev_self_reward': np.array([.5, -.2]), 'is_start': np.array([False, False])}
        x = encode_sym_obs_batch(obs, horizon=24, step_t=3)[:, None, :]
        a = np.array([[2], [3]]); o = np.array([[3], [1]])
        p = np.array([[2, 0, 3, 1], [1, 3, 0, 2]])
        xp, ap, op = permute_batch(x, a, o, p)
        mapped = dict(obs, prev_self_action=p[np.arange(2), obs['prev_self_action']], prev_opp_action=p[np.arange(2), obs['prev_opp_action']])
        np.testing.assert_array_equal(xp[:, 0], encode_sym_obs_batch(mapped, horizon=24, step_t=3))
        np.testing.assert_array_equal(ap[:, 0], p[np.arange(2), a[:, 0]])
        np.testing.assert_array_equal(op[:, 0], p[np.arange(2), o[:, 0]])
        np.testing.assert_array_equal(xp[:, :, 8:], x[:, :, 8:])

    def test_mask_boundary(self):
        obs={'prev_self_action':np.array([1]), 'prev_opp_action':np.array([2]), 'prev_self_reward':np.array([.7]), 'is_start':np.array([False])}
        for t in (0, 1, 4):
            x=encode_control_tokens(obs,horizon=24,step_t=t,feedback='masked')
            self.assertTrue(np.all(x[:,:,1:4] == 0)); self.assertEqual(x[0,1,0],1)
        x=encode_control_tokens(obs,horizon=24,step_t=5,feedback='masked')
        self.assertEqual(x[0,2,1],1); self.assertAlmostEqual(x[0,1,2],.7)
        self.assertTrue(np.all(encode_control_tokens(obs,horizon=24,step_t=23,feedback='prior')[:,:,1:4] == 0))

    def test_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); existing=root/'old'; out=root/'out'
            for name,model,arch,dim in [('equiv_aux_yr_n4_b1',EquivariantRecurrentQNet(hidden_dim=32),'equivariant',32),('onehot_aux_yr_n4_b1',SymmetricRecurrentQNet(SYM_OBS_DIM,64,4),'onehot',64)]:
                fit=existing/'fits'/f'{name}_seed1001'; fit.mkdir(parents=True)
                torch.save({'state_dict':model.state_dict(),'config':{'arch':arch,'hidden_dim':dim}},fit/'checkpoint.pt')
            cfg=json.loads(Path('configs/exp3b_controls.json').read_text())
            cfg.update(output_dir=str(out),results_dir='',workers=1,existing_dir=str(existing),seeds=[1001],n_iters=2,warmup_iters=1,batch_episodes=4,n_eval_episodes=64,n_bootstrap=10,grad_steps_per_iter=1,minibatch_episodes=4,replay_capacity=16)
            run_study(cfg)
            for name in ('matchups.csv','paired_contrasts.csv'):
                with (out/'tables'/name).open() as f: self.assertGreater(len(list(csv.DictReader(f))),0)

if __name__ == '__main__': unittest.main()
