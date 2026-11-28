"""Mathematical, public-trajectory and resumability contracts for TASK-024."""
import csv
from copy import deepcopy
from itertools import permutations
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.func import functional_call

from mamrl import study_equiv_maml_ablation as study
from mamrl import study_u3b_maml_vs_incontext as maml


def batch(seed, hidden=1):
    g=torch.Generator().manual_seed(seed)
    return dict(x=torch.randn(1,3,4,6,generator=g,dtype=torch.float64),
                a=torch.randint(4,(1,2),generator=g),y=torch.randint(4,(1,2),generator=g),
                r=torch.randn(1,2,generator=g,dtype=torch.float64))


def vector(grads): return torch.cat([g.flatten() for g in grads.values()])


def config(root):
    cfg=json.loads(Path('configs/equiv_maml_ablation.json').read_text())
    cfg.update(output_dir=str(root/'raw'),results_dir=str(root/'results'),sealed_dir=str(root/'sealed'),
               seeds=[1001,1002],workers=1,horizon=3,hidden_dim=2,onehot_hidden_dim=2,
               maml_iterations=1,maml_warmup_iters=0,meta_batch_tasks=1,support_episodes=1,
               query_episodes=1,replay_capacity=4,diagnostic_every=1,k_shots=[0,1],
               eval_task_instances=1,eval_query_episodes=2,n_eval_episodes=64,n_bootstrap=10)
    cfg['ablation'].update(n_iters=1,warmup_iters=0,batch_episodes=4,replay_capacity=8,
                            grad_steps_per_iter=1,minibatch_episodes=2)
    return cfg


def sealed_fixtures(cfg):
    """Synthetic receipt-verified checkpoints; never consult production runs/."""
    for seed in cfg['seeds']:
        for method,name,arch,hidden,aug in (
            ('equiv_shared_pool','equiv_aux_yr_n4_b1','equivariant',32,False),
            ('onehot_s128_aug','onehot_aux_yr_s128_aug','onehot',128,True)):
            torch.manual_seed(seed)
            model=study.make_model(method,cfg)
            c=dict(arch=arch,hidden_dim=hidden,n_sem_train=4,feedback='full',augment=aug,
                   horizon=cfg['horizon'],**cfg['ablation'])
            folder=Path(cfg['sealed_dir'])/'fits'/f'{name}_seed{seed}'
            study._atomic_torch(folder/'checkpoint.pt',dict(state_dict=model.state_dict(),config=c))
            study._atomic_write_json(folder/'receipt.json',dict(seed=seed,config=c,git_commit='fixture',
                    checkpoint_sha256=study._digest(folder/'checkpoint.pt')))


class MathTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1); torch.manual_seed(42)

    def test_exact_float64_all_parameter_finite_difference(self):
        model=study.EquivariantMAMLNet(hidden_dim=1).double(); target=deepcopy(model)
        support,query=batch(3),batch(7)
        opts=dict(inner_steps=2,inner_lr=.07,max_inner_grad_norm=.4,reward_scale=1.)
        st=study.ddqn_targets(model,target,support)
        fast=study.adapt_parameters(model,target,support,second_order=False,**opts)
        qt=study.ddqn_targets(model,target,query,fast)
        # A stop-gradient target is fixed in the differentiated objective.
        def targets(m,t,b,params=None,gamma=1.): return st if b is support else qt
        with patch.object(maml,'ddqn_targets',side_effect=targets):
            exact=study.maml_meta_step(model,target,[(support,query)],second_order=True,**opts)
            first=study.maml_meta_step(model,target,[(support,query)],second_order=False,**opts)
            def objective():
                fast=study.adapt_parameters(model,target,support,second_order=True,**opts)
                return study.public_loss(model,fast,query,qt,reward_scale=1.).item()
            numerical=[]; eps=1e-6
            for p in model.parameters():
                for i in range(p.numel()):
                    old=p.detach().flatten()[i].item()
                    with torch.no_grad(): p.flatten()[i]=old+eps
                    plus=objective()
                    with torch.no_grad(): p.flatten()[i]=old-eps
                    minus=objective()
                    with torch.no_grad(): p.flatten()[i]=old
                    numerical.append((plus-minus)/(2*eps))
        numeric=torch.tensor(numerical,dtype=torch.float64); analytic=vector(exact['grads'])
        absolute=float((numeric-analytic).abs().max())
        relative=float((numeric-analytic).norm()/(numeric.norm()+analytic.norm()))
        hessian=float((analytic-vector(first['grads'])).norm())
        self.assertLessEqual(absolute,1e-6); self.assertLessEqual(relative,1e-5)
        self.assertGreater(hessian,1e-8)
        print(f'\nFD max_abs={absolute:.3e}, relative={relative:.3e}, Hessian difference={hessian:.3e}')

    def test_all_s4_equivariance_aux_and_dtype_functional_call(self):
        x=batch(4)['x']; a=batch(4)['a']
        for model in (study.EquivariantMAMLNet(hidden_dim=3).double(),
                      study.EquivariantNoPoolQNet(hidden_dim=3).double()):
            if isinstance(model,study.EquivariantMAMLNet):
                q,y,r=model(x,a)
            else:
                q,h=model(x); y,r=model.predict_aux(h[:,:2],a)
            for perm in permutations(range(4)):
                p=torch.tensor(perm); inv=p.argsort(); xp=x[:,:,inv]; ap=p[a]
                if isinstance(model,study.EquivariantMAMLNet):
                    qp,yp,rp=functional_call(model,dict(model.named_parameters()),(xp,ap))
                else:
                    qp,hp=model(xp); yp,rp=model.predict_aux(hp[:,:2],ap)
                self.assertLess((qp-q[:,:,inv]).abs().max().item(),1e-6)
                self.assertLess((yp-y[:,:,inv]).abs().max().item(),1e-6)
                torch.testing.assert_close(rp,r,atol=1e-12,rtol=1e-12)
                self.assertEqual(qp.dtype,torch.float64)

    def test_unshared_shape_nonequivariance_and_augmentation_consistency(self):
        model=study.UnsharedSlotPoolQNet(); h=model.init_hidden(2,torch.device('cpu'))
        self.assertEqual(tuple(h.shape),(2,4,32)); self.assertEqual(h[0].numel(),128)
        self.assertEqual(len({id(c.weight_ih) for c in model.gru_cell}),4)
        x=torch.randn(2,3,4,6); inv=torch.tensor([1,0,3,2])
        q,_=model(x); qp,_=model(x[:,:,inv])
        self.assertGreater((qp-q[:,:,inv]).abs().max().item(),1e-6)
        acts=np.array([[0,1,2],[3,0,1]]); opp=3-acts
        p=np.array([[2,0,3,1],[1,3,0,2]])
        xx,aa,yy=study.permute_batch(x.numpy(),acts,opp,p)
        for i in range(2):
            np.testing.assert_array_equal(xx[i,:,p[i]],x.numpy()[i].transpose(1,0,2))
            np.testing.assert_array_equal(aa[i],p[i,acts[i]])
            np.testing.assert_array_equal(yy[i],p[i,opp[i]])

    def test_aligned_history_ddqn_terminal(self):
        model=study.EquivariantMAMLNet(hidden_dim=2).double(); b=batch(12)
        q=model(b['x']); target=deepcopy(model); tq=target(b['x'])
        expected=b['r'].clone()
        expected[:,:-1]+=tq[:,1:-1].gather(-1,q[:,1:-1].argmax(-1,keepdim=True)).squeeze(-1)
        torch.testing.assert_close(study.ddqn_targets(model,target,b),expected)


class RunnerTests(unittest.TestCase):
    def setUp(self): torch.set_num_threads(1); torch.manual_seed(32)

    def test_registered_config_matches_sealed_training_budget(self):
        cfg=json.loads(Path('configs/equiv_maml_ablation.json').read_text())
        reference=json.loads(Path('configs/exp3b_d031_n10.json').read_text())
        self.assertEqual(cfg['seeds'],reference['seeds_d031'])
        self.assertEqual(cfg['horizon'],24); self.assertEqual(cfg['hidden_dim'],32)
        self.assertEqual(cfg['ablation']['n_iters'],reference['n_iters_b1'])
        for key in cfg['ablation']:
            if key!='n_iters': self.assertEqual(cfg['ablation'][key],reference[key])
        self.assertEqual(study.transition_budget(cfg),184320)
        self.assertEqual(cfg['ablation']['n_iters']*cfg['ablation']['batch_episodes']*cfg['horizon'],460800)

    def test_live_selfplay_independent_public_support_and_crn(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg=config(Path(tmp)); m1=study.make_model('equiv_maml2',cfg)
            torch.manual_seed(33); m2=study.make_model('equiv_maml2',cfg)
            before1=deepcopy(m1.state_dict()); before2=deepcopy(m2.state_dict())
            original=study.adapt_parameters; captured=[]
            def adapt(model,target,support,**kwargs):
                self.assertEqual(set(support),{'x','a','y','r'})
                self.assertIsNot(model,m1); self.assertIsNot(model,m2)
                captured.append((id(model),{k:v.clone() for k,v in support.items()}))
                return original(model,target,support,**kwargs)
            with patch.object(study,'adapt_parameters',side_effect=adapt):
                result=study.evaluate_instance(m1,deepcopy(m1),m2,deepcopy(m2),'equiv_maml2',1,
                                               cfg,100,'unseen_family',0,True)
            self.assertEqual(len(captured),2); self.assertNotEqual(captured[0][0],captured[1][0])
            b1,b2=captured[0][1],captured[1][1]
            torch.testing.assert_close(b1['a'],b2['y']); torch.testing.assert_close(b1['y'],b2['a'])
            self.assertNotEqual(b1['x'].data_ptr(),b2['x'].data_ptr())
            self.assertGreater(result['param_delta_l2'],0); self.assertGreater(result['p2_param_delta_l2'],0)
            for k,v in before1.items(): torch.testing.assert_close(v,m1.state_dict()[k])
            for k,v in before2.items(): torch.testing.assert_close(v,m2.state_dict()[k])
            zero=study.evaluate_instance(m1,deepcopy(m1),m2,deepcopy(m2),'equiv_maml2',0,
                                        cfg,100,'unseen_family',0,True)
            self.assertEqual(zero['query_seeds'],result['query_seeds'])
            support_welfare=float(b1['r'].sum()+b2['r'].sum())
            self.assertAlmostEqual(result['cumulative_cost_inclusive_welfare'],
                                   support_welfare+sum(result['welfare_returns']),places=6)
            frozen=study.evaluate_instance(m1,deepcopy(m1),m2,deepcopy(m2),'equiv_incontext_frozen',1,
                                          cfg,100,'unseen_family',0,True)
            self.assertEqual(frozen['query_returns'],zero['query_returns'])
            self.assertEqual(frozen['param_delta_l2'],0)

    def test_two_part_end_to_end_receipts_resumption_and_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); cfg=config(root); sealed_fixtures(cfg)
            result=study.run_study(cfg,workers=2)
            self.assertEqual(len(result['fits']),12)
            self.assertEqual({r['offline_train_transitions'] for r in result['fits'] if r['method'] in study.TRAINED},{6})
            self.assertEqual(result['online_ft_extra_offline_transitions'],0)
            for seed in cfg['seeds']:
                streams={r['task_stream_sha256'] for r in result['fits'] if r['seed']==seed and r['method'] in study.TRAINED}
                self.assertEqual(len(streams),1)
            self.assertEqual(len(result['tables']),6)
            for name,table in result['tables'].items():
                with (root/'results'/'tables'/f'{name}.csv').open() as f: rows=list(csv.DictReader(f))
                self.assertTrue(rows)
                required=({'query_mean_return','query_median','early_adaptation_auc','p2_return','param_delta_l2'}
                          if name.endswith('methods') else {'bootstrap_ci_low','t_ci_low','sign_count','verdict'})
                self.assertTrue(required <= rows[0].keys())
            for name in ('equiv_maml_selfplay_methods','equiv_maml_vs_ucb_methods'):
                rows=result['tables'][name]
                for suite in {r['suite'] for r in rows}:
                    a=next(r for r in rows if r['suite']==suite and r['K']==0 and r['method']=='equiv_online_ft')
                    b=next(r for r in rows if r['suite']==suite and r['K']==0 and r['method']=='equiv_incontext_frozen')
                    self.assertEqual(a['query_mean_return'],b['query_mean_return'])
            receipts=list((root/'raw').rglob('receipt.json'))+list((root/'raw'/'eval').glob('*.receipt.json'))
            self.assertEqual(len(receipts),16)
            checkpoints=list((root/'raw'/'fits').glob('*/checkpoint.pt'))
            stamps={p:(p.stat().st_mtime_ns,study._digest(p)) for p in checkpoints}
            with patch.object(study,'collect_pair',side_effect=AssertionError('resume recollected')):
                again=study.run_study(cfg)
            self.assertTrue(all(r['resumed'] for r in again['fits']))
            self.assertEqual(result['tables'],again['tables'])
            self.assertEqual(stamps,{p:(p.stat().st_mtime_ns,study._digest(p)) for p in checkpoints})
            evaluation=next(p for p in (root/'raw'/'eval').glob('*.json') if not p.name.endswith('.receipt.json'))
            data=evaluation.read_bytes(); evaluation.write_bytes(data+b'bad')
            with self.assertRaisesRegex(ValueError,'integrity mismatch'): study.run_study(cfg)
            evaluation.write_bytes(data)
            checkpoints[0].write_bytes(checkpoints[0].read_bytes()+b'bad')
            with self.assertRaisesRegex(ValueError,'integrity mismatch'): study.run_study(cfg)

    def test_sealed_receipt_hash_and_training_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg=config(Path(tmp)); sealed_fixtures(cfg)
            study._load(cfg,'equiv_shared_pool',1001)
            folder=Path(cfg['sealed_dir'])/'fits'/'equiv_aux_yr_n4_b1_seed1001'
            receipt=json.loads((folder/'receipt.json').read_text()); receipt['config']['n_iters']=999
            study._atomic_write_json(folder/'receipt.json',receipt)
            with self.assertRaisesRegex(ValueError,'training contract'): study._load(cfg,'equiv_shared_pool',1001)
            cfg['ablation']['n_iters']=999
            with self.assertRaisesRegex(ValueError,'payload/receipt'): study._load(cfg,'equiv_shared_pool',1001)


if __name__=='__main__': unittest.main()
