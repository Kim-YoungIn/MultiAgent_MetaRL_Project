"""Focused contracts for the D-031/N10 runner (CPU-only tiny training)."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from mamrl import study_exp3b_d031_n10 as study
from mamrl.envs.semantic_games import (
    CANONICAL_TRAIN_FAMILIES, CANONICAL_UNSEEN_FAMILY, _TRAIN_PERMS,
    _TEST_PERMS, permute_payoff_matrix,
)


class TestD031N10(unittest.TestCase):
    def test_family_isolation(self):
        self.assertFalse(set(_TRAIN_PERMS) & set(_TEST_PERMS))
        banks = []
        for families in (study.PAIR_A, study.PAIR_B):
            env = study.FamilySubsetEnv(families=families, batch_size=256, seed=11)
            expected = np.stack([permute_payoff_matrix(CANONICAL_TRAIN_FAMILIES[f], p)
                                 for f in families for p in _TRAIN_PERMS])
            np.testing.assert_array_equal(env.r1_bank, expected)
            self.assertEqual(env.n_rules, 32)
            env.reset()
            self.assertTrue((env.rule_ids < 32).all())
            self.assertEqual(set(env.rule_ids // 16), {0, 1})
            excluded = [permute_payoff_matrix(m, p) for f, m in CANONICAL_TRAIN_FAMILIES.items()
                        for p in (_TEST_PERMS if f in families else _TRAIN_PERMS + _TEST_PERMS)]
            excluded += [permute_payoff_matrix(m, p) for m in CANONICAL_UNSEEN_FAMILY.values()
                         for p in _TRAIN_PERMS + _TEST_PERMS]
            self.assertFalse(any(np.array_equal(a, b) for a in expected for b in excluded))
            banks.append(expected)
        self.assertFalse(any(np.array_equal(a, b) for a in banks[0] for b in banks[1]))

    def test_t_df9(self):
        self.assertAlmostEqual(study.student_t_975(9), 2.2621571627409915, places=8)
        a = np.arange(10.)[:, None] + np.zeros((10, 3))
        res = study.contrast(a, np.zeros_like(a), dict(n_bootstrap=20))
        half = 2.2621571627409915 * np.arange(10.).std(ddof=1)/np.sqrt(10)
        self.assertEqual(res['t_df'], 9)
        self.assertAlmostEqual(res['t_ci_high'], 4.5+half, places=8)
        self.assertEqual(res['seeds_positive'], 9)
        self.assertEqual(res['seeds_tied'], 1)

    def test_tiny_smoke_resume_and_reject(self):
        cfg = json.loads(Path('configs/exp3b_d031_n10.json').read_text())
        with tempfile.TemporaryDirectory() as tmp_path:
            cfg.update(output_dir=tmp_path, results_dir='', existing_exp3b_dir='', existing_controls_dir='',
                       n_iters_b1=3, n_iters_b2=6, warmup_iters=1,
                       n_eval_episodes=16, seeds_n10=[1001,1002,1003], seeds_d031=[1001,1002],
                       workers=1, batch_episodes=4, replay_capacity=16,
                       grad_steps_per_iter=1, minibatch_episodes=4, n_bootstrap=20)
            tables = study.run_study(cfg)
            self.assertEqual(len(tables['d031_factorial_contrasts']), 4*2*2*11)
            for name, rows in tables.items():
                path = Path(tmp_path)/'tables'/f'{name}.csv'
                self.assertTrue(path.is_file())
                with path.open() as handle:
                    self.assertEqual(len(list(csv.DictReader(handle))), len(rows))
                for row in rows:
                    for value in row.values():
                        if isinstance(value, (float, int)):
                            self.assertTrue(np.isfinite(value), (name, row))
            jobs, _ = study._jobs(cfg)
            checkpoint = Path(jobs[0]['fit_dir'])/'checkpoint.pt'
            imported = dict(jobs[0], fit_dir=str(Path(tmp_path)/'imported'), source=str(checkpoint))
            study._fit(imported)
            self.assertEqual(study._sha256_file(Path(imported['fit_dir'])/'checkpoint.pt'),
                             study._sha256_file(checkpoint))
            receipt = json.loads((Path(imported['fit_dir'])/'receipt.json').read_text())
            self.assertEqual(receipt['source_checkpoint'], str(checkpoint))
            mismatch = dict(imported, fit_dir=str(Path(tmp_path)/'bad_import'),
                            tc=dict(imported['tc'], lr=.123))
            with self.assertRaisesRegex(ValueError, 'checkpoint config mismatch'):
                study._fit(mismatch)
            mtime = checkpoint.stat().st_mtime_ns
            with patch.object(study, 'train_subset', side_effect=AssertionError('Resume retrained')):
                study.run_study(cfg)
            self.assertEqual(checkpoint.stat().st_mtime_ns, mtime)
            bad = dict(jobs[0], tc=dict(jobs[0]['tc'], lr=.123))
            with self.assertRaisesRegex(ValueError, 'Incompatible resumed fit'):
                study._fit(bad)
            with self.assertRaisesRegex(ValueError, 'incompatible study manifest'):
                study.run_study(dict(cfg, lr=.123))

    def test_existing_import_and_missing_source(self):
        cfg = json.loads(Path('configs/exp3b_d031_n10.json').read_text())
        jobs, aliases = study._jobs(cfg)
        self.assertEqual(len(jobs), 65)  # 40 headline + 25 additional factorial fits
        self.assertEqual(aliases['equiv_n4_b1', 1001], 'equiv_aux_yr_n4_b1')
        self.assertEqual(sum('pairB' in j['name'] for j in jobs), 10)
        self.assertEqual(sum('pairA_b2' in j['name'] for j in jobs), 5)
        # Defaults are exactly those of the controls training dataclass.
        for job in jobs:
            tc = job['tc']
            self.assertEqual(tc['warmup_iters'], 45)
            self.assertEqual(tc['eps_start'], .85)
            self.assertEqual(tc['polyak_tau'], .05)


if __name__ == '__main__':
    unittest.main()
