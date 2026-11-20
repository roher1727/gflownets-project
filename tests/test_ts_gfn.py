"""Synthetic tests; run from repository root: python -m unittest discover -s tests -p test_ts_gfn.py"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from model.env import PortfolioEnv
from model.ts_gfn import Config, Policy, rollout, tb_residual, metrics, run_comparison


class SyntheticData:
    horizon = 20
    tickers = [f'A{i}' for i in range(12)]
    sectors = [f'S{i // 4}' for i in range(12)]

    def snapshot(self, date):
        rng = np.random.default_rng(123)
        active = np.ones(12, dtype=bool)
        active[-1] = False
        forward = np.linspace(-.08, .12, 12).astype(np.float32)
        forward[-1] = np.nan
        x = np.zeros((12, 60, 16), dtype=np.float32)
        x[:, :, 0] = rng.normal(0, .01, (12, 60))
        return {'M': active, 'fwd': forward, 'X': x,
                'Sigma': np.eye(12, dtype=np.float32) * .03, 'rf': .04}


class TestTSGFN(unittest.TestCase):
    def setUp(self):
        self.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        torch.manual_seed(9)
        self.cfg = Config(steps=3, batch_size=8, heads=3, hidden=16,
                          prior_hidden=8, eval_every=2, eval_samples=16, probe_samples=8)
        self.data = SyntheticData()
        self.snap = self.data.snapshot('synthetic')
        self.env = PortfolioEnv(self.data.sectors, self.snap['M'])

    def tearDown(self):
        torch.set_num_threads(self.old_threads)

    def test_feasibility_and_tb_rescoring(self):
        policy = Policy(12, self.cfg, True)
        trajectory = rollout(self.env, policy, 32)
        metrics(self.env, trajectory, self.snap, self.cfg)  # validates all constraints
        actual = tb_residual(policy, trajectory, torch.zeros(32))
        manual = []
        for head in range(policy.n_heads):
            log_pf = torch.zeros(32)
            for step in range(20):
                logits = policy(trajectory['x'][:, step])[:, head]
                lp = logits.masked_fill(~trajectory['mask'][:, step], -torch.inf).log_softmax(-1)
                log_pf += lp.gather(1, trajectory['action'][:, step, None]).squeeze(1)
            manual.append(policy.logZ + log_pf - trajectory['log_pb'])
        torch.testing.assert_close(actual, torch.stack(manual, 1))
        actual.square().mean().backward()
        self.assertTrue(torch.isfinite(policy.output.weight.grad).all())
        self.assertTrue(all(p.grad is None for p in policy.priors.parameters()))
        self.assertTrue(all(not p.requires_grad for p in policy.priors.parameters()))

    def test_baseline_matches_original_architecture(self):
        torch.manual_seed(123)
        policy = Policy(12, Config(), False)
        torch.manual_seed(123)
        original = torch.nn.Sequential(torch.nn.Linear(14, 128), torch.nn.ReLU(),
                    torch.nn.Linear(128, 128), torch.nn.ReLU(), torch.nn.Linear(128, 13))
        x = torch.randn(8, 14)
        torch.testing.assert_close(policy(x)[:, 0], original(x))

    def test_end_to_end_and_reproducibility(self):
        with tempfile.TemporaryDirectory() as folder:
            first = run_comparison(self.data, 'synthetic', (0,), self.cfg,
                                   Path(folder) / 'a', verbose=False)
            second = run_comparison(self.data, 'synthetic', (0,), self.cfg,
                                    Path(folder) / 'b', verbose=False)
            self.assertEqual(set(first['summary'].method), {'Random', 'TB-GFN', 'TS-GFN'})
            self.assertEqual(len(first['samples']), 48)
            self.assertEqual(set(first['history'].step), {0, 2, 3})
            self.assertTrue(np.isfinite(first['samples'].utility).all())
            np.testing.assert_allclose(first['samples'].utility, second['samples'].utility)
            trained = first['summary'].query('method != "Random"')
            self.assertTrue((trained.reward_evals == 24).all())
            self.assertTrue((trained.diagnostic_reward_evals == 56).all())
            from model.ts_gfn import plot_comparison
            import matplotlib
            matplotlib.use('Agg')
            fig = plot_comparison(first)
            fig.savefig(Path(folder) / 'plot.png')
            import matplotlib.pyplot as plt
            plt.close(fig)
            with self.assertRaises(FileExistsError):
                run_comparison(self.data, 'synthetic', (0,), self.cfg, Path(folder) / 'a')

    def test_missing_active_forward_return_rejected(self):
        from model.ts_gfn import validate_snapshot
        self.snap['fwd'][0] = np.nan
        with self.assertRaises(ValueError):
            validate_snapshot(self.snap)


if __name__ == '__main__':
    unittest.main()
