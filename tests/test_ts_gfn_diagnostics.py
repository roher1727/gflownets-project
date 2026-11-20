import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from torch import nn

from model.env import K, PortfolioEnv
from model.ts_gfn import (Config, Policy, rollout, head_disagreement, DiscoveryTracker,
                          run_comparison, plot_diagnostics)
from model.ts_gfn_exact import ExactReference, SmallSyntheticData


class ExactOracle(nn.Module):
    #Construct a forward law from terminal reward and the known backward law.
    def __init__(self, ref):
        super().__init__()
        self.n_heads = 1
        self.logZ = torch.tensor(ref.logZ)
        self.logits = {}
        flows = ref.target.clone()
        for t in range(K - 1, -1, -1):
            child_parents = (ref.layers[t + 1] > 0).sum(1).double()
            edge = flows[ref.indices[t]] / child_parents[ref.indices[t]]
            edge = edge * ref.masks[t]
            flows = edge.sum(1)
            probs = edge / flows[:, None]
            for state, prob in zip(ref.layers[t].tolist(), probs):
                self.logits[tuple(state)] = prob.log()

    def forward(self, x):
        states = torch.round(x[:, :-1] * K).long().tolist()
        return torch.stack([self.logits[tuple(s)] for s in states])[:, None, :]


class TestDiagnostics(unittest.TestCase):
    def setUp(self):
        self.old = torch.get_num_threads()
        torch.set_num_threads(1)
        self.data = SmallSyntheticData()
        self.snap = self.data.snapshot('synthetic')
        self.env = PortfolioEnv(self.data.sectors, self.snap['M'])
        self.cfg = Config(steps=12, batch_size=8, hidden=16, heads=3, prior_hidden=8,
                          eval_samples=24, probe_samples=8, eval_every=12)

    def tearDown(self):
        torch.set_num_threads(self.old)

    def test_exact_distribution_against_known_oracle(self):
        ref = ExactReference(self.env, self.snap, self.cfg)
        self.assertEqual(len(ref.states), 64)
        oracle = ExactOracle(ref)
        stats = ref.evaluate(oracle)
        self.assertLess(stats['exact_target_tv'], 1e-12)
        self.assertAlmostEqual(stats['exact_model_utility'], ref.target_utility, places=10)
        policy = Policy(3, self.cfg, True)
        p = ref.terminal_probabilities(policy)
        torch.testing.assert_close(p.sum(0), torch.ones(3, dtype=torch.float64))
        self.assertTrue(0 <= ref.evaluate(policy)['exact_target_tv'] <= 1)

    def test_head_stays_fixed_for_complete_trajectory(self):
        class DeterministicHeads:
            n_heads = 2
            def __call__(self, x):
                logits = torch.full((len(x), 2, 4), -1e6)
                logits[:, :, -1] = 0
                logits[:, 0, 0] = 1e6
                logits[:, 1, 1] = 1e6
                return logits
        trajectory = rollout(self.env, DeterministicHeads(), 100)
        for state, head in zip(trajectory['state'], trajectory['head']):
            self.assertEqual(state[head].item(), 3)
            self.assertEqual(state[-1].item(), 17)
            self.assertEqual(state.sum().item(), 20)

    def test_disagreement_and_unique_discovery(self):
        probe = rollout(self.env, None, 8, random=True)
        self.assertEqual(head_disagreement(Policy(3, self.cfg, False), probe), 0)
        self.assertGreater(head_disagreement(Policy(3, self.cfg, True), probe), 0)
        tracker = DiscoveryTracker(0)
        tracker.update(torch.tensor([[1, 2], [1, 2], [2, 1]]), torch.tensor([1., 1., -1.]))
        self.assertEqual(tracker.summary()['train_unique'], 2)
        self.assertEqual(tracker.summary()['train_good_unique'], 1)
        self.assertEqual(tracker.summary()['train_best_utility'], 1)

    def test_normalizer_calibration(self):
        from model.ts_gfn import prepare_calibration, warm_start_normalizer, tb_residual
        calibration = prepare_calibration(self.env, self.snap, self.cfg)
        policy = Policy(3, self.cfg, True)
        params = {n: p.detach().clone() for n, p in policy.named_parameters() if n != 'logZ'}
        stats = warm_start_normalizer(policy, calibration)
        self.assertLessEqual(stats['calibration_tb_after'], stats['calibration_tb_before'])
        self.assertLess(abs(float(tb_residual(policy, *calibration).mean().detach())), 1e-4)
        for name, p in policy.named_parameters():
            if name != 'logZ':
                torch.testing.assert_close(p, params[name])
        self.assertIsNone(prepare_calibration(self.env, self.snap, Config(calibration_samples=0)))
        # A one-terminal environment gives the exact logZ with no policy ambiguity.
        snapshot = self.snap.copy()
        snapshot['M'] = np.zeros(3, dtype=bool)
        env = PortfolioEnv(self.data.sectors, snapshot['M'])
        reference = ExactReference(env, snapshot, self.cfg)
        estimate = warm_start_normalizer(policy, prepare_calibration(env, snapshot, self.cfg))
        self.assertAlmostEqual(estimate['initial_logz'], reference.logZ, places=5)

    def test_outputs_and_plot(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / 'run'
            r = run_comparison(self.data, 'synthetic', (0,), self.cfg, out, verbose=False, exact=True)
            self.assertEqual(set(r['history'].step), {0, 10, 12})
            self.assertTrue((r['history'].head_js_nats >= 0).all())
            self.assertTrue((r['history'].exact_target_tv <= 1).all())
            self.assertTrue((r['history'].exact_target_tv >= 0).all())
            self.assertTrue((out / 'exact_target.csv').exists())
            final = r['summary'].query('method == "TS-GFN"').iloc[0]
            self.assertEqual(final.calibration_reward_evals, self.cfg.calibration_samples)
            self.assertEqual(final.reward_evals, self.cfg.calibration_samples + self.cfg.steps * self.cfg.batch_size)
            self.assertTrue(np.isfinite(final.initial_logz))
            self.assertLessEqual(final.train_unique, self.cfg.steps * self.cfg.batch_size)
            import matplotlib
            matplotlib.use('Agg')
            fig = plot_diagnostics(r)
            fig.savefig(Path(folder) / 'diagnostics.png')
            import matplotlib.pyplot as plt
            plt.close(fig)
            # Refuse expensive exact enumeration on the full-sized universe.
            from test_ts_gfn import SyntheticData
            larger = SyntheticData()
            env = PortfolioEnv(larger.sectors, larger.snapshot('synthetic')['M'])
            with self.assertRaises(ValueError):
                ExactReference(env, larger.snapshot('synthetic'), self.cfg)


if __name__ == '__main__':
    unittest.main()
