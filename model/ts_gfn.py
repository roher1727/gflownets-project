#Based on Rector-Brooks et al. (2023), https://arxiv.org/abs/2306.17693.
#Shared trunk, bootstrapped output heads, frozen randomized prior networks,
#1 head/complete trajectory + the environment's shared backward policy.
#No market forecasting: each run trains and evaluates on the SAME snapshot.

from dataclasses import asdict, dataclass
from pathlib import Path
import json
import platform
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from model.env import K, MAX_NAME, MAX_SECTOR, PortfolioEnv
from model.reward import log_reward, utility


@dataclass(frozen=True)
class Config:
    steps: int = 1500
    batch_size: int = 64
    hidden: int = 128
    heads: int = 5
    bootstrap_p: float = 0.5
    prior_scale: float = 1.0
    prior_hidden: int = 32
    beta: float = 8.0
    lam_cvar: float = 20.0
    lam_hhi: float = 10.0
    lr: float = 1e-3
    logz_lr: float = 0.1
    eval_every: int = 250
    eval_samples: int = 2000
    probe_samples: int = 256
    calibration_samples: int = 256
    early_steps: tuple = (10, 25, 50, 100, 150, 200)

    def __post_init__(self):
        for name in ('steps', 'batch_size', 'hidden', 'heads', 'prior_hidden',
                     'eval_every', 'eval_samples', 'probe_samples'):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError(f'{name} must be a positive integer')
        if not isinstance(self.calibration_samples, int) or self.calibration_samples < 0:
            raise ValueError('calibration_samples must be a nonnegative integer')
        if any(not isinstance(step, int) or step < 1 for step in self.early_steps):
            raise ValueError('early_steps must contain positive integers')
        if not 0 < self.bootstrap_p <= 1:
            raise ValueError('bootstrap_p must be in (0, 1]')
        for name in ('prior_scale', 'beta', 'lam_cvar', 'lam_hhi', 'lr', 'logz_lr'):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        if self.beta == 0 or self.lr == 0 or self.logz_lr == 0:
            raise ValueError('beta and learning rates must be positive')


class Policy(nn.Module):
    def __init__(self, n_assets, cfg, thompson=False):
        super().__init__()
        self.n_heads = cfg.heads if thompson else 1
        self.n_actions = n_assets + 1
        self.trunk = nn.Sequential(
            nn.Linear(n_assets + 2, cfg.hidden), nn.ReLU(),
            nn.Linear(cfg.hidden, cfg.hidden), nn.ReLU(),
        )
        self.output = nn.Linear(cfg.hidden, self.n_heads * self.n_actions)
        self.prior_scale = cfg.prior_scale if thompson else 0.0
        self.priors = nn.ModuleList()
        if thompson and self.prior_scale:
            for _ in range(self.n_heads):
                prior = nn.Sequential(
                    nn.Linear(n_assets + 2, cfg.prior_hidden), nn.ReLU(),
                    nn.Linear(cfg.prior_hidden, self.n_actions),
                )
                prior.requires_grad_(False)
                self.priors.append(prior)
        # One partition function: all heads target the same reward and backward law.
        self.logZ = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        logits = self.output(self.trunk(x)).reshape(
            *x.shape[:-1], self.n_heads, self.n_actions
        )
        if len(self.priors):
            with torch.no_grad():
                prior = torch.stack([p(x) for p in self.priors], dim=-2)
            logits = logits + self.prior_scale * prior
        return logits


@torch.no_grad()
def rollout(env, policy, batch_size, random=False):
    #Store complete trajectories; a sampled head stays fixed for all K steps.
    state = env.reset(batch_size)
    heads = (torch.zeros(batch_size, dtype=torch.long) if random or policy.n_heads == 1
             else torch.randint(policy.n_heads, (batch_size,)))
    rows = torch.arange(batch_size)
    xs, masks, actions = [], [], []
    log_pb = torch.zeros(batch_size)
    for t in range(K):
        x = torch.cat([state.float() / K, torch.full((batch_size, 1), t / K)], dim=1)
        mask = env.mask(state)
        logits = torch.zeros_like(state, dtype=torch.float32) if random else policy(x)[rows, heads]
        probs = logits.masked_fill(~mask, -torch.inf).softmax(dim=-1)
        action = torch.multinomial(probs, 1).squeeze(1)
        xs.append(x)
        masks.append(mask)
        actions.append(action)
        state = env.step(state, action)
        log_pb += env.log_pb(state)
    return {'x': torch.stack(xs, dim=1), 'mask': torch.stack(masks, dim=1),
            'action': torch.stack(actions, dim=1), 'log_pb': log_pb,
            'state': state, 'head': heads}


def tb_residual(policy, trajectory, log_r):
    #Re-score every sampled trajectory under EVERY head (off-policy TB).
    logits = policy(trajectory['x'])  # B, K, H, A
    log_probs = logits.masked_fill(~trajectory['mask'].unsqueeze(2), -torch.inf).log_softmax(-1)
    index = trajectory['action'][:, :, None, None].expand(-1, -1, policy.n_heads, 1)
    log_pf = log_probs.gather(-1, index).squeeze(-1).sum(dim=1)
    return policy.logZ + log_pf - log_r[:, None] - trajectory['log_pb'][:, None]



@torch.no_grad()
def head_disagreement(policy, trajectory):
    #Mean Jensen-Shannon disagreement among masked action laws (nats).

    #All heads are evaluated at the same fixed probe states. 0 for 1 head
    
    logits = policy(trajectory['x'])
    probs = logits.masked_fill(~trajectory['mask'].unsqueeze(2), -torch.inf).softmax(-1)
    mixture = probs.mean(dim=2, keepdim=True)
    js = (probs * (probs.clamp_min(1e-30).log() - mixture.clamp_min(1e-30).log())).sum(-1)
    return float(js.mean().clamp_min(0))


class DiscoveryTracker:
    #Track actual TRAINING samples only, excluding all diagnostics.
    def __init__(self, threshold):
        self.threshold = threshold
        self.seen = set()
        self.good = set()
        self.best = -float('inf')

    def update(self, states, utilities):
        for state, value in zip(states.tolist(), utilities.tolist()):
            key = tuple(state)
            self.seen.add(key)
            if value > self.threshold:
                self.good.add(key)
            self.best = max(self.best, value)

    def summary(self):
        return dict(train_unique=len(self.seen), train_good_unique=len(self.good),
                    train_best_utility=self.best if self.seen else np.nan)



@torch.no_grad()
def prepare_calibration(env, snapshot, cfg):
    #Separate common trajectories to initialize the scalar normalizer only.
    if cfg.calibration_samples == 0:
        return None
    trajectory = rollout(env, None, cfg.calibration_samples, random=True)
    u = utility(env.weights(trajectory['state']), snapshot,
                lam_cvar=cfg.lam_cvar, lam_hhi=cfg.lam_hhi)
    return trajectory, log_reward(u, cfg.beta)


@torch.no_grad()
def warm_start_normalizer(policy, calibration):
    #Exactly minimize the calibration-batch TB loss over the scalar logZ.
    #logZ <- logZ - mean(TB residual) with policy parameters held fixed.
    #This is an initial least-squares fit to the calibration data not a full gradient descent
    #estimate. Both methods use the same rule and common calibration data.
    #The target reward law is unchanged; logZ remains trainable afterwards.
    
    if calibration is None:
        return {'initial_logz': float(policy.logZ), 'calibration_tb_before': np.nan,
                'calibration_tb_after': np.nan}
    trajectory, log_r = calibration
    residual = tb_residual(policy, trajectory, log_r)
    if not torch.isfinite(residual).all():
        raise FloatingPointError('Non-finite normalizer calibration residual')
    policy.logZ.sub_(residual.mean())
    return {'initial_logz': float(policy.logZ),
            'calibration_tb_before': float(residual.square().mean()),
            'calibration_tb_after': float((residual - residual.mean()).square().mean())}


def validate_snapshot(snapshot):
    active = np.asarray(snapshot['M'], dtype=bool)
    fwd = np.asarray(snapshot['fwd'])
    if not np.isfinite(fwd[active]).all():
        raise ValueError('Missing forward returns for tradable assets. Select a complete historical snapshot.')
    for key in ('X', 'Sigma', 'rf'):
        if not np.isfinite(np.asarray(snapshot[key])).all():
            raise ValueError(f'Non-finite snapshot values: {key}')


@torch.no_grad()
def metrics(env, trajectory, snapshot, cfg):
    state = trajectory['state']
    w = env.weights(state)
    # Fail loudly if any sampled portfolio violates the repository's constraints.
    if not bool((state.sum(1) == K).all()):
        raise AssertionError('Incomplete portfolio')
    if not bool((state[:, :-1] <= MAX_NAME).all()):
        raise AssertionError('Name cap violated')
    if not bool((state[:, :-1].float() @ env.onehot <= MAX_SECTOR).all()):
        raise AssertionError('Sector cap violated')
    if not bool((state[:, :-1][:, ~env.M] == 0).all()):
        raise AssertionError('Untradable asset allocated')
    score = utility(w, snapshot, lam_cvar=0, lam_hhi=0)
    cvar = score - utility(w, snapshot, lam_cvar=1, lam_hhi=0)
    u = utility(w, snapshot, lam_cvar=cfg.lam_cvar, lam_hhi=cfg.lam_hhi)
    frame = pd.DataFrame({
        'utility': u.numpy(), 'sharpe_like': score.numpy(),
        'cvar_pct': 100 * cvar.numpy(), 'hhi': w.square().sum(1).numpy(),
        'holdings': (w[:, :-1] > 0).sum(1).numpy(), 'cash_pct': 100 * w[:, -1].numpy(),
    })
    summary = frame.mean().to_dict()
    summary['utility_mc_se'] = float(frame.utility.std(ddof=1) / np.sqrt(len(frame))) if len(frame) > 1 else np.nan
    summary['unique_pct'] = 100 * len(torch.unique(state, dim=0)) / len(state)
    # Mean pairwise L1 distance, across a deterministic subset of at most 256 samples.
    # TV distance = L1/2, on [0,1]. Exact duplicates are only one aspect of diversity.
    subset = w[:256]
    summary['mean_pairwise_tv'] = (float(torch.pdist(subset, p=1).mean() / 2)
                                   if len(subset) > 1 else 0.0)
    summary['clipped_pct'] = float((u.abs() > 5).float().mean() * 100)
    return frame, summary, w


def fit(env, snapshot, cfg, seed, thompson, probe, probe_log_r, verbose=True,
        discovery_threshold=None, exact_reference=None, calibration_data=None, calibration_evals=0):
    torch.manual_seed(seed)
    policy = Policy(env.N, cfg, thompson)
    normalizer_start = time.perf_counter()
    calibration_stats = warm_start_normalizer(policy, calibration_data)
    normalizer_seconds = time.perf_counter() - normalizer_start
    params = [p for name, p in policy.named_parameters() if name != 'logZ' and p.requires_grad]
    opt = torch.optim.Adam([{'params': params, 'lr': cfg.lr},
                            {'params': [policy.logZ], 'lr': cfg.logz_lr}])
    history, recent_losses = [], []
    training_seconds = normalizer_seconds
    label = 'TS-GFN' if thompson else 'TB-GFN'
    if discovery_threshold is None:
        discovery_threshold = float((probe_log_r / cfg.beta).quantile(.9))
    tracker = DiscoveryTracker(discovery_threshold)
    acted = torch.zeros(policy.n_heads, dtype=torch.long)
    bootstrapped = torch.zeros(policy.n_heads, dtype=torch.long)
    # A local generator stops bootstrap-mask draws from perturbing rollout RNG.
    bootstrap_rng = torch.Generator().manual_seed(4_000_000 + seed)

    def evaluate(step):
        # Diagnostics must not change training RNG or consume its trajectory budget.
        with torch.random.fork_rng(), torch.no_grad():
            torch.manual_seed(1_000_000 + seed)
            trajectory = rollout(env, policy, cfg.eval_samples)
            frame, stats, weights = metrics(env, trajectory, snapshot, cfg)
            probe_loss = float(tb_residual(policy, probe, probe_log_r).square().mean())
            disagreement = head_disagreement(policy, probe)
            extra = exact_reference.evaluate(policy) if exact_reference is not None else {}
        row = dict(step=step, reward_evals=calibration_evals + step * cfg.batch_size,
                   training_step_reward_evals=step * cfg.batch_size, calibration_reward_evals=calibration_evals,
                   train_seconds=training_seconds, probe_tb_loss=probe_loss,
                   train_tb_loss=float(np.mean(recent_losses)) if recent_losses else np.nan,
                   head_js_nats=disagreement,
                   head_rollouts_min=int(acted.min()), head_rollouts_max=int(acted.max()),
                   head_bootstrap_min=int(bootstrapped.min()), head_bootstrap_max=int(bootstrapped.max()),
                   **calibration_stats, **tracker.summary(), **extra, **stats)
        history.append(row)
        if verbose:
            print(f'{label} seed={seed} step={step}/{cfg.steps} '
                  f'U={stats["utility"]:.4f} probe_TB={probe_loss:.3f} '
                  f'train_s={training_seconds:.1f}', flush=True)
        return frame, weights

    evaluate(0)
    for step in range(1, cfg.steps + 1):
        start = time.perf_counter()
        trajectory = rollout(env, policy, cfg.batch_size)
        with torch.no_grad():
            u = utility(env.weights(trajectory['state']), snapshot,
                        lam_cvar=cfg.lam_cvar, lam_hhi=cfg.lam_hhi)
            log_r = log_reward(u, cfg.beta)
        tracker.update(trajectory['state'], u)
        acted += torch.bincount(trajectory['head'], minlength=policy.n_heads)
        residual = tb_residual(policy, trajectory, log_r)
        bootstrap = (torch.rand(residual.shape, generator=bootstrap_rng) < cfg.bootstrap_p if thompson
                     else torch.ones_like(residual, dtype=torch.bool))
        bootstrapped += bootstrap.sum(dim=0)
        opt.zero_grad(set_to_none=True)
        if bootstrap.any():
            loss = residual[bootstrap].square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite training loss')
            loss.backward()
            opt.step()
            recent_losses.append(float(loss.detach()))
        training_seconds += time.perf_counter() - start
        if step in cfg.early_steps or step % cfg.eval_every == 0 or step == cfg.steps:
            frame, weights = evaluate(step)
            recent_losses.clear()
    return policy, pd.DataFrame(history), frame, weights


def run_comparison(data=None, date='2024-06-28', seeds=(0, 1, 2), cfg=None,
                   out_dir='results/ts_gfn', threads=1, verbose=True, exact=False):
    #Sequential CPU runs with equal training trajectories, not equal compute.

    #Exports per-seed metrics, per-portfolio metrics, checkpoint histories,
    #allocations, model checkpoints and configuration. No existing scripts change.
    #Use a NEW output directory per experiment; accidental overwrite is rejected.
    
    cfg = cfg or Config()
    seeds = tuple(int(s) for s in seeds)
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise ValueError('Provide unique nonnegative seeds')
    if threads < 1:
        raise ValueError('threads must be positive')
    if data is None:
        from pipeline.loader import EnergyData
        data = EnergyData(horizon=20)
    if data.horizon != 20:
        raise ValueError('This comparison matches the existing 20-day reward; use horizon=20')
    snapshot = data.snapshot(date)
    validate_snapshot(snapshot)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    old_threads = torch.get_num_threads()
    summaries, histories, samples, allocations = [], [], [], []
    metadata = {'date': date, 'seeds': seeds, 'config': asdict(cfg), 'threads': threads,
                'python': platform.python_version(), 'torch': str(torch.__version__),
                'numpy': np.__version__, 'platform': platform.platform(),
                'tickers': list(data.tickers), 'in_sample': True,
                'ts_evaluation': 'uniform head per complete trajectory',
                'budget': 'equal training reward evaluations; diagnostics reported separately',
                'implementation_version': 2, 'exact_small_universe_check': exact}
    (out / 'config.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    try:
        torch.set_num_threads(threads)
        with torch.random.fork_rng():
            env = PortfolioEnv(data.sectors, snapshot['M'])
            reference = None
            if exact:
                from model.ts_gfn_exact import ExactReference
                reference = ExactReference(env, snapshot, cfg)
                reference.table(data.tickers).to_csv(out / 'exact_target.csv', index=False)
            for seed in seeds:
                torch.manual_seed(2_000_000 + seed)
                baseline = rollout(env, None, cfg.eval_samples, random=True)
                base_frame, base_stats, base_w = metrics(env, baseline, snapshot, cfg)
                threshold = float(base_frame.utility.quantile(.9))
                torch.manual_seed(3_000_000 + seed)
                probe = rollout(env, None, cfg.probe_samples, random=True)
                probe_log_r = log_reward(utility(env.weights(probe['state']), snapshot,
                    lam_cvar=cfg.lam_cvar, lam_hhi=cfg.lam_hhi), cfg.beta)
                summaries.append(dict(method='Random', seed=seed, train_seconds=0.0,
                    reward_evals=0, diagnostic_reward_evals=cfg.eval_samples,
                    above_random_p90_pct=100 * float((base_frame.utility > threshold).mean()),
                    **base_stats))
                samples.append(base_frame.assign(method='Random', seed=seed))
                allocations.append(pd.DataFrame({'ticker': list(data.tickers) + ['Cash'],
                    'weight': base_w.mean(0).numpy(), 'method': 'Random', 'seed': seed}))
                calibration_start = time.perf_counter()
                torch.manual_seed(5_000_000 + seed)
                calibration = prepare_calibration(env, snapshot, cfg)
                calibration_seconds = time.perf_counter() - calibration_start
                # Alternate ordering to reduce systematic timing bias.
                order = (False, True) if seed % 2 == 0 else (True, False)
                for thompson in order:
                    method = 'TS-GFN' if thompson else 'TB-GFN'
                    start = time.perf_counter()
                    policy, hist, frame, weights = fit(env, snapshot, cfg, seed, thompson,
                                                      probe, probe_log_r, verbose,
                                                      discovery_threshold=threshold, exact_reference=reference,
                                                      calibration_data=calibration,
                                                      calibration_evals=cfg.calibration_samples)
                    elapsed = time.perf_counter() - start + calibration_seconds
                    hist["train_seconds"] += calibration_seconds
                    row = hist.iloc[-1].to_dict()
                    row.update(method=method, seed=seed, wall_seconds=elapsed,
                        discovery_threshold=threshold,
                        exact_reference_reward_evals=(len(reference.states) if reference is not None else 0),
                        trainable_parameters=sum(p.numel() for p in policy.parameters() if p.requires_grad),
                        diagnostic_reward_evals=len(hist) * cfg.eval_samples + cfg.probe_samples,
                        above_random_p90_pct=100 * float((frame.utility > threshold).mean()))
                    summaries.append(row)
                    histories.append(hist.assign(method=method, seed=seed))
                    samples.append(frame.assign(method=method, seed=seed))
                    allocations.append(pd.DataFrame({'ticker': list(data.tickers) + ['Cash'],
                        'weight': weights.mean(0).numpy(), 'method': method, 'seed': seed}))
                    torch.save({'state_dict': policy.state_dict(), 'config': asdict(cfg),
                                'n_assets': env.N, 'thompson': thompson, 'date': date,
                                'seed': seed, 'tickers': list(data.tickers)},
                               out / f'{method}_seed{seed}.pt')
                    # Save each completed run so long experiments retain partial results.
                    for filename, rows in [('summary', summaries), ('history', histories),
                                           ('samples', samples), ('allocations', allocations)]:
                        table = pd.DataFrame(rows) if filename == 'summary' else pd.concat(rows, ignore_index=True)
                        table.to_csv(out / f'{filename}.csv', index=False)
    finally:
        torch.set_num_threads(old_threads)
    return load_results(out)


def load_results(out_dir):
    out = Path(out_dir)
    return {name: pd.read_csv(out / f'{name}.csv')
            for name in ('summary', 'history', 'samples', 'allocations')}


def plot_comparison(result):
    """Mean +/- one training-seed SD; bands are NOT confidence intervals."""
    import matplotlib.pyplot as plt
    history, summary = result['history'], result['summary']
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    panels = [('reward_evals', 'utility', 'Utility vs training reward evaluations'),
              ('reward_evals', 'probe_tb_loss', 'TB residual on fixed random probe'),
              ('train_seconds', 'utility', 'Utility vs training time'),
              ('reward_evals', 'mean_pairwise_tv', 'Allocation diversity (mean pairwise TV)')]
    for ax, (x, y, title) in zip(axes.flat, panels):
        for method, group in history.groupby('method'):
            agg = group.groupby('step')[[x, y]].mean()
            sd = group.groupby('step')[y].std().fillna(0)
            ax.plot(agg[x], agg[y], label=method)
            if y != 'probe_tb_loss':
                ax.fill_between(agg[x], agg[y] - sd, agg[y] + sd, alpha=.15)
        if y == 'utility':
            ax.axhline(summary.loc[summary.method == 'Random', 'utility'].mean(),
                       color='gray', linestyle='--', label='Random baseline')
        if y == 'probe_tb_loss':
            ax.set_yscale('log')  # No uncertainty band on log loss if it crosses zero.
        ax.set(title=title, xlabel=x, ylabel=y)
        ax.grid(alpha=.2)
        ax.legend()
    fig.suptitle('In-sample comparison; bands show +/- 1 SD across training seeds')
    fig.tight_layout()
    return fig


def plot_diagnostics(result):
    """Early learning, head disagreement, discovery and paired utility differences."""
    import matplotlib.pyplot as plt
    h = result['history']
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    specifications = [
        ('utility', 'Early learning: first 200 updates'),
        ('head_js_nats', 'Head disagreement on common probe states'),
        ('train_good_unique', 'Distinct training portfolios above random p90'),
        ('train_best_utility', 'Best utility discovered during training'),
        ('probe_tb_loss', 'Common-probe TB residual'),
    ]
    for ax, (metric, title) in zip(axes.flat, specifications):
        for method, group in h.groupby('method'):
            if metric == 'utility':
                group = group[group.step <= 200]
            means = group.groupby('step')[['reward_evals', metric]].mean()
            sd = group.groupby('step')[metric].std().fillna(0)
            ax.plot(means.reward_evals, means[metric], label=method)
            if metric != 'probe_tb_loss':
                ax.fill_between(means.reward_evals, means[metric] - sd, means[metric] + sd, alpha=.15)
        if metric == 'probe_tb_loss':
            ax.set_yscale('log')
        ax.set(title=title, xlabel='Training reward evaluations', ylabel=metric)
        ax.legend()
        ax.grid(alpha=.2)
    wide = h.pivot(index=['seed', 'step', 'reward_evals'], columns='method', values='utility')
    delta = (wide['TS-GFN'] - wide['TB-GFN']).rename('delta').reset_index()
    group = delta.groupby('step')
    mean = group[['reward_evals', 'delta']].mean()
    sd = group.delta.std().fillna(0)
    ax = axes.flat[-1]
    ax.plot(mean.reward_evals, mean.delta, color='purple')
    ax.fill_between(mean.reward_evals, mean.delta - sd, mean.delta + sd, color='purple', alpha=.15)
    ax.axhline(0, color='gray', linestyle='--')
    ax.set(title='Paired utility difference: TS minus TB', xlabel='Training reward evaluations', ylabel='Utility difference')
    ax.grid(alpha=.2)
    fig.suptitle('In-sample diagnostics; bands are +/- 1 seed SD, not confidence intervals')
    fig.tight_layout()
    return fig
