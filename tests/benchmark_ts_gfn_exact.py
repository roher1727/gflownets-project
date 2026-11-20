from pathlib import Path
import sys
from datetime import datetime
# Make direct execution from tests/ resolve the repository's model package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.ts_gfn import Config, run_comparison
from model.ts_gfn_exact import SmallSyntheticData

if __name__ == '__main__':
    root = Path('results') / f'exact_init_ablation_{datetime.now():%Y%m%d_%H%M%S_%f}'
    for count, label in [(0, 'zero_init'), (256, 'warm_start')]:
        result = run_comparison(
            SmallSyntheticData(), 'synthetic', (0, 1),
            Config(steps=300, batch_size=64, eval_every=100, eval_samples=512,
                   probe_samples=64, calibration_samples=count),
            root / label, exact=True,
        )
        print(label)
        print(result['summary'].query('method != "Random"')[
            ['method', 'seed', 'exact_target_tv', 'reward_evals']])
