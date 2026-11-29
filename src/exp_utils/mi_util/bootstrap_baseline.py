"""
Two-sample bootstrap-t on the fixed DI classifier's test scores.
"""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.stats import ttest_ind

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from exp_utils.config_util.attack_config import attack_args
from exp_utils.dataset_process_util.meta_feature_manager import create_loader
from main_ttest import process_features


def bootstrap_statistics(scores, seed):
    values = scores.astype(np.float64)
    centered = values - values.mean(axis=1, keepdims=True) + values.mean()
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, values.shape[1], size=(999, 2, values.shape[1]))
    samples = centered[np.arange(2)[None, :, None], indices]
    statistics = ttest_ind(samples[:, 0], samples[:, 1], axis=1,
                          equal_var=False, alternative='greater').statistic
    if not np.isfinite(statistics).all():
        raise ValueError('Non-finite bootstrap statistic')
    return statistics


def run(args):
    torch.set_num_threads(1)
    if args.dataset_total_num != 1000 or args.split_times != 100:
        raise ValueError('Bootstrap comparison requires 1,000-image pairs and 100 splits')
    root = Path(args.output_root) / 'experiments/calibration_baselines'
    output = root / 'bootstrap'
    output.mkdir(exist_ok=True)
    loader = create_loader()
    protocol = dict(global_seed=args.global_seed, 
                    resamples=999, 
                    alpha=.001,
                    method='two-sample bootstrap-t, recentered to the pooled mean',
                    unit='one processed test score per image, sampled within each side',
                    conditioning='fixed classifier and test preprocessing, not a full DI refit',
                    decision='(1 + count(T_boot >= T_observed)) / 1000 <= alpha',
                    scope='approximate equal-score-mean test, not an exact randomization test',
                    feature_root=str(Path(loader.feature_output_dir).resolve()),
                    torch_version=torch.__version__, numpy_version=np.__version__)
    destination = output / f'{args.model_name}.npz'
    if destination.exists():
        with np.load(destination) as saved:
            if json.loads(str(saved['protocol'])) != protocol:
                raise ValueError('Bootstrap inputs changed: use a new output root')
        return
    keys = json.loads((root / 'cache/images.json').read_text())
    arrays = {'protocol': np.array(json.dumps(protocol))}
    with np.load(root / 'permutation' / f'{args.model_name}.npz') as saved:
        for condition in ['exchangeable_null', 'shifted_null', 'target']:
            pair = saved[condition + '_pairs']
            a, b = [torch.stack([loader.get_feature_by_original_index(*keys[int(i)])
                                 for i in side]) for side in pair]
            predictions, statistics = [], []
            observed = saved[condition + '_observed']
            for trial in range(100):
                split = torch.randperm(1000, generator=torch.Generator().manual_seed(trial))[500:]
                features = process_features(a[split], b[split])
                weight = torch.from_numpy(saved[condition + '_weights'][trial])
                bias = float(saved[condition + '_bias'][trial])
                scores = np.stack([torch.sigmoid(group @ weight + bias).numpy()
                                   for group in [features[0], features[2]]])
                t = ttest_ind(*scores, equal_var=False, alternative='greater').statistic
                if not np.isclose(t, observed[trial], atol=1e-4, rtol=1e-5):
                    raise ValueError(f'Original statistic mismatch: {condition} {trial}')
                predictions.append(scores)
                statistics.append(bootstrap_statistics(scores, args.global_seed + trial))
            arrays[condition + '_scores'] = np.array(predictions)
            arrays[condition + '_statistics'] = np.array(statistics)
            arrays[condition + '_observed'] = observed
            arrays[condition + '_pvalues'] = (1 + (np.array(statistics) >= observed[:, None]).sum(1)) / 1000
            print(f'{args.model_name}: bootstrap {condition} complete', flush=True)
    pending = destination.with_suffix('.partial')
    with pending.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    pending.replace(destination)


def export(output_root):
    root = Path(output_root) / 'experiments/calibration_baselines'
    rows = []
    for path in sorted((root / 'bootstrap').glob('*.npz')):
        with np.load(path) as saved:
            for condition in ['exchangeable_null', 'shifted_null', 'target']:
                decision = saved[condition + '_pvalues'] <= .001
                rows.append(dict(model=path.stem, 
                                 condition=condition, 
                                 method='bootstrap_t',
                                 rejections=int(decision.sum()), trials=len(decision),
                                 rejection_rate=float(decision.mean())))
    with (root / 'bootstrap_summary.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    run(attack_args)
    export(attack_args.output_root)
