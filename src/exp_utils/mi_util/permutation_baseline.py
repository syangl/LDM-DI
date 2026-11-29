"""
Conditional test-sample permutation comparison using cached MIA features.
"""
import contextlib
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.stats import ttest_ind, norm

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from exp_utils.config_util.attack_config import attack_args
from exp_utils.dataset_process_util.meta_feature_manager import create_loader
from exp_utils.mi_util.calibration_baselines import PairLoader
from main_ttest import process_single_pair, feature_norm


def permutation_statistics(features, weight, bias, indices):
    groups = features[indices].reshape(len(indices), 2, 500, 17)
    lower, upper = torch.quantile(groups, torch.tensor([.025, .975]), dim=2, keepdim=True)
    means = groups.mean(dim=2, keepdim=True)
    groups = torch.where((groups < lower) | (groups > upper), means, groups)
    scores = torch.sigmoid(groups @ weight + bias).numpy()
    statistics = ttest_ind(scores[:, 0], scores[:, 1], axis=1, equal_var=False,
                          alternative='greater').statistic
    if not np.isfinite(statistics).all():
        raise ValueError('Non-finite permutation statistic')
    return statistics


def run(args):
    torch.set_num_threads(1)
    if args.dataset_total_num != 1000 or args.split_times != 100:
        raise ValueError('Permutation comparison requires 1,000-image pairs and 100 splits')
    root = Path(args.output_root) / 'experiments/calibration_baselines/cache'
    output = root.parent / 'permutation'
    output.mkdir(exist_ok=True)
    target = 'commoncatalog_cc_by_sa' if args.model_name == 'commoncanvas-s-c' else 'laion_aesthetics_v2_5p0'
    with np.load(root / 'pairs.npz') as saved:
        pairs = {'shifted_null': saved['evaluation'][0],
                 'target': np.stack([saved[target], saved['reference_' + target]])}
    with np.load(root / 'development_random_pairs.npz') as saved:
        pairs['exchangeable_null'] = saved['pairs'][0]
    keys = json.loads((root / 'images.json').read_text())
    loader = create_loader()
    needed = set(np.concatenate(list(pairs.values())).flatten().tolist())
    features = {i: loader.get_feature_by_original_index(*keys[i]) for i in needed}
    pair_loader = PairLoader(features, pairs)
    reference = Path(args.main_results) if args.main_results else Path(args.output_root) / 'experiments/RQ3_calibration_performance'
    protocol = dict(global_seed=args.global_seed, 
                    permutations=999, 
                    alpha=.001,
                    decision='(1 + count(T_perm >= T_observed)) / 1000 <= alpha',
                    test='one-sided Welch, classifier fixed on disjoint training images',
                    preprocessing='pooled test normalization, group outliers recomputed per permutation',
                    exchangeable_null='first random development pair, chosen without outcomes',
                    scope='permutation validity requires exchangeability of test images',
                    feature_root=str(Path(loader.feature_output_dir).resolve()),
                    main_results=str(reference.resolve()), torch_version=torch.__version__,
                    numpy_version=np.__version__)
    destination = output / f'{args.model_name}.npz'
    if destination.exists():
        with np.load(destination) as saved:
            if json.loads(str(saved['protocol'])) != protocol:
                raise ValueError('Permutation inputs changed: use a new output root')
        return
    arrays = {'protocol': np.array(json.dumps(protocol))}
    for name, pair in pairs.items():
        a, b = pair_loader.load_dataset_pair_features('', '', name)
        if name == 'exchangeable_null':
            with open(os.devnull, 'w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                records, _ = process_single_pair(pair_loader, 
                                                 name, 
                                                 '', 
                                                 '', 
                                                 None, 
                                                 None, 
                                                 100, 
                                                 500,
                                                 seed=args.global_seed)
        else:
            original = 'holdhold' if name == 'shifted_null' else 'sushold'
        observed, permutations, weights, biases = [], [], [], []
        for trial in range(100):
            split = torch.randperm(1000, generator=torch.Generator().manual_seed(trial))[500:]
            if name == 'exchangeable_null':
                weight = torch.tensor(records[trial]['weights'])
                bias = torch.tensor(records[trial]['bias'])
                expected = records[trial]['t_statistic']
            else:
                path = reference / args.model_name / 'model' / f'pair_{original}' / f'model_{original}_{trial}.pt'
                state = torch.load(path, map_location='cpu', weights_only=True)
                weight, bias = state['0.weight'][0], state['0.bias'][0]
                with np.load(root / args.model_name / 'scns.npz') as saved:
                    expected = saved['original_holdhold' if name == 'shifted_null' else 'original_sushold'][trial]
            normalized = feature_norm(torch.cat([a[split], b[split]]))
            obs = permutation_statistics(normalized, weight, bias, torch.arange(1000)[None])[0]
            if not np.isclose(obs, expected, atol=1e-4, rtol=1e-5):
                raise ValueError(f'Original statistic mismatch: {name} {trial}: {obs} vs {expected}')
            generator = torch.Generator().manual_seed(args.global_seed + trial)
            null = []
            for start in range(0, 999, 32):
                indices = torch.stack([torch.randperm(1000, generator=generator)
                                       for _ in range(min(32, 999 - start))])
                null.extend(permutation_statistics(normalized, weight, bias, indices))
            observed.append(obs)
            permutations.append(null)
            weights.append(weight.numpy())
            biases.append(bias.item())
            if (trial + 1) % 20 == 0:
                print(f'{args.model_name}: {name} {trial + 1}/100', flush=True)
        arrays[name + '_observed'] = np.array(observed)
        arrays[name + '_permutations'] = np.array(permutations)
        arrays[name + '_pvalues'] = (1 + (arrays[name + '_permutations'] >= np.array(observed)[:, None]).sum(1)) / 1000
        arrays[name + '_pairs'] = pair
        arrays[name + '_weights'] = np.array(weights)
        arrays[name + '_bias'] = np.array(biases)
    pending = destination.with_suffix('.partial')
    with pending.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    pending.replace(destination)


def export(output_root):
    root = Path(output_root) / 'experiments/calibration_baselines'
    rows = []
    for path in sorted((root / 'permutation').glob('*.npz')):
        model = path.stem
        tau = json.loads((root / 'cache' / model / 'thresholds.json').read_text())['scns']
        with np.load(path) as saved:
            for condition in ['exchangeable_null', 'shifted_null', 'target']:
                for method in ['standard', 'permutation', 'scns']:
                    decision = saved[condition + '_pvalues'] <= .001 if method == 'permutation' else saved[condition + '_observed'] > (tau if method == 'scns' else norm.ppf(.999))
                    rows.append(dict(model=model, condition=condition, method=method,
                                     rejections=int(decision.sum()), trials=len(decision),
                                     rejection_rate=float(decision.mean())))
    with (root / 'permutation_summary.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    run(attack_args)
    export(attack_args.output_root)
