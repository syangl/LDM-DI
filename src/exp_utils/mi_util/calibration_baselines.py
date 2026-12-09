"""
Fit random empirical nulls and evaluate frozen thresholds.
"""
import contextlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from scipy.stats import norm

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from exp_utils.config_util.attack_config import attack_args
from exp_utils.dataset_process_util.meta_feature_manager import create_loader
from exp_utils.mi_util.mia_ablation.run_mia_ablation import load_main_statistics
from main_ttest import process_single_pair
from calculate_threshold_fpr import empirical_quantile_mean


class PairLoader:
    def __init__(self, features, pairs):
        self.features = features
        self.pairs = pairs

    def load_dataset_pair_features(self, dataset1, dataset2, pair_index):
        a, b = self.pairs[pair_index]
        return torch.stack([self.features[int(i)] for i in a]), torch.stack([self.features[int(i)] for i in b])


def fit(features, pair, name, directory, repeats=1, test_size=500):
    """
    Fit DI on an indexed image pair and return its repeated Welch statistics.

    Save predictions, classifier parameters, and timing in <directory>/<name>.npz.
    Reuse an existing file when its image indices match the requested pair.
    """
    path = directory / f'{name}.npz'
    if path.exists():
        with np.load(path) as saved:
            if (int(saved['test_size']) if 'test_size' in saved else 500) != test_size:
                raise ValueError(f'Cached test size changed: {name}')
            if not np.array_equal(saved['pair'], pair):
                raise ValueError(f'Cached dataset pair changed: {name}')
            if len(saved['t_statistic']) != repeats:
                raise ValueError(f'Cached repeat count changed: {name}')
            return saved['t_statistic'].copy()
    loader = PairLoader(features, {name: pair})
    with (directory / 'fit.log').open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        records, _ = process_single_pair(loader, 
                                         name, 
                                         'D_base_1', 
                                         'D_base_2', 
                                         None, 
                                         None,
                                         repeats, 
                                         test_size, 
                                         seed=attack_args.global_seed)
    if any(np.isnan(row['t_statistic']) for row in records):
        raise ValueError(f'Undefined Welch statistic: {name}; see {directory / "fit.log"}')
    pending = path.with_suffix('.partial.npz')
    np.savez_compressed(pending, pair=np.asarray(pair, dtype=np.int32),
                        test_size=test_size,
                        t_statistic=[row['t_statistic'] for row in records],
                        predictions=np.stack([row['predictions'] for row in records]),
                        weights=np.stack([row['weights'] for row in records]),
                        bias=[row['bias'] for row in records],
                        fit_seconds=[row['test_elapsed_seconds'] for row in records])
    pending.replace(path)
    return np.array([row['t_statistic'] for row in records])


def main():
    args = attack_args
    torch.set_num_threads(1)
    root = Path(args.output_root) / 'experiments/calibration_baselines/cache'
    output = root / args.model_name
    output.mkdir(exist_ok=True)
    keys = json.loads((root / 'images.json').read_text())
    target = 'commoncatalog_cc_by_sa' if args.model_name == 'commoncanvas-s-c' else 'laion_aesthetics_v2_5p0'
    loader = create_loader()
    features = {i: loader.get_feature_by_original_index(source, idx) for i, (source, idx) in enumerate(keys)
                if source not in ['laion_aesthetics_v2_5p0', 'commoncatalog_cc_by_sa'] or source == target}
    values = torch.stack(list(features.values()))
    if values.shape[1] != 17 or not torch.isfinite(values).all():
        raise ValueError('Expected finite 17-column MIA features')
    with np.load(root / 'pairs.npz') as saved:
        ids = saved['pair_ids']
    with np.load(root / 'development_random_pairs.npz') as saved:
        development_random = saved['pairs']
    reference = Path(args.main_results) if args.main_results else Path(args.output_root) / 'experiments/RQ3_calibration_performance'
    scns, main_evaluation = load_main_statistics(reference / args.model_name / 'ttest', ids, target)
    tau = empirical_quantile_mean(scns, 0.001)['tau_quantile']
    jobs = {f'development_random_{pair}': sides for pair, sides in zip(ids, development_random)}
    pair_loader = PairLoader(features, jobs)
    protocol = {'inputs': json.loads((root / 'protocol.json').read_text()), 'model': args.model_name,
                'feature_root': str(Path(loader.feature_output_dir).resolve()), 'main_results': str(reference.resolve()),
                'torch_version': torch.__version__, 'numpy_version': np.__version__,
                'record_order': 'test_i', 'prediction_groups': ['sus', 'hold_out']}
    if (output / 'protocol.json').exists() and json.loads((output / 'protocol.json').read_text()) != protocol:
        raise ValueError('Baseline model inputs changed: use a new output_root')
    (output / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    np.savez_compressed(output / 'scns.npz', calibration=scns, original_holdhold=main_evaluation['holdhold'],
                        original_sushold=main_evaluation['sushold'], threshold=tau)
    # Fit the complete calibration and freeze thresholds before evaluation.
    for number, job in enumerate(jobs, 1):
        destination = output / f'{job}.npz'
        if destination.exists():
            continue
        start = time.perf_counter()
        records, _ = process_single_pair(pair_loader, 
                                         job, 
                                         'D_base_1', 
                                         'D_base_2', 
                                         None, 
                                         None,
                                         1, 
                                         args.dataset_total_num // 2, 
                                         seed=args.global_seed)
        pending = destination.with_suffix('.partial.npz')
        np.savez_compressed(pending, t_statistic=[r['t_statistic'] for r in records],
                            predictions=np.stack([r['predictions'] for r in records]),
                            weights=np.stack([r['weights'] for r in records]), bias=[r['bias'] for r in records],
                            fit_seconds=[r['test_elapsed_seconds'] for r in records],
                            elapsed_seconds=time.perf_counter() - start)
        pending.replace(destination)
        print(f'{args.model_name}: {number}/{len(jobs)} jobs complete', flush=True)
    thresholds = {'standard': float(norm.ppf(1 - 0.001)), 'scns': tau}
    calibration = []
    for pair in ids:
        with np.load(output / f'development_random_{pair}.npz') as saved:
            calibration.append(saved['t_statistic'][0])
    thresholds['development_random'] = empirical_quantile_mean(calibration, 0.001)['tau_quantile']
    (output / 'thresholds.json').write_text(json.dumps(thresholds, indent=2) + '\n')
    from exp_utils.mi_util.shift_thresholds import run
    run(args, root, features)


if __name__ == '__main__':
    main()
