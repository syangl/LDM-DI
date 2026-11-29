import argparse
from importlib.metadata import version
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def export(root):
    source = root / 'experiments/calibration_baselines'
    cache = source / 'cache'
    distances = pd.read_csv(cache / 'distances.csv', dtype={'pair': str}, float_precision='round_trip').set_index(['group', 'pair'])
    names = json.loads((cache / 'conditions.json').read_text())
    with np.load(cache / 'pairs.npz') as pairs:
        ids = pairs['pair_ids']
    models = ['stable-diffusion-v1p5', 'commoncanvas-s-c', 'kandinsky-3']
    rows, matched = [], []
    for model in models:
        directory = cache / model
        with np.load(directory / 'scns.npz') as saved:
            calibration = saved['calibration']
            original = saved['original_holdhold']
            positives = saved['original_sushold']
        thresholds = json.loads((directory / 'thresholds.json').read_text())
        if thresholds['scns'] != np.percentile(calibration, 99.9):
            raise ValueError(f'Frozen threshold differs from calibration: {model}')
        values = []
        for pair in ids:
            with np.load(directory / f'development_random_{pair}.npz') as saved:
                values.append(saved['t_statistic'][0])
        if thresholds['development_random'] != np.percentile(values, 99.9):
            raise ValueError(f'Frozen development threshold differs from calibration: {model}')
        target = 'commoncatalog_cc_by_sa' if model == 'commoncanvas-s-c' else 'laion_aesthetics_v2_5p0'
        for name in names:
            if name == 'original':
                negatives = original
            else:
                with np.load(directory / f'fpr_{name}.npz') as saved:
                    negatives = saved['t_statistic']
            for method, tau in thresholds.items():
                fp, tp = int(np.sum(negatives > tau)), int(np.sum(positives > tau))
                record = {'model': model, 'condition': name, 'method': method, 'threshold': tau,
                          'false_positives': fp, 'fpr_trials': len(negatives), 'fpr': fp / len(negatives),
                          'true_positives': tp, 'tpr_trials': len(positives), 'tpr': tp / len(positives)}
                for group, prefix in [('fpr', 'null'), (target, 'target')]:
                    for metric in ['delta_sem', 'delta_txt']:
                        key = name if group == 'fpr' else 'original_knn'
                        record[f'{prefix}_{metric}'] = distances.loc[(group, key), metric]
                rows.append(record)
            # All methods use this same t score and hence one ROC curve.
            levels = np.r_[np.inf, np.unique(np.r_[negatives, positives])[::-1], -np.inf]
            fpr = np.array([np.mean(negatives > tau) for tau in levels])
            tpr = np.array([np.mean(positives > tau) for tau in levels])
            for budget in [0.0, 0.01, 0.05, 0.10]:
                best = tpr[fpr <= budget].max()
                achieved = fpr[(fpr <= budget) & (tpr == best)].min()
                matched.append({'model': model, 'condition': name, 'fpr_budget': budget,
                                'achieved_fpr': achieved, 'common_tpr': best})
    table = pd.DataFrame(rows)
    table.to_csv(source / 'summary.csv', index=False)
    pd.DataFrame(matched).to_csv(source / 'matched_fpr.csv', index=False)
    environment = {'python': sys.version,
                   'packages': {name: version(name) for name in ['numpy', 'scipy', 'torch', 'pandas', 'scikit-learn']},
                   'alpha': 0.001, 'quantile': 'numpy.percentile, linear', 'decision': 't > threshold',
                   'methods': ['standard', 'development_random', 'scns'],
                   'di_classifier': 'Linear(17,1), BCEWithLogitsLoss, Adam lr=0.01, 1000 epochs',
                   'partition': 'torch.randperm, seed=test_i, equal training/test halves',
                   'initialization': 'global_seed + test_i, existing DI rule',
                   'outlier_ratio': 0.025,
                   'evaluation_unit': '100 repeated train/test splits of each fixed dataset pair',
                   'evaluation_scope': 'Original CLIP-KNN target pairs are fixed. Only the nonmember FPR pair composition varies',
                   'matched_fpr_scope': 'Shared ROC reference from evaluation scores. Frozen thresholds do not use this reference',
                   'development_scope': 'Uniform development draws exclude all original targets, CLIP-KNN references and FPR evaluation images, without SCNS source templates or threshold values',
                   'membership_scope': 'Original dataset labels retained. Kandinsky target membership is unverified',
                   'clip': 'OpenAI ViT-B/32', 'image_transform': 'RGB, resize 224x224, tensor scaled to [-1,1]',
                   'fft_shift_axes': [-2, -1]}
    (cache / 'environment.json').write_text(json.dumps(environment, indent=2) + '\n')
    print(f'Saved tables to {source}: summary.csv, matched_fpr.csv')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, required=True)
    export(parser.parse_args().results)
