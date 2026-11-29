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
    with np.load(cache / 'pairs.npz') as pairs:
        ids = pairs['pair_ids']
    models = ['stable-diffusion-v1p5', 'commoncanvas-s-c', 'kandinsky-3']
    rows = []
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
        for method in ['standard', 'development_random', 'scns']:
            tau = thresholds[method]
            record = {'model': model, 'method': method, 'threshold': tau,
                      'fpr': int(np.sum(original > tau)) / len(original),
                      'tpr': int(np.sum(positives > tau)) / len(positives)}
            rows.append(record)
    table = pd.DataFrame(rows)
    table.to_csv(source / 'summary.csv', index=False)
    environment = {'python': sys.version,
                   'packages': {name: version(name) for name in ['numpy', 'scipy', 'torch', 'pandas', 'scikit-learn']},
                   'alpha': 0.001, 'quantile': 'numpy.percentile, linear', 'decision': 't > threshold',
                   'methods': ['standard', 'development_random', 'scns'],
                   'di_classifier': 'Linear(17,1), BCEWithLogitsLoss, Adam lr=0.01, 1000 epochs',
                   'partition': 'torch.randperm, seed=test_i, equal training/test halves',
                   'initialization': 'global_seed + test_i, existing DI rule',
                   'outlier_ratio': 0.025,
                   'evaluation_unit': '100 repeated train/test splits of each fixed dataset pair',
                   'evaluation_scope': 'Original CLIP-KNN target and FPR pairs are fixed. Shift-stratified comparison is stored separately',
                   'development_scope': 'Uniform development draws exclude all original targets, CLIP-KNN references and FPR evaluation images, without SCNS',
                   'membership_scope': 'Original dataset labels retained. Kandinsky target membership is unverified',
                   'clip': 'OpenAI ViT-B/32', 'image_transform': 'RGB, resize 224x224, tensor scaled to [-1,1]',
                   'fft_shift_axes': [-2, -1]}
    (cache / 'environment.json').write_text(json.dumps(environment, indent=2) + '\n')
    print(f'Saved tables to {source}: summary.csv, shift_thresholds_summary.csv')
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from exp_utils.mi_util.shift_thresholds import export as export_shift_thresholds
    export_shift_thresholds(cache)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, required=True)
    export(parser.parse_args().results)
