"""
Measure the fixed fine-tuning and hold-out pairs using cached image features.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .distribution_metrics import calc_texture_shift, fit_c2st


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--calibration_cache', type=Path, required=True)
    parser.add_argument('--output_root', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    cache = args.calibration_cache
    keys = json.loads((cache / 'images.json').read_text())
    lookup = {f'{source}_{index}': i for i, (source, index) in enumerate(keys)}
    with np.load(cache / 'clip_embeddings.npz') as clip, np.load(cache / 'texture_features.npz') as texture:
        embedding = clip['embedding']
        lap, fft = texture['laplacian'], texture['fft']

    def indices(ids):
        return sorted([lookup[key] for key in ids], key=lambda i: keys[i])

    a = indices(plan['training']['included'])
    groups = {'excluded': plan['training']['excluded']}
    for name, images in plan['references'].items():
        groups[name] = [image['key'] for image in images]

    torch.set_num_threads(1)
    rows = []
    for name, ids in groups.items():
        b = indices(ids)
        acc, _, _ = fit_c2st(embedding[a], embedding[b], plan['seed'])
        txt = calc_texture_shift(lap[a], lap[b], fft[a], fft[b])
        rows.append(dict(first='included', second=name, n_first=len(a), n_second=len(b),
                         seed=plan['seed'], accuracy=acc, delta_sem=2 * abs(2 * acc - 1), delta_txt=txt))
    root = args.output_root / 'experiments/controlled'
    root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(root / 'distribution_shift.csv', index=False, mode='x')


if __name__ == '__main__':
    main()
