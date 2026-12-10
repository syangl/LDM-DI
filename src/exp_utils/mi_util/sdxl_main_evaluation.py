"""
Evaluate SDXL features on the saved original main experiment image pairs.
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from exp_utils.config_util.attack_config import attack_args
from exp_utils.mi_util.calibration_baselines import fit
from calculate_threshold_fpr import empirical_quantile_mean


def main():
    args = attack_args
    torch.set_num_threads(1)
    cache = Path(args.calibration_cache)
    snapshot = torch.load(args.prepared_features, map_location='cpu', weights_only=True)
    if args.model_name != 'sdxl-base-1.0' or snapshot['protocol']['model'] != args.model_name:
        raise ValueError('Expected original SDXL features')
    if snapshot['protocol']['global_seed'] != args.global_seed:
        raise ValueError('Feature and evaluation seeds differ')
    keys, features = snapshot['keys'], snapshot['features']
    if len(set(keys)) != len(keys) or features.shape != (len(keys), 17) or not torch.isfinite(features).all():
        raise ValueError('Expected distinct image IDs and finite 17-column features')
    lookup = {key: i for i, key in enumerate(keys)}
    original_keys = json.loads((cache / 'images.json').read_text())
    with np.load(cache / 'pairs.npz') as saved:
        original = {'scns': saved['scns'], 
                    'holdhold': saved['evaluation'][0],
                    'sushold': np.stack([saved['laion_aesthetics_v2_5p0'],
                                        saved['reference_laion_aesthetics_v2_5p0']])}
        pair_ids = saved['pair_ids'].tolist()
    pairs = {}
    for name, indices in original.items():
        pairs[name] = np.array([lookup[f'{original_keys[i][0]}_{original_keys[i][1]}']
                               for i in indices.flat]).reshape(indices.shape)
    if pairs['scns'].shape != (400, 2, 1000) or any(pairs[k].shape != (2, 1000) for k in ['holdhold', 'sushold']):
        raise ValueError('Original protocol requires 400 calibration pairs and two fixed evaluation pairs')
    directory = Path(args.output_root) / 'experiments/sdxl_main'
    directory.mkdir(parents=True, exist_ok=True)
    protocol = {'model': args.model_name, 
                'global_seed': args.global_seed, 
                'alpha': .001,
                'feature_snapshot': str(Path(args.prepared_features).resolve()),
                'calibration_cache': str(cache.resolve()), 
                'pair_ids': pair_ids,
                'calibration_fits': 400, 
                'evaluation_splits': 100, 
                'test_size': 500,
                'scope': 'Original Q9000 SCNS pairs, fixed holdhold and LAION CLIP-KNN reference. Repeated splits, not independent dataset draws. LAION membership unverified.'}
    path = directory / 'protocol.json'
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError('Protocol changed: use a separate output_root')
    path.write_text(json.dumps(protocol, indent=2) + '\n')
    saved_inputs = directory / 'input_features.pt'
    if saved_inputs.exists():
        previous = torch.load(saved_inputs, map_location='cpu', weights_only=True)
        if previous['keys'] != keys or not torch.equal(previous['features'], features):
            raise ValueError('Features changed: use a separate output_root')
    else:
        torch.save({'keys': keys, 'features': features}, saved_inputs)
    np.savez_compressed(directory / 'pairs.npz', **pairs)
    # Freeze calibration before evaluating the original fixed dataset pairs.
    calibration = []
    for i, pair in enumerate(pairs['scns']):
        calibration.extend(fit(features, pair, f'cal_{i:04}', directory))
        print(f'Calibration {i + 1}/400', flush=True)
    thresholds = {'standard': float(norm.ppf(.999)),
                  'scns400': empirical_quantile_mean(calibration, .001)['tau_quantile']}
    (directory / 'thresholds.json').write_text(json.dumps(thresholds, indent=2) + '\n')
    null = fit(features, pairs['holdhold'], 'holdhold', directory, repeats=100)
    target = fit(features, pairs['sushold'], 'sushold', directory, repeats=100)
    rows = [{'method': method, 'threshold': threshold,
             'false_positives': int(np.sum(null > threshold)), 'trials': len(null),
             'fpr': float(np.mean(null > threshold)),
             'target_detections': int(np.sum(target > threshold)), 'target_splits': len(target)}
            for method, threshold in thresholds.items()]
    pd.DataFrame(rows).to_csv(directory / 'summary.csv', index=False)
    print(json.dumps(rows, indent=2), flush=True)


if __name__ == '__main__':
    main()
