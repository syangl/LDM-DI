"""
Compute an empirical SCNS threshold from saved reference-image pairs.

Read 9000 reference feature vectors and the expanded calibration indices in evaluation/trials.npz. 
Fit a DI classifier and compute a Welch statistic for each pair, 
then take the linear empirical quantile specified by protocol alpha.
Save per-pair fits, statistics.npz, and threshold.json under 
experiments/nonmember/evaluation/calibration_expanded/.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from exp_utils.config_util.attack_config import attack_args
from exp_utils.mi_util.calibration_baselines import fit
from calculate_threshold_fpr import empirical_quantile_mean


def main():
    torch.set_num_threads(1)
    base = Path(attack_args.output_root) / 'experiments/nonmember'
    output = base / 'evaluation/calibration_expanded'
    inputs = json.loads((base / 'evaluation/trial_inputs.json').read_text())
    reference = torch.load(base / 'reference/reference_features_dict.pt', map_location='cpu', weights_only=True)
    keys = inputs['reference_keys']
    features = torch.stack([reference[key] for key in keys])
    if features.shape != (len(keys), 17) or not torch.isfinite(features).all():
        raise ValueError('Expected consistent finite reference features for the declared image keys')
    with np.load(base / 'evaluation/trials.npz') as saved:
        pairs = saved['expanded']
    if pairs.shape != (inputs['protocol']['calibration_expanded'], 2, 1000):
        raise ValueError('Expanded calibration pairs differ from the frozen budget')
    if attack_args.global_seed != inputs['protocol']['global_seed']:
        raise ValueError('Calibration seed differs from the frozen protocol')
    output.mkdir(parents=True, exist_ok=True)
    snapshot = output / 'inputs.pt'
    alpha = inputs['protocol']['alpha']
    protocol = {'seed': attack_args.global_seed, 'alpha': alpha, 'quantile': 'linear', 'decision': 't > threshold',
                'scope': 'Expanded calibration on the original reference pool only. No suspect images or final evaluation.'}
    if snapshot.exists():
        previous = torch.load(snapshot, map_location='cpu', weights_only=True)
        if previous['keys'] != keys or previous['protocol'] != protocol or not torch.equal(previous['features'], features) or not np.array_equal(previous['pairs'], pairs):
            raise ValueError('Calibration inputs changed')
    else:
        torch.save({'keys': keys, 'features': features, 'pairs': torch.from_numpy(pairs.copy()), 'protocol': protocol}, snapshot)
    statistics = []
    for number, pair in enumerate(pairs):
        statistics.extend(fit(features, pair, f'cal_{number:04d}', output))
        if (number + 1) % 25 == 0:
            print(f'Expanded calibration: {number + 1}/{len(pairs)}', flush=True)
    if not np.isfinite(statistics).all():
        raise ValueError('Calibration statistics must be finite for the linear quantile')
    result = empirical_quantile_mean(statistics, alpha)
    np.savez_compressed(output / 'statistics.npz', t_statistic=statistics)
    (output / 'threshold.json').write_text(json.dumps({'protocol': protocol, 'count': len(pairs),
                                                      'threshold': float(result['tau_quantile'])}, indent=2) + '\n')
    print('Completed expanded calibration:', result['tau_quantile'], flush=True)


if __name__ == '__main__':
    main()
