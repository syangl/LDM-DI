"""
Evaluate development or frozen final draws for the source declared in trial_inputs.json.
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import beta, ks_2samp, norm

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from exp_utils.config_util.attack_config import attack_args
from exp_utils.mi_util.calibration_baselines import fit
from calculate_threshold_fpr import empirical_quantile_mean


def select_reference(similarities, suspect_indices):
    """Select 1000 references by their mean top-five similarity to suspect images."""
    values = similarities[suspect_indices]
    scores = np.sort(np.partition(values, -5, axis=0)[-5:], axis=0).mean(axis=0)
    return np.argsort(-scores, kind='stable')[:1000]




def main():
    args = attack_args
    torch.set_num_threads(1)
    root = Path(args.output_root) / 'experiments/nonmember'
    phase = args.nonmember_phase
    if phase is None:
        raise ValueError('Set nonmember_phase explicitly')
    directory = root / 'evaluation' / ('development' if phase == 'freeze' else phase)
    directory.mkdir(exist_ok=True)
    inputs = json.loads((root / 'evaluation/trial_inputs.json').read_text())
    if phase == 'evaluation' and not (root / 'evaluation/frozen_thresholds.json').is_file():
        raise ValueError('Freeze completed development thresholds before final evaluation')
    if inputs["protocol"]["model"] != args.model_name:
        raise ValueError("Evaluation model differs from the fixed protocol")
    if inputs['protocol']['global_seed'] != args.global_seed:
        raise ValueError('Evaluation seed differs from the fixed protocol')
    dataset = inputs['suspect_dataset']
    expanded_count = inputs['protocol']['calibration_expanded']
    if phase == 'freeze':
        if not (directory / 'summary.csv').is_file():
            raise ValueError('Development evaluation must finish before freezing')
        thresholds = json.loads((directory / 'thresholds.json').read_text())
        summary = pd.read_csv(directory / 'summary.csv')
        methods = {'standard', 'scns400', 'scns2000'} if expanded_count else {'standard', 'scns400'}
        if set(summary['method']) != methods or set(thresholds) != methods or len(summary) != len(methods) or not (summary['trials'] == inputs['development_trials']).all():
            raise ValueError('Development trials are incomplete')
        (root / 'evaluation/frozen_thresholds.json').write_text(json.dumps({'inputs': inputs, 'thresholds': thresholds}, indent=2) + '\n')
        print('Frozen development thresholds; no final draws evaluated')
        return
    reference = torch.load(root / 'reference/reference_features_dict.pt', map_location='cpu', weights_only=True)
    suspect = torch.load(root / f'mia_features/offline_features/{dataset}_{args.model_name}_features_dict.pt',
                          map_location='cpu', weights_only=True)
    target = torch.load(root / 'target/target_features_dict.pt', map_location='cpu', weights_only=True)
    reference_keys = inputs['reference_keys']
    suspect_keys = [f'{dataset}_{index}' for index in inputs['suspect_ids']]
    all_keys = reference_keys + suspect_keys + list(target)
    features = torch.stack([reference[key] for key in reference_keys] +
                           [suspect[key] for key in suspect_keys] + list(target.values()))
    if features.shape != (12000, 17) or not torch.isfinite(features).all():
        raise ValueError('Expected consistent finite features for 9000 reference, 2000 suspect and 1000 target images')
    snapshot = directory / 'input_features.pt'
    if snapshot.exists():
        previous = torch.load(snapshot, map_location='cpu', weights_only=True)
        if (previous['keys'] != all_keys or previous['protocol'] != inputs['protocol']
                or not torch.equal(previous['features'], features)):
            raise ValueError('Development inputs changed: use a separate output_root')
    else:
        torch.save({'keys': all_keys, 'features': features, 'protocol': inputs['protocol']}, snapshot)
    lookup = {key: i for i, key in enumerate(all_keys)}
    cache = Path(args.calibration_cache)
    old_keys = json.loads((cache / 'images.json').read_text())
    clip_lookup = {f'{source}_{index}': i for i, (source, index) in enumerate(old_keys)}
    with np.load(cache / 'clip_embeddings.npz') as saved:
        reference_clip = saved['embedding'][[clip_lookup[key] for key in reference_keys]]
    with np.load(root / 'clip/suspect_embeddings.npz') as saved:
        if saved['indices'].tolist() != inputs['suspect_ids']:
            raise ValueError('Suspect CLIP IDs differ from the frozen trial pool')
        suspect_clip = saved['embedding']
    # Compute all suspect-reference cosine similarities for reference selection.
    similarities = suspect_clip.astype(np.float32) @ reference_clip.astype(np.float32).T
    with np.load(root / 'evaluation/trials.npz') as saved:
        original = saved['original']
        development = saved[phase]
    alpha = inputs['protocol']['alpha']
    if phase == 'development':
        calibration = []
        for number, pair in enumerate(original):
            calibration.extend(fit(features, pair, f'cal_{number:04}', directory))
        if not np.isfinite(calibration).all():
            raise ValueError('Calibration statistics must be finite')
        thresholds = {'standard': float(norm.ppf(1 - alpha)),
                      'scns400': empirical_quantile_mean(calibration, alpha)['tau_quantile']}
        if expanded_count:
            expanded = json.loads((root / 'evaluation/calibration_expanded/threshold.json').read_text())
            snapshot = torch.load(root / 'evaluation/calibration_expanded/inputs.pt', map_location='cpu', weights_only=True)
            if snapshot['keys'] != reference_keys or not torch.equal(snapshot['features'], features[:len(reference_keys)]):
                raise ValueError('Expanded calibration uses different reference features')
            thresholds['scns2000'] = expanded['threshold']
        (directory / 'thresholds.json').write_text(json.dumps(thresholds, indent=2) + '\n')
    else:
        frozen = json.loads((root / 'evaluation/frozen_thresholds.json').read_text())
        if frozen['inputs'] != inputs:
            raise ValueError('Final evaluation inputs differ from frozen development inputs')
        previous = torch.load(root / 'evaluation/development/input_features.pt', map_location='cpu', weights_only=True)
        if previous['keys'] != all_keys or not torch.equal(previous['features'], features):
            raise ValueError('Features changed after development')
        thresholds = frozen['thresholds']
    null = []
    for number, selected in enumerate(development):
        hold = select_reference(similarities, selected)
        pair = [selected + len(reference_keys), hold]
        null.extend(fit(features, pair, f'null_{number:04}', directory))
        print(f'Development null trials: {number + 1}/{len(development)}', flush=True)
    target_pair = json.loads((cache / 'target_pairs.json').read_text())['laion_aesthetics_v2_5p0']
    pair = [[lookup[f'{source}_{index}'] for source, index in side] for side in target_pair]
    fixed_directory = root / 'evaluation/development'
    detection = fit(features, pair, 'target', fixed_directory, repeats=100)
    with np.load(cache / 'pairs.npz') as saved:
        pair = [[lookup[f'{old_keys[index][0]}_{old_keys[index][1]}'] for index in side]
                for side in saved['evaluation'][-1]]
    original_null = fit(features, pair, 'original_fpr_pair', fixed_directory, repeats=100)
    rows = []
    for method, threshold in thresholds.items():
        errors = int(np.sum(np.asarray(null) > threshold))
        count = len(null)
        low = float(beta.ppf(.025, errors, count - errors + 1)) if errors else 0.0
        high = float(beta.ppf(.975, errors + 1, count - errors)) if errors < count else 1.0
        rows.append({'method': method, 'threshold': threshold, 'false_positives': errors,
                     'phase': phase, 'trials': count, 'fpr': errors / count,
                     'ci_low': low, 'ci_high': high,
                     'original_pair_false_positives': int(np.sum(original_null > threshold)),
                     'original_pair_splits': len(original_null),
                     'target_detections': int(np.sum(detection > threshold)), 'target_splits': len(detection)})
    pd.DataFrame(rows).to_csv(directory / 'summary.csv', index=False)
    if phase == 'development':
        comparison = {'empirical_cdf_gap': float(ks_2samp(calibration, null).statistic),
                      'calibration_observations': len(calibration), 'development_null_observations': len(null),
                      'scope': 'Development diagnosis only. Final evaluation draws remain unopened.'}
        if expanded_count:
            with np.load(root / 'evaluation/calibration_expanded/statistics.npz') as saved:
                expanded_statistics = saved['t_statistic']
            comparison['scns2000_empirical_cdf_gap'] = float(ks_2samp(expanded_statistics, null).statistic)
        (directory / 'cdf_comparison.json').write_text(json.dumps(comparison, indent=2) + '\n')
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
