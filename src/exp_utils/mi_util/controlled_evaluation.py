"""
Calibrate each controlled Kandinsky model and evaluate fixed A/reference pairs.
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


def collect_features(root, side, protocol):
    training = root / 'experiments/controlled/training' / side
    saved = json.loads((training / 'protocol.json').read_text())
    expected = {'model': 'kandinsky-3', 
                'side': side, 
                'steps': protocol['training_steps'],
                'rank': protocol.get('training_rank', 8), 
                'batch_size': 4, 
                'resolution': 512, 
                'learning_rate': protocol.get('training_learning_rate', 1e-4), 
                'seed': 12345,
                'training_ids': protocol['training_ids'][side],
                'sampling': 'shuffle_without_replacement_each_epoch', 
                'design': protocol['training_design'],
                'probe_ids': protocol['training_probe_ids'], 
                'probe_timesteps': [100, 500, 900], 
                'probe_seed': 12345}
    if any(saved.get(key) != value for key, value in expected.items()):
        raise ValueError('Training record differs from the controlled protocol')
    if not (training / 'adapter.safetensors').is_file():
        raise FileNotFoundError(training / 'adapter.safetensors')
    probes = [json.loads(row) for row in (training / 'loss_probe.jsonl').read_text().splitlines()]
    if not {0, 100, protocol['training_steps']} <= {row['step'] for row in probes}:
        raise ValueError('Complete fixed-input training diagnostics before controlled evaluation')
    if any(not np.isfinite(list(row['loss'].values())).all() for row in probes):
        raise ValueError('Nonfinite fixed-input training diagnostic')
    adapter = saved['adapter_path']
    values = {}
    for dataset in sorted({key.rsplit('_', 1)[0] for key in protocol['keys']}):
        folder = root / 'features' / side / dataset / 'experiments/nonmember/mia_features/offline_features'
        inputs = json.loads((folder / 'protocol_kandinsky-3.json').read_text())
        if inputs['model'] != 'kandinsky-3' or inputs.get('lora_weights') != adapter:
            raise ValueError('Feature scores use the wrong model or adapter')
        if inputs['global_seed'] != protocol['seed'] or inputs['resolution'] != 512 or inputs['dtype'] != 'float16':
            raise ValueError('Feature extraction settings differ from controlled protocol')
        features = torch.load(folder / f'{dataset}_kandinsky-3_features_dict.pt', map_location='cpu', weights_only=True)
        keys = {key for key in protocol['keys'] if key.rsplit('_', 1)[0] == dataset}
        if features.keys() != keys or any(value.shape != (17,) or not torch.isfinite(value).all() for value in features.values()):
            raise ValueError(f'Controlled feature identities or values differ: {dataset}')
        values.update(features)
    return torch.stack([values[key] for key in protocol['keys']])


def summarize(statistics, thresholds, side, scope):
    rows = []
    for condition, values in statistics.items():
        for method, threshold in thresholds.items():
            count = int(np.sum(np.asarray(values) > threshold))
            rows.append({'model': 'kandinsky-3', 
                         'side': side, 
                         'condition': condition,
                         'method': method, 
                         'threshold': threshold, 
                         'rejections': count,
                         'repeated_splits': len(values), 
                         'rejection_rate': count / len(values),
                         'A_in_finetuning': side == 'included', 
                         'scope': scope})
    return rows


def main():
    args = attack_args
    if args.controlled_phase is None or args.controlled_side is None:
        raise ValueError('Set controlled_phase and controlled_side explicitly')
    if args.model_name != 'kandinsky-3':
        raise ValueError('Controlled evaluation requires Kandinsky-3')
    torch.set_num_threads(1)
    root = Path(args.output_root).resolve()
    folder = root / 'experiments/controlled/evaluation'
    protocol = json.loads((folder / 'protocol.json').read_text())
    if args.global_seed != protocol['seed']:
        raise ValueError('Controlled evaluation seed differs from fixed protocol')
    side = args.controlled_side
    directory = folder / side
    threshold_path = directory / 'thresholds.json'
    if args.controlled_phase == 'evaluation' and not threshold_path.is_file():
        raise ValueError('Complete model-specific calibration before controlled evaluation')
    features = collect_features(root, side, protocol)
    directory.mkdir(exist_ok=True)
    snapshot = directory / 'input_features.pt'
    if snapshot.exists():
        previous = torch.load(snapshot, map_location='cpu', weights_only=True)
        if previous['protocol'] != protocol or previous['side'] != side or not torch.equal(previous['features'], features):
            raise ValueError('Controlled evaluation inputs changed: use a separate output root')
    else:
        torch.save({'protocol': protocol, 'side': side, 'features': features}, snapshot)
    with np.load(folder / 'pairs.npz') as saved:
        pairs = {name: saved[name] for name in saved.files}
    if args.controlled_phase == 'calibration':
        values = []
        for number, pair in enumerate(pairs['calibration']):
            values.extend(fit(features, pair, f'cal_{number:04}', directory, test_size=protocol.get('test_size', 500)))
        if len(values) != protocol['calibration_pairs'] or not np.isfinite(values).all():
            raise ValueError('Controlled calibration is incomplete or nonfinite')
        thresholds = {'standard': float(norm.ppf(1 - protocol['alpha'])),
                      'scns400': float(empirical_quantile_mean(values, protocol['alpha'])['tau_quantile'])}
        np.savez_compressed(directory / 'calibration_statistics.npz', t_statistic=values)
        threshold_path.write_text(json.dumps({'protocol': protocol, 'side': side, 'thresholds': thresholds}, indent=2) + '\n')
        print('Completed and froze model-specific calibration; no target evaluation run', side, flush=True)
        return
    frozen = json.loads(threshold_path.read_text())
    if frozen['protocol'] != protocol or frozen['side'] != side:
        raise ValueError('Controlled calibration protocol changed')
    statistics = {name: fit(features, pairs[name], name, directory, repeats=protocol['repeats_per_condition'],
                           test_size=protocol.get('test_size', 500))
                  for name in protocol['references']}
    rows = summarize(statistics, frozen['thresholds'], side, protocol['scope'])
    pd.DataFrame(rows).to_csv(directory / 'summary.csv', index=False)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
