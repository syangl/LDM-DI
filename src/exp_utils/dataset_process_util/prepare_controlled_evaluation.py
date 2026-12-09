"""
Bind disjoint mixed-Q SCNS pairs and controlled references to per-source feature views.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np


def prepare(plan_path, output_root, dataset_root):
    plan = json.loads(plan_path.read_text())
    size = plan.get('pair_size', 1000)
    records = {row['key']: row for rows in plan['roles'].values() for row in rows}
    calibration = plan['roles']['calibration']
    required = {row['key'] for row in plan['roles']['designated'] + calibration}
    required.update(row['key'] for rows in plan['references'].values() for row in rows)
    keys = sorted(required)
    lookup = {key: i for i, key in enumerate(keys)}
    with np.load(plan_path.parent / 'calibration_pairs.npz') as saved:
        pairs = {'calibration': np.asarray([[[lookup[calibration[int(i)]['key']] for i in side] for side in pair]
                                            for pair in saved['calibration']], dtype=np.int32)}
    designated = [lookup[row['key']] for row in plan['roles']['designated']]
    for name, rows in plan['references'].items():
        pairs[name] = np.asarray([designated, [lookup[row['key']] for row in rows]], dtype=np.int32)
    for name, values in pairs.items():
        sides = values if name == 'calibration' else values[None]
        if values.shape != ((400, 2, size) if name == 'calibration' else (2, size)):
            raise ValueError(f'Unexpected controlled pair shape: {name}')
        if any(len(set(a)) != size or len(set(b)) != size or set(a) & set(b) for a, b in sides):
            raise ValueError(f'Invalid controlled image identities: {name}')
    output = output_root / 'experiments/controlled/evaluation'
    output.mkdir(parents=True, exist_ok=True)
    protocol = {'model': 'kandinsky-3', 
                'keys': keys, 
                'training_ids': plan['training'],
                'training_design': plan.get('design', 'common_plus_A_vs_common'),
                'training_probe_ids': {name: [row['key'] for row in plan['roles'][name][:8]] for name in ['common', 'validation']},
                'references': plan['references'], 
                'designated_ids': [row['key'] for row in plan['roles']['designated']],
                'calibration_pairs': 400, 
                'calibration_source': 'SCNS regenerated from disjoint mixed-Q calibration3000',
                'repeats_per_condition': 100, 
                'alpha': .001, 
                'quantile': 'linear',
                'decision': 't > threshold', 
                'seed': plan['seed'], 
                'training_steps': plan.get('training_steps', 2000),
                'scope': 'Repeated splits of fixed controlled pairs; fine-tuning membership only, no nominal FPR guarantee'}
    if 'pair_size' in plan:
        protocol.update(pair_size=size, test_size=size // 2,
                        training_rank=plan['rank'], training_learning_rate=plan['learning_rate'])
        protocol['training_probe_ids'] = {name: [row['key'] for row in plan['roles'][name][:plan.get('probe_size', 8)]]
                                          for name in plan.get('probe_groups', ['common', 'validation'])}
    path = output / 'protocol.json'
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError('Controlled evaluation inputs changed: use a separate output root')
    path.write_text(json.dumps(protocol, indent=2) + '\n')
    destination = output / 'pairs.npz'
    if destination.exists():
        with np.load(destination) as saved:
            if saved.files != list(pairs) or any(not np.array_equal(saved[name], values) for name, values in pairs.items()):
                raise ValueError('Controlled evaluation pairs changed')
    else:
        np.savez_compressed(destination, **pairs)
    inputs = output_root / 'inputs'
    inputs.mkdir(exist_ok=True)
    for dataset in plan['sources']:
        rows = [dict(records[key], local_path=os.path.relpath(dataset_root / dataset / records[key]['local_path'], inputs))
                for key in keys if records[key]['dataset'] == dataset]
        (inputs / f'{dataset}.json').write_text(json.dumps({'dataset': dataset, 'images': rows}, indent=2) + '\n')
    probe_rows = [row for row in plan['roles']['validation'] if row['dataset'] == plan['sources'][0]][:2]
    (inputs / 'gpu_probe.json').write_text(json.dumps({'dataset': plan['sources'][0], 'images': [
        dict(row, local_path=os.path.relpath(dataset_root / row['dataset'] / row['local_path'], inputs)) for row in probe_rows]}, indent=2) + '\n')
    print('Controlled scoring images per model:', len(keys), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--dataset-root', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.plan, args.output_root, args.dataset_root)
