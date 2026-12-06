"""
Bind original SCNS400 pairs and fixed A/reference conditions to controlled feature views.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np


def prepare(args):
    plan = json.loads(args.plan.read_text())
    source = json.loads(args.trial_inputs.read_text())
    with np.load(args.trials) as saved:
        calibration_keys = [[[source['reference_keys'][int(i)] for i in side] for side in pair]
                            for pair in saved['original']]
    reference_keys = {f'{r["dataset"]}_{r["index"]}' for r in plan['references']['mixed_source'] if r['dataset'] != 'docci'}
    calibration_pool = {key for pair in calibration_keys for side in pair for key in side}
    q = sorted(calibration_pool | reference_keys)
    required_docci = {row['index'] for rows in plan['references'].values() for row in rows if row['dataset'] == 'docci'}
    records = plan['roles']['designated'] + [row for row in plan['roles']['nonmember'] if row['index'] in required_docci]
    keys = [f'docci_{row["index"]}' for row in records] + q
    lookup = {key: i for i, key in enumerate(keys)}
    pairs = {'calibration': [[[lookup[key] for key in side] for side in pair] for pair in calibration_keys]}
    designated = [lookup[f'docci_{row["index"]}'] for row in plan['roles']['designated']]
    for name, rows in plan['references'].items():
        pairs[name] = [designated, [lookup[f'{row["dataset"]}_{row["index"]}'] for row in rows]]
    for name, values in pairs.items():
        values = np.asarray(values, dtype=np.int32)
        sides = values if name == 'calibration' else values[None]
        if values.shape != ((400, 2, 1000) if name == 'calibration' else (2, 1000)):
            raise ValueError(f'Unexpected pair shape: {name}')
        if any(len(set(a)) != 1000 or len(set(b)) != 1000 or set(a) & set(b) for a, b in sides):
            raise ValueError(f'Invalid image identities in {name}')
        pairs[name] = values
    output = args.output_root / 'experiments/controlled/evaluation'
    output.mkdir(parents=True, exist_ok=True)
    protocol = {'model': 'kandinsky-3', 'keys': keys, 'training_ids': plan['training'],
                'training_design': 'common_plus_A_vs_common',
                'training_probe_ids': {name: [row['index'] for row in plan['roles'][name][:8]]
                                       for name in ['common', 'validation']},
                'references': plan['references'], 'designated_ids': plan['training']['included'][len(plan['roles']['common']):],
                'calibration_pairs': 400, 
                'calibration_source': 'Original SCNS400 image pairs, unchanged',
                'repeats_per_condition': 100, 
                'alpha': .001, 
                'quantile': 'linear',
                'decision': 't > threshold', 
                'seed': 12345, 
                'training_steps': 2000,
                'scope': 'Repeated train/test splits of fixed controlled pairs, not independent source-dataset trials'}
    path = output / 'protocol.json'
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError('Controlled evaluation inputs changed: use a separate output root')
    path.write_text(json.dumps(protocol, indent=2) + '\n')
    destination = output / 'pairs.npz'
    if destination.exists():
        with np.load(destination) as previous:
            if previous.files != list(pairs) or any(not np.array_equal(previous[k], v) for k, v in pairs.items()):
                raise ValueError('Controlled evaluation pairs changed')
    else:
        np.savez_compressed(destination, **pairs)
    inputs = args.output_root / 'inputs'
    inputs.mkdir(exist_ok=True)
    for dataset in sorted({key.rsplit('_', 1)[0] for key in keys}):
        if dataset == 'docci':
            rows = [dict(row, local_path=os.path.relpath(args.dataset_root / dataset / row['local_path'], inputs))
                    for row in records]
        else:
            view = json.loads((args.source_views / f'{dataset}.json').read_text())
            metadata = {row['index']: row for row in view['images']}
            ids = [int(key.rsplit('_', 1)[1]) for key in q if key.rsplit('_', 1)[0] == dataset]
            rows = [dict(metadata[i], local_path=os.path.relpath(args.dataset_root / dataset / 'data/val' / f'{i}.jpg', inputs)) for i in ids]
        (inputs / f'{dataset}.json').write_text(json.dumps({'dataset': dataset, 'images': rows}, indent=2) + '\n')
    print(json.dumps({'unique_images_per_model': len(keys), 'calibration_Q': len(calibration_pool),
                       'Q_reference_overlap': len(calibration_pool & reference_keys),
                       'extra_Q_beyond_reference': len(calibration_pool - reference_keys),
                       'conditions': list(plan['references']), 'calibration_pairs': len(calibration_keys),
                       'scope': 'Fixed image and pair preparation only, no model scoring or DI fitting.'}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--trial-inputs', type=Path, required=True)
    parser.add_argument('--trials', type=Path, required=True)
    parser.add_argument('--source-views', type=Path, required=True)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    prepare(parser.parse_args())
