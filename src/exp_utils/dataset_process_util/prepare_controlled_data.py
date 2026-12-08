"""
Prepare disjoint mixed source training, reference and SCNS calibration images.
"""
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
import pandas as pd
import torch

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from exp_utils.config_util.attack_config import attack_args
from exp_utils.dataset_process_util.emp_null_sample import split_datasets
from exp_utils.dataset_process_util.prepare_controlled_evaluation import prepare as prepare_evaluation


def prepare(args):
    root = Path(args.output_root)
    datasets = Path(os.path.abspath(args.local_dataset_path))
    sources = ['coco_2017_val', 'laion2b_multi_translated', 'nocaps']
    selected = json.loads(Path(args.reference_manifest).read_text())['source_indices']
    rng = random.Random(args.global_seed)
    roles = {name: [] for name in ['common', 'designated', 'validation', 'reference', 'calibration']}
    quotas = [[667, 667, 666], [333, 333, 334], [333, 333, 334], [667, 667, 666], [1000, 1000, 1000]]
    for column, source in enumerate(sources):
        metadata = {row['index']: row for line in (datasets / source / 'metadata' / f'meta_{source}.jsonl').read_text().splitlines()
                    if (row := json.loads(line))}
        with os.scandir(datasets / source / 'data/val') as entries:
            files = {entry.name for entry in entries}
        ids = sorted(selected[source])
        if len(ids) != 3000 or len(set(ids)) != 3000:
            raise ValueError(f'Expected 3000 distinct saved source IDs: {source}')
        rng.shuffle(ids)
        start = 0
        for name, counts in zip(roles, quotas):
            for index in ids[start:start + counts[column]]:
                caption = metadata[index]['caption']
                if isinstance(caption, list):
                    caption = max([value for value in caption if value is not None], key=len, default='')
                if caption is None:
                    caption = ''
                if f'{index}.jpg' not in files:
                    raise FileNotFoundError(datasets / source / f'data/val/{index}.jpg')
                roles[name].append({'key': f'{source}_{index}', 'dataset': source, 'index': index,
                                    'caption': caption, 'local_path': f'data/val/{index}.jpg'})
            start += counts[column]
    for rows in roles.values():
        rng.shuffle(rows)
    references = {}
    for name, counts in [('same_source', [333, 333, 334]), ('mixed_source', [600, 200, 200])]:
        rows = []
        for source, count in zip(sources, counts):
            rows.extend(rng.sample([row for row in roles['reference'] if row['dataset'] == source], count))
        rng.shuffle(rows)
        references[name] = [{'key': row['key'], 'dataset': row['dataset'], 'index': row['index']} for row in rows]
    plan = {'dataset': 'mixed_q', 'sources': sources, 'seed': args.global_seed, 'roles': roles,
            'training': {'included': [r['key'] for r in roles['common'] + roles['designated']],
                         'excluded': [r['key'] for r in roles['common']]},
            'references': references, 'initialization': 'same pretrained base and same LoRA initialization',
            'membership_basis': 'Recorded fine-tuning inclusion/exclusion only. No claim that exclusion proves absence from original pretraining.',
            'reference_counts': {'same_source': [333, 333, 334], 'mixed_source': [600, 200, 200]}}
    folder = root / 'experiments/controlled'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'plan.json'
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError('Controlled source roles changed: use a separate output root')
    path.write_text(json.dumps(plan, indent=2) + '\n')
    destination = folder / 'calibration_pairs.npz'
    if not destination.exists():
        cache = Path(args.calibration_cache)
        keys = json.loads((cache / 'images.json').read_text())
        lookup = {f'{source}_{index}': i for i, (source, index) in enumerate(keys)}
        with np.load(cache / 'clip_embeddings.npz') as saved:
            embeddings = saved['embedding']
        with np.load(cache / 'texture_features.npz') as saved:
            laplacian, fft = saved['laplacian'], saved['fft']
        records = []
        for row in roles['calibration']:
            i = lookup[row['key']]
            records.append({'source_dataset': row['dataset'], 
                            'original_index': row['index'],
                            'embedding': embeddings[i], 
                            'laplacian': laplacian[i], 
                            'fft': fft[i]})
        frame = pd.DataFrame(records)
        lookup = {row['key']: i for i, row in enumerate(roles['calibration'])}
        random.seed(args.global_seed)
        np.random.seed(args.global_seed)
        torch.manual_seed(args.global_seed)
        pairs = []
        for number in range(400):
            a, b = split_datasets(frame.copy())
            pair = [[lookup[f'{r.source_dataset}_{int(r.original_index)}'] for r in side.itertuples()] for side in [a, b]]
            if any(len(side) != 1000 for side in pair) or set(pair[0]) & set(pair[1]):
                raise ValueError('SCNS did not produce two disjoint 1000-image sides')
            pairs.append(pair)
            if (number + 1) % 25 == 0:
                print(f'Mixed-Q SCNS pairs: {number + 1}/400', flush=True)
        np.savez_compressed(destination, calibration=np.asarray(pairs, dtype=np.int32))
    prepare_evaluation(folder / 'plan.json', root, datasets)
    print('Saved mixed-Q roles:', {name: len(rows) for name, rows in roles.items()}, flush=True)


if __name__ == '__main__':
    prepare(attack_args)
