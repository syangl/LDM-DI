"""
Prepare original pipeline null trials with NoCaps excluded from the reference source pool.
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
from exp_utils.mi_util.nonmember_evaluation import select_reference


def prepare(args):
    root = Path(args.output_root)
    base = root / 'experiments/nonmember'
    cache = Path(args.calibration_cache)
    source = Path(args.reference_manifest).parent
    original = torch.load(source / 'reference_features_dict.pt', map_location='cpu', weights_only=True)
    target = torch.load(source.parent / 'target/target_features_dict.pt', map_location='cpu', weights_only=True)
    reference_keys = [key for key in original if not key.startswith('nocaps_')]
    suspect_keys = [key for key in original if key.startswith('nocaps_')]
    assert len(reference_keys) == 6000 and len(suspect_keys) == 3000 and len(target) == 1000
    keys = json.loads((cache / 'images.json').read_text())
    lookup = {f'{name}_{index}': i for i, (name, index) in enumerate(keys)}
    with np.load(cache / 'clip_embeddings.npz') as saved:
        embedding = saved['embedding'].astype(np.float32)
    with np.load(cache / 'texture_features.npz') as saved:
        laplacian, fft = saved['laplacian'], saved['fft']
    ref_positions = [lookup[key] for key in reference_keys]
    sus_positions = [lookup[key] for key in suspect_keys]
    hold = select_reference(embedding[[lookup[key] for key in target]] @ embedding[ref_positions].T, np.arange(1000))
    protocol = {'global_seed': args.global_seed, 
                'model': 'stable-diffusion-v1p5',
                'calibration_original': 400, 
                'calibration_expanded': 0, 
                'evaluation_trials': 2000,
                'suspect_pool_size': 3000, 
                'suspect_images_per_trial': 1000, 
                'reference_images_per_trial': 1000,
                'train_images_per_side': 500, 
                'test_images_per_side': 500, 
                'knn_neighbors': 5,
                'alpha': .001, 
                'quantile_method': 'linear', 
                'decision': 't > threshold',
                'confidence_level': .95, 
                'confidence_interval': 'two-sided Clopper-Pearson',
                'reference_pool': 'COCO2017-val and LAION-2B Multi Translated, 3000 each; NoCaps entirely excluded',
                'evaluation_scope': 'Independent subset draws conditional on fixed image pools, features and frozen thresholds; no cross-source independence or nominal FPR guarantee',
                'membership_basis': 'Existing source-audit nonmember working assumption; not proof of exclusion from undisclosed original pretraining'}
    inputs = {'protocol': protocol, 'reference_keys': reference_keys, 'suspect_ids': [int(k.rsplit('_', 1)[1]) for k in suspect_keys],
              'suspect_dataset': 'nocaps', 
              'scns_pool_keys': reference_keys,
              'original_pair_count': 400, 
              'expanded_rule': 'No new expanded calibration; original SD15 2000-pair evidence retained separately',
              'development_trials': 100, 
              'numpy_version': np.__version__,
              'target_pair': [list(target), [reference_keys[int(i)] for i in hold]]}
    output = base / 'evaluation'
    output.mkdir(parents=True, exist_ok=True)
    path = output / 'trial_inputs.json'
    if path.exists() and json.loads(path.read_text()) != inputs:
        raise ValueError('Source-separated protocol changed: use a separate output root')
    path.write_text(json.dumps(inputs, indent=2) + '\n')
    (output / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    for name, selected in [('reference', reference_keys), ('target', list(target))]:
        folder = base / name
        folder.mkdir(exist_ok=True)
        values = original if name == 'reference' else target
        torch.save({key: values[key] for key in selected}, folder / f'{name}_features_dict.pt')
        torch.save({'keys': selected}, folder / 'inputs.pt')
    folder = base / 'mia_features/offline_features'
    folder.mkdir(parents=True, exist_ok=True)
    torch.save({key: original[key] for key in suspect_keys}, folder / 'nocaps_stable-diffusion-v1p5_features_dict.pt')
    folder = base / 'clip'
    folder.mkdir(exist_ok=True)
    np.savez_compressed(folder / 'suspect_embeddings.npz', indices=inputs['suspect_ids'], embedding=embedding[sus_positions])
    destination = output / 'trials.npz'
    if not destination.exists():
        records = []
        for key, i in zip(reference_keys, ref_positions):
            name, index = key.rsplit('_', 1)
            records.append({'source_dataset': name, 
                            'original_index': int(index),
                            'embedding': embedding[i], 
                            'laplacian': laplacian[i], 
                            'fft': fft[i]})
        frame = pd.DataFrame(records)
        positions = {key: i for i, key in enumerate(reference_keys)}
        random.seed(args.global_seed)
        np.random.seed(args.global_seed)
        torch.manual_seed(args.global_seed)
        pairs = []
        for number in range(400):
            a, b = split_datasets(frame.copy())
            pair = [[positions[f'{r.source_dataset}_{int(r.original_index)}'] for r in side.itertuples()] for side in [a, b]]
            if any(len(side) != 1000 for side in pair) or set(pair[0]) & set(pair[1]):
                raise ValueError('Invalid source-separated SCNS pair')
            pairs.append(pair)
            if (number + 1) % 25 == 0:
                print(f'Source-separated SCNS pairs: {number + 1}/400', flush=True)
        development = [random.sample(range(3000), 1000) for _ in range(100)]
        evaluation = [random.sample(range(3000), 1000) for _ in range(2000)]
        np.savez_compressed(destination, original=np.asarray(pairs, dtype=np.int32),
                            expanded=np.empty((0, 2, 1000), dtype=np.int32),
                            development=np.asarray(development, dtype=np.int32), evaluation=np.asarray(evaluation, dtype=np.int32))
    views = root / 'inputs'
    views.mkdir(exist_ok=True)
    datasets = Path(os.path.abspath(args.local_dataset_path))
    for name in ['coco_2017_val', 'laion2b_multi_translated', 'nocaps', 'laion_aesthetics_v2_5p0']:
        metadata = {row['index']: row for line in (datasets / name / 'metadata' / f'meta_{name}.jsonl').read_text().splitlines()
                    if (row := json.loads(line))}
        selected = [key for key in reference_keys + suspect_keys + list(target) if key.rsplit('_', 1)[0] == name]
        rows = []
        split = 'train' if name == 'laion_aesthetics_v2_5p0' else 'val'
        for key in selected:
            index = int(key.rsplit('_', 1)[1]); caption = metadata[index]['caption']
            if isinstance(caption, list):
                caption = max([v for v in caption if v is not None], key=len, default='')
            if caption is None:
                caption = ''
            rows.append({'index': index, 'caption': caption,
                         'local_path': os.path.relpath(datasets / name / f'data/{split}/{index}.jpg', views)})
        (views / f'{name}.json').write_text(json.dumps({'dataset': name, 'images': rows}, indent=2) + '\n')
    print('Prepared NoCaps3000 suspects, distinct reference6000, target1000', flush=True)


if __name__ == '__main__':
    prepare(attack_args)
