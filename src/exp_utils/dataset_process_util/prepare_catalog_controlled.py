"""
Prepare the fixed CommonCatalog inclusion/exclusion experiment and SCNS500 image pairs.
"""
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
import pandas as pd
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from exp_utils.config_util.attack_config import attack_args as args
from exp_utils.dataset_process_util.emp_null_sample import split_datasets
from exp_utils.dataset_process_util.prepare_controlled_evaluation import prepare

root = Path(args.output_root)
datasets = Path(args.local_dataset_path).resolve()
cache = Path(args.calibration_cache)
rng = random.Random(12345)
metadata = {}

def record(source, index):
    if source not in metadata:
        metadata[source] = {r['index']: r for r in map(json.loads, (datasets / source / 'metadata' / f'meta_{source}.jsonl').read_text().splitlines())}
    row = metadata[source][index]
    caption = row['caption']
    if isinstance(caption, list):
        caption = max([v for v in caption if v is not None], key=len, default='')
    split = 'train' if source in ['commoncatalog_cc_by_sa', 'laion_aesthetics_v2_5p0'] else 'val'
    return {'key': f'{source}_{index}', 
            'dataset': source, 
            'index': index,
            'caption': caption or '', 
            'local_path': f'data/{split}/{index}.jpg'}

catalog = 'commoncatalog_cc_by_sa'
original = json.loads((cache / 'target_pairs.json').read_text())[catalog]
if not args.development_plan:
    raise ValueError('Set --development_plan to the development image-role manifest')
dev = json.loads(Path(args.development_plan).read_text())
development = {r['key'] for rows in dev['roles'].values() for r in rows}
ids = [int(i) for source, i in original[0]]
rng.shuffle(ids)
A = [record(catalog, i) for i in ids[:500]]
validation = [record(catalog, i) for i in ids[500:516]]
common_source = 'laion_aesthetics_v2_5p0'
common_ids = sorted(r['index'] for r in map(json.loads, (datasets / common_source / 'metadata' / f'meta_{common_source}.jsonl').read_text().splitlines()))
common = [record(common_source, i) for i in rng.sample(common_ids, 500)]
original_holdout = [record(source, int(i)) for source, i in original[1]]
matched = rng.sample(original_holdout, 500)
full_holdout_keys = {r['key'] for r in original_holdout}
sources = ['coco_2017_val', 'laion2b_multi_translated', 'nocaps']
keys = json.loads((cache / 'images.json').read_text())
pools = {s: [int(i) for source, i in keys if source == s and f'{source}_{i}' not in full_holdout_keys] for s in sources}
shifted = []
for source, count in zip(sources, [300, 100, 100]):
    shifted.extend(record(source, i) for i in rng.sample(pools[source], count))
shifted_keys = {r['key'] for r in shifted}
calibration = []
for source in sources:
    available = [i for i in pools[source] if f'{source}_{i}' not in shifted_keys]
    calibration.extend(record(source, i) for i in rng.sample(available, 1000))
roles = {'designated': A, 
         'common': common, 
         'validation': validation, 
         'reference': matched + shifted, 
         'calibration': calibration}
assert [len(roles[n]) for n in roles] == [500, 500, 16, 1000, 3000]
sets = [{r['key'] for r in rows} for rows in roles.values()]
assert all(not a & b for i, a in enumerate(sets) for b in sets[i+1:])
# Decode actual inputs before experiment plan.
for rows in roles.values():
    for row in rows:
        with Image.open(datasets / row['dataset'] / row['local_path']) as image:
            image.convert('RGB').load()
plan = {'dataset': catalog, 
        'sources': [catalog] + sources, 
        'seed': 12345, 'roles': roles,
        'training': {'included': [r['key'] for r in A], 'excluded': [r['key'] for r in common]},
        'references': {'original_matched': matched, 'shifted_mixture': shifted},
        'original_holdout_ids': sorted(full_holdout_keys), 
        'development_excluded_ids': [], 
        'development_ids': sorted(development),
        'pair_size': 500, 
        'training_steps': 15625, # batch4
        'design': 'A_only_vs_common_only', 
        'rank': 32, 
        'learning_rate': 3e-4,
        'probe_groups': ['common', 'designated', 'validation'], 'probe_size': 8,
        'membership_basis': 'Recorded finetuning inclusion/exclusion; original pretraining identity follows source working assumptions.'}
folder = root / 'experiments/controlled'
folder.mkdir(parents=True, exist_ok=True)
path = folder / 'plan.json'
if path.exists() and json.loads(path.read_text()) != plan:
    raise ValueError('Fixed plan changed')
path.write_text(json.dumps(plan, indent=2) + '\n')
lookup = {f'{s}_{i}': n for n, (s, i) in enumerate(keys)}
with np.load(cache / 'clip_embeddings.npz') as f:
    emb = f['embedding']
with np.load(cache / 'texture_features.npz') as f:
    lap, fft = f['laplacian'], f['fft']
frame = pd.DataFrame([{'source_dataset': r['dataset'], 
                       'original_index': r['index'],
                       'embedding': emb[lookup[r['key']]], 
                       'laplacian': lap[lookup[r['key']]],
                       'fft': fft[lookup[r['key']]]} for r in calibration])
indices = {r['key']: i for i, r in enumerate(calibration)}
random.seed(12345)
np.random.seed(12345)
torch.manual_seed(12345)
torch.set_num_threads(1)
pairs = []
for number in range(400):
    a, b = split_datasets(frame.copy(), target_samples=500)
    pair = [[indices[f'{r.source_dataset}_{int(r.original_index)}'] for r in side.itertuples()] for side in [a, b]]
    assert all(len(set(side)) == 500 for side in pair) and not set(pair[0]) & set(pair[1])
    pairs.append(pair)
    if (number + 1) % 50 == 0:
        print('SCNS pairs', number + 1, flush=True)
destination = folder / 'calibration_pairs.npz'
if destination.exists():
    with np.load(destination) as saved:
        assert np.array_equal(saved['calibration'], pairs)
else:
    np.savez_compressed(destination, calibration=np.asarray(pairs, dtype=np.int32))
prepare(path, root, datasets)
print('Verified, done', flush=True)
