"""
Generate image-index pairs for SCNS calibration and nonmember evaluation.

Read the reference image mapping, saved SCNS pairs, prepared source-pool table,
suspect image manifest, and evaluation/protocol.json. Retain the saved pairs,
generate additional SCNS pairs, and sample separate development and evaluation subsets. 
Save all indices in trials.npz and their image-ID mapping and settings in trial_inputs.json 
under experiments/nonmember/evaluation/.
"""
import json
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


def main():
    args = attack_args
    root = Path(args.output_root) / 'experiments/nonmember'
    output = root / 'evaluation'
    protocol = json.loads((output / 'protocol.json').read_text())
    reference = torch.load(root / 'reference/inputs.pt', map_location='cpu', weights_only=True)
    lookup = {key: i for i, key in enumerate(reference['keys'])}
    cache = Path(args.calibration_cache)
    old_keys = json.loads((cache / 'images.json').read_text())
    with np.load(cache / 'pairs.npz') as saved:
        original = np.array([[[lookup[f'{old_keys[i][0]}_{old_keys[i][1]}'] for i in side]
                              for side in pair] for pair in saved['scns']], dtype=np.int32)
    prepared = pd.read_pickle(args.prepared_features)
    if prepared.attrs.get('texture_fft_axes') != 'spatial' or prepared.attrs.get('image_resolution') != 224:
        raise ValueError('Expected the saved spatial-FFT SCNS pool at 224x224')
    pool_keys = {f'{row.source_dataset}_{int(row.original_index)}' for row in prepared.itertuples()}
    if not pool_keys <= lookup.keys():
        raise ValueError('SCNS pool contains images absent from the fixed reference pool')
    manifest = json.loads(Path(args.image_manifest).read_text())
    suspect_ids = [row['index'] for row in manifest['images']]
    if len(suspect_ids) != protocol['suspect_pool_size'] or len(set(suspect_ids)) != len(suspect_ids):
        raise ValueError('Suspect pool differs from the approved protocol')
    inputs = {'protocol': protocol, 'reference_keys': reference['keys'], 'suspect_ids': suspect_ids,
              'scns_pool_keys': sorted(pool_keys), 'original_pair_count': len(original),
              'expanded_rule': 'Fresh draws from original SCNS generator; original 400 kept separately',
              'development_trials': 100, 'numpy_version': np.__version__}
    path = output / 'trial_inputs.json'
    if path.exists() and json.loads(path.read_text()) != inputs:
        raise ValueError('Trial inputs changed: use a separate output_root')
    path.write_text(json.dumps(inputs, indent=2) + '\n')
    destination = output / 'trials.npz'
    if destination.exists():
        print(f'Using frozen trial IDs at {destination}')
        return
    random.seed(protocol['global_seed'])
    np.random.seed(protocol['global_seed'])
    torch.manual_seed(protocol['global_seed'])
    expanded = []
    # Generate additional calibration pairs, then sample development and evaluation subsets.
    for number in range(protocol['calibration_expanded']):
        a, b = split_datasets(prepared.copy())
        sides = [[lookup[f'{row.source_dataset}_{int(row.original_index)}'] for row in frame.itertuples()]
                 for frame in [a, b]]
        if any(len(side) != protocol['suspect_images_per_trial'] for side in sides) or set(sides[0]) & set(sides[1]):
            raise ValueError('SCNS produced an invalid calibration pair')
        expanded.append(sides)
        if (number + 1) % 25 == 0:
            print(f'SCNS pairs: {number + 1}/{protocol["calibration_expanded"]}', flush=True)
    development = [random.sample(range(len(suspect_ids)), protocol['suspect_images_per_trial'])
                   for _ in range(inputs['development_trials'])]
    evaluation = [random.sample(range(len(suspect_ids)), protocol['suspect_images_per_trial'])
                  for _ in range(protocol['evaluation_trials'])]
    pending = destination.with_suffix('.partial.npz')
    np.savez_compressed(pending, original=original, expanded=np.asarray(expanded, dtype=np.int32),
                        development=np.asarray(development, dtype=np.int32),
                        evaluation=np.asarray(evaluation, dtype=np.int32))
    pending.replace(destination)
    print(f'Saved calibration and independent-draw IDs to {destination}', flush=True)


if __name__ == '__main__':
    main()
