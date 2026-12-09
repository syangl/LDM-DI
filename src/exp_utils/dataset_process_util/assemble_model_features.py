"""
Assemble original model feature views into fixed reference, target and nonmember inputs.
"""
import argparse
import json
from pathlib import Path

import torch


def main(args):
    reference = torch.load(args.reference_inputs, map_location='cpu', weights_only=True)['keys']
    target = torch.load(args.target_inputs, map_location='cpu', weights_only=True)['keys']
    inputs = json.loads(args.trial_inputs.read_text())
    inputs['protocol']['model'] = args.model
    if args.model == 'sdxl-base-1.0':
        inputs['protocol']['calibration_expanded'] = 0
        inputs['protocol']['evaluation_trials'] = 0
    dataset = inputs['suspect_dataset']
    suspect = [f'{dataset}_{index}' for index in inputs['suspect_ids']]
    all_keys = reference + target + suspect
    features = {}
    for dataset in sorted({key.rsplit('_', 1)[0] for key in all_keys}):
        folder = args.output_root / 'features' / dataset / 'experiments/nonmember/mia_features/offline_features'
        protocol = json.loads((folder / f'protocol_{args.model}.json').read_text())
        if protocol['model'] != args.model or 'lora_weights' in protocol:
            raise ValueError('Expected original-model features without an adapter')
        if protocol['global_seed'] != inputs['protocol']['global_seed'] or protocol['resolution'] != 512 or protocol['dtype'] != 'float16':
            raise ValueError('Original-model feature extraction settings changed')
        values = torch.load(folder / f'{dataset}_{args.model}_features_dict.pt', map_location='cpu', weights_only=True)
        expected = {key for key in all_keys if key.rsplit('_', 1)[0] == dataset}
        if values.keys() != expected or any(v.shape != (17,) or not torch.isfinite(v).all() for v in values.values()):
            raise ValueError(f'Feature identities, dimensions or finite values differ: {dataset}')
        features.update(values)
    root = args.output_root / 'experiments/nonmember'
    for name, keys in [('reference', reference), ('target', target)]:
        folder = root / name
        folder.mkdir(parents=True, exist_ok=True)
        torch.save({key: features[key] for key in keys}, folder / f'{name}_features_dict.pt')
        torch.save({'keys': keys}, folder / 'inputs.pt')
    folder = root / 'mia_features/offline_features'
    folder.mkdir(parents=True, exist_ok=True)
    torch.save({key: features[key] for key in suspect}, folder / f'{dataset}_{args.model}_features_dict.pt')
    folder = root / 'evaluation'
    folder.mkdir(exist_ok=True)
    (folder / 'trial_inputs.json').write_text(json.dumps(inputs, indent=2) + '\n')
    (folder / 'protocol.json').write_text(json.dumps(inputs['protocol'], indent=2) + '\n')
    print('Assembled original-model features. Calibration and evaluation have not run.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--model', choices=['sdxl-base-1.0'], required=True)
    parser.add_argument('--reference-inputs', type=Path, required=True)
    parser.add_argument('--target-inputs', type=Path, required=True)
    parser.add_argument('--trial-inputs', type=Path, required=True)
    main(parser.parse_args())
