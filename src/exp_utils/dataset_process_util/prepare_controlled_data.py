"""
Create disjoint DOCCI subsets for paired diffusion-model fine-tuning.

Read an image manifest and split its records with seed 12345 into 2000 shared training images, 
1000 designated targets, 1000 replacements, and 2000 nonmember evaluation images. 
Build a same-source reference set and a reference set mixing DOCCI with the external source pool. 
Save image records and both training lists in plan.json.
"""
import argparse
import json
import os
from pathlib import Path
import random


def prepare(manifest_path, reference_manifest, output_root):
    manifest_path = manifest_path.resolve()
    source = json.loads(manifest_path.read_text())
    rows = sorted(source['images'], key=lambda row: row['index'])
    if len(rows) < 6000 or len({row['index'] for row in rows}) != len(rows):
        raise ValueError('Expected at least 6000 distinct image records')
    rng = random.Random(12345)
    rng.shuffle(rows)
    roles = {}
    start = 0
    for name, count in [('common', 2000), ('designated', 1000), ('replacement', 1000), ('nonmember', 2000)]:
        roles[name] = rows[start:start + count]
        start += count
    ids = {name: [row['index'] for row in records] for name, records in roles.items()}
    assert len({index for values in ids.values() for index in values}) == 6000
    training = {'included': ids['common'] + ids['designated'],
                'excluded': ids['common'] + ids['replacement']}
    references = {'same_source': [{'dataset': source['dataset'], 'index': index}
                                  for index in rng.sample(ids['nonmember'], 1000)],
                  'mixed_source': [{'dataset': source['dataset'], 'index': index}
                                   for index in rng.sample(ids['nonmember'], 500)]}
    external = json.loads(reference_manifest.read_text())['source_indices']
    for dataset, count in [('coco_2017_val', 167), ('laion2b_multi_translated', 167), ('nocaps', 166)]:
        references['mixed_source'].extend({'dataset': dataset, 'index': index}
                                          for index in rng.sample(sorted(external[dataset]), count))
    assert all(len({(row['dataset'], row['index']) for row in values}) == 1000 for values in references.values())
    result = {'manifest': str(manifest_path), 'dataset': source['dataset'], 'seed': 12345,
              'initialization': 'same pretrained base weights and same LoRA initialization',
              'roles': roles, 'training': training, 'references': references,
              'membership_basis': source['nonmember_basis']}
    folder = output_root / 'experiments/controlled'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'plan.json'
    if path.exists() and json.loads(path.read_text()) != result:
        raise ValueError('Controlled input lists changed: use a separate output_root')
    path.write_text(json.dumps(result, indent=2) + '\n')
    for name, records in [('nonmember', roles['nonmember']),
                          ('evaluation', roles['designated'] + roles['nonmember'])]:
        view = dict(source)
        view['images'] = [dict(row, local_path=os.path.relpath(manifest_path.parent / row['local_path'], folder))
                          for row in records]
        (folder / f'{name}_manifest.json').write_text(json.dumps(view, indent=2) + '\n')
    print('Saved fine-tuning image roles:', {name: len(values) for name, values in ids.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image_manifest', type=Path, required=True)
    parser.add_argument('--reference_manifest', type=Path, required=True)
    parser.add_argument('--output_root', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.image_manifest, args.reference_manifest, args.output_root)
