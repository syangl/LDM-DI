"""
Prepare DOCCI images and human captions for diffusion-model experiments.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import tarfile

from PIL import Image


def prepare(root):
    rows = [json.loads(line) for line in (root / 'raw/docci_descriptions.jsonlines').read_text().splitlines()]
    names = {row['image_file'] for row in rows}
    if len(names) != len(rows) or any(not row['description'].strip() for row in rows):
        raise ValueError('DOCCI descriptions contain duplicate images or empty captions')
    if any(Path(name).name != name for name in names):
        raise ValueError('DOCCI image filenames must not contain directories')
    lookup = {row['image_file']: row for row in rows}
    selected = []
    with tarfile.open(root / 'raw/docci_images.prefix.tar.gz', mode='r|gz') as archive:
        for member in archive:
            name = Path(member.name).name
            if member.isfile() and name in names:
                selected.append(lookup[name])
                if len(selected) == 6000:
                    break
    if len(selected) != 6000 or len({row['image_file'] for row in selected}) != 6000:
        raise ValueError('Expected 6000 distinct described images in the archive')
    selected.sort(key=lambda row: row['example_id'])
    indices = {row['image_file']: index for index, row in enumerate(selected)}
    images = root / 'data/train'
    images.mkdir(parents=True, exist_ok=True)
    processed = 0
    with tarfile.open(root / 'raw/docci_images.prefix.tar.gz', mode='r|gz') as archive:
        for member in archive:
            name = Path(member.name).name
            if member.isfile() and name in indices:
                destination = images / f'{indices[name]}.jpg'
                if not destination.exists():
                    pending = destination.with_suffix('.partial')
                    with archive.extractfile(member) as source, pending.open('wb') as output:
                        shutil.copyfileobj(source, output)
                    pending.replace(destination)
                processed += 1
                if processed == 6000:
                    break

    def read(item):
        index, row = item
        with Image.open(images / f'{index}.jpg') as image:
            image.convert('RGB').load()
            width, height = image.size
        return {'index': index, 'example_id': row['example_id'], 'caption': row['description'],
                'local_path': f'data/train/{index}.jpg', 'width': width, 'height': height}

    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(read, enumerate(selected)))
    result = {'dataset': 'docci', 'source': 'https://google.github.io/docci/', 'license': 'CC BY 4.0',
              'nonmember_basis': 'Treated as nonmembers under the experiment protocol.',
              'selection': 'First 6000 described JPEG entries in the official archive order. No DI results used.',
              'images': records}
    path = root / 'manifest.json'
    if path.exists() and json.loads(path.read_text()) != result:
        raise ValueError('DOCCI manifest changed')
    path.write_text(json.dumps(result, indent=2) + '\n')
    metadata = root / 'metadata'
    metadata.mkdir(exist_ok=True)
    with (metadata / 'meta_docci.jsonl').open('w') as output:
        for row in records:
            output.write(json.dumps(dict(row, source_dataset='docci', original_index=row['example_id'])) + '\n')
    (root / 'info.json').write_text(json.dumps({'name': 'docci', 'num_samples': len(records),
                                               'splits': {'train': len(records)}, 'source': result['source'],
                                               'license': result['license'], 'selection': result['selection']}, indent=2) + '\n')
    print('Prepared DOCCI images and captions:', len(records), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='DOCCI data directory containing raw/')
    prepare(parser.parse_args().root)
