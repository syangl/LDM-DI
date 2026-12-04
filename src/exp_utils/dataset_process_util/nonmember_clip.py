"""
Extract CLIP image embeddings for reference-image selection.

Read images from --image_manifest, resize RGB inputs to 224x224, 
normalize with mean and standard deviation 0.5, and encode them with CLIP ViT-B/32.
Save image IDs and L2-normalized 512-dimensional vectors in suspect_embeddings.npz,
with preprocessing settings in protocol.json, under experiments/nonmember/clip/.
Image paths use local_path when present, otherwise images/<index>.jpg.
"""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from exp_utils.config_util.attack_config import attack_args
from exp_utils.dataset_process_util.clip_knn import DistributionOverlapFinder


def main():
    args = attack_args
    manifest = json.loads(Path(args.image_manifest).read_text())
    rows = manifest['images']
    output = Path(args.output_root) / 'experiments/nonmember/clip'
    output.mkdir(parents=True, exist_ok=True)
    protocol = {'images': rows, 'model': 'ViT-B/32', 'resolution': 224,
                'normalization': 'RGB resize, ToTensor, mean=0.5, std=0.5',
                'embedding': 'L2-normalized image embedding'}
    path = output / 'protocol.json'
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError('CLIP inputs changed: use a separate output_root')
    path.write_text(json.dumps(protocol, indent=2) + '\n')
    destination = output / 'suspect_embeddings.npz'
    if destination.exists():
        with np.load(destination) as saved:
            if (saved['indices'].tolist() != [row['index'] for row in rows]
                    or saved['embedding'].shape != (len(rows), 512)
                    or not np.isfinite(saved['embedding']).all()):
                raise ValueError('Invalid saved suspect CLIP embeddings')
        print(f'Using completed CLIP embeddings at {destination}')
        return
    finder = DistributionOverlapFinder()
    features = []
    for start in range(0, len(rows), 64):
        images = []
        for row in rows[start:start + 64]:
            with Image.open(Path(args.image_manifest).parent / row.get('local_path', f"images/{row['index']}.jpg")) as image:
                images.append(finder.preprocess(image.convert('RGB').resize((224, 224))))
        features.append(finder.extract_features(images))
    embedding = np.vstack(features).astype(np.float32)
    if embedding.shape != (len(rows), 512) or not np.isfinite(embedding).all():
        raise ValueError('Invalid extracted suspect CLIP embeddings')
    pending = destination.with_suffix('.partial.npz')
    np.savez_compressed(pending, indices=[row['index'] for row in rows], embedding=embedding)
    pending.replace(destination)
    print(f'Saved {len(rows)} suspect CLIP embeddings at {destination}', flush=True)


if __name__ == '__main__':
    main()
