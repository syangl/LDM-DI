"""
Prepare random null pairs and hold-out shift conditions.
"""
import json
import os
from pathlib import Path
import random
import sys
import tempfile

import numpy as np
import pandas as pd
import torch

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from exp_utils.config_util.attack_config import attack_args
from exp_utils.dataset_process_util.meta_feature_manager import create_loader
from calculate_threshold_fpr import sample_calibration_pairs


def prepare_pairs(args):
    root = Path(args.output_root) / 'experiments/calibration_baselines/cache'
    root.mkdir(parents=True, exist_ok=True)
    shared = Path(args.rq2_root) if args.rq2_root else Path(args.output_root) / 'experiments/shared_res/RQ2_RQ5_calibration_pool'
    metadata = Path(args.metadata_root) if args.metadata_root else Path(args.output_root) / 'experiments/shared_res/datasets'
    protocol = {'global_seed': args.global_seed, 'k_base': args.k_base, 'num_pairs': args.num_pairs,
                'split_times': args.split_times, 'dataset_total_num': args.dataset_total_num,
                'shared': str(shared.resolve()), 'metadata': str(metadata.resolve()),
                'local_dataset_path': str(Path(args.local_dataset_path).resolve()),
                'target_reference': 'original CLIP-KNN pair, unchanged',
                'development_excludes': 'all target, CLIP-KNN reference and FPR evaluation images',
                'prepared_features': str(Path(args.prepared_features).resolve()) if args.prepared_features else None}
    if (root / 'protocol.json').exists():
        if json.loads((root / 'protocol.json').read_text()) != protocol:
            raise ValueError('Baseline inputs changed: use a new output_root')
    else:
        (root / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    prepared = pd.read_pickle(shared / 'intermediate/prepared_df.pkl')
    if (root / 'pairs.npz').exists():
        return root, prepared

    # Separate calibration images from the fixed evaluation pool.
    keys = [(r.source_dataset, int(r.original_index)) for r in prepared.itertuples()]
    calibration_size = len(keys)
    loader = create_loader()
    hold = [loader.load_hold_out_metadata(f'D_hold_out_{i}') for i in (1, 2)]
    for rows in hold:
        keys.extend((r['source_dataset'], int(r['original_index'])) for r in rows)
    targets = {}
    for name in ['laion_aesthetics_v2_5p0', 'commoncatalog_cc_by_sa']:
        rows = loader.load_single_dataset_metadata(name)
        targets[name] = np.arange(len(keys), len(keys) + len(rows), dtype=np.int32)
        keys.extend((r['source_dataset'], int(r['original_index'])) for r in rows)
    if len(set(keys)) != len(keys):
        raise ValueError('Calibration, evaluation or target image IDs overlap')
    lookup = {key: i for i, key in enumerate(keys)}
    sources = sorted(prepared.source_dataset.unique())
    reserved = set(keys[calibration_size:])
    references = {}
    for name in targets:
        rows = loader.load_hold_out_metadata(f'D_hold_out_{name}')
        reference = [(r['source_dataset'], int(r['original_index'])) for r in rows]
        references[f'reference_{name}'] = np.array([lookup[key] for key in reference], dtype=np.int32)
        reserved.update(reference)
    development = [key for key in keys[:calibration_size] if key not in reserved]
    (root / 'development_images.json').write_text(json.dumps(development) + '\n')
    (root / 'target_pairs.json').write_text(json.dumps({name: [
        [keys[i] for i in targets[name]], [keys[i] for i in references[f'reference_{name}']]] for name in targets}, indent=2) + '\n')
    selected = [int(name.split('_')[1]) for name in sample_calibration_pairs(
        [f'pair_{i}' for i in range(1, args.num_pairs + 1)], args.k_base)]
    rng = random.Random(args.global_seed)
    scns = []
    for pair in selected:
        sides = []
        for side in (1, 2):
            rows = json.loads((metadata / f'D_base/pair_{pair}_base{side}.json').read_text())
            sides.append([lookup[r['source_dataset'], int(r['original_index'])] for r in rows])
        if any(len(side) != args.dataset_total_num for side in sides) or set(sides[0]) & set(sides[1]):
            raise ValueError(f'Invalid original calibration pair {pair}')
        scns.append(sides)

    # Fix three source compositions before measuring distances or DI scores.
    original = [[lookup[r['source_dataset'], int(r['original_index'])] for r in rows] for rows in hold]
    evaluation_ids = original[0] + original[1]
    total = np.array([sum(keys[i][0] == s for i in evaluation_ids) for s in sources])
    original_counts = np.array([sum(keys[i][0] == s for i in original[0]) for s in sources])
    balanced = total // 2
    balanced[np.flatnonzero(total % 2)[:args.dataset_total_num - balanced.sum()]] += 1
    mid = (balanced + original_counts) // 2
    remainder = (balanced + original_counts) % 2
    for idx in np.flatnonzero(remainder)[:args.dataset_total_num - mid.sum()]:
        mid[idx] += 1
    conditions = []
    for counts in [balanced, mid]:
        sides = [[], []]
        for source, count in zip(sources, counts):
            chosen = [i for i in evaluation_ids if keys[i][0] == source]
            rng.shuffle(chosen)
            sides[0].extend(chosen[:count])
            sides[1].extend(chosen[count:])
        for side in sides:
            rng.shuffle(side)
        conditions.append(sides)
    conditions.append(original)
    names = ['balanced', 'intermediate', 'original']
    arrays = {'scns': np.array(scns, dtype=np.int32),
              'evaluation': np.array(conditions, dtype=np.int32), 'pair_ids': np.array(selected), **targets, **references}
    (root / 'images.json').write_text(json.dumps(keys) + '\n')
    (root / 'conditions.json').write_text(json.dumps(names) + '\n')
    np.savez_compressed(root / 'pairs.npz', **arrays)
    return root, prepared


def prepare_development_random(args, root):
    if (root / 'development_random_pairs.npz').exists():
        return
    keys = [tuple(key) for key in json.loads((root / 'images.json').read_text())]
    development = {tuple(key) for key in json.loads((root / 'development_images.json').read_text())}
    candidates = [i for i, key in enumerate(keys) if key in development]
    rng = random.Random(args.global_seed)
    pairs = []
    for _ in range(args.k_base):
        chosen = rng.sample(candidates, 2 * args.dataset_total_num)
        pairs.append([chosen[:args.dataset_total_num], chosen[args.dataset_total_num:]])
    np.savez_compressed(root / 'development_random_pairs.npz', pairs=np.array(pairs, dtype=np.int32))


def measure_pairs(args, root, prepared):
    import clip
    from PIL import Image
    from torchvision.transforms.functional import to_tensor
    from exp_utils.dataset_process_util.emp_null_sample import compute_metrics
    from exp_utils.dataset_process_util.distribution_metrics import fit_c2st, calc_texture_shift

    torch.set_num_threads(args.workers)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    keys = [tuple(key) for key in json.loads((root / 'images.json').read_text())]
    def load_images(batch_keys):
        imgs = []
        for source, idx in batch_keys:
            split = 'train' if source in ['laion_aesthetics_v2_5p0', 'commoncatalog_cc_by_sa'] else 'val'
            path = Path(args.local_dataset_path) / source / f'data/{split}/{idx}.jpg'
            with Image.open(path) as image:
                imgs.append(to_tensor(image.convert('RGB').resize((224, 224))) * 2 - 1)
        return torch.stack(imgs).to(device)

    measured = None
    if args.prepared_features:
        measured = pd.read_pickle(args.prepared_features)
        if measured.attrs.get('texture_fft_axes') != 'spatial' or measured.attrs.get('image_resolution') != 224:
            raise ValueError('Expected spatial-FFT image features at 224x224')
        measured['original_index'] = measured['original_index'].astype(int)
        measured = measured.set_index(['source_dataset', 'original_index']).loc[keys]
    clip_file = root / 'clip_embeddings.npz'
    if not clip_file.exists():
        if measured is not None:
            np.savez_compressed(clip_file, embedding=np.stack(measured.embedding).astype(np.float32))
        else:
            # Preserve the SCNS image transform and its saved CLIP embeddings.
            model, _ = clip.load(os.environ.get('CLIP_MODEL_PATH', 'ViT-B/32'), 
                                 device=device,
                                 download_root=str(Path(tempfile.gettempdir()) / 'tifs_clip'))
            model.eval()
            embeddings = list(prepared.embedding)
            for start in range(len(prepared), len(keys), 32):
                imgs = load_images(keys[start:start + 32])
                with torch.no_grad():
                    values = model.encode_image(imgs)
                    values = values / values.norm(dim=-1, keepdim=True)
                embeddings.extend(values.cpu().numpy())
                print(f'CLIP features: {min(start + 32, len(keys))}/{len(keys)}', flush=True)
            np.savez_compressed(clip_file, embedding=np.array(embeddings, dtype=np.float32))
    texture_file = root / 'texture_features.npz'
    if not texture_file.exists():
        if measured is not None:
            np.savez_compressed(texture_file, laplacian=measured.laplacian.to_numpy(), fft=measured.fft.to_numpy())
        else:
            laplacian, fft = [], []
            for start in range(0, len(keys), 64):
                metrics = compute_metrics(load_images(keys[start:start + 64]))
                laplacian.extend(metrics['laplacian'])
                fft.extend(metrics['fft'])
            np.savez_compressed(texture_file, laplacian=laplacian, fft=fft)
    distance_file = root / 'distances.csv'
    previous = pd.read_csv(distance_file, dtype={'pair': str}, float_precision='round_trip').to_dict('records') if distance_file.exists() else []
    measured_pairs = {(row['group'], row['pair']) for row in previous}
    torch.set_num_threads(1)
    with np.load(clip_file) as clip_features, np.load(texture_file) as texture_features, np.load(root / 'pairs.npz') as pairs:
        embedding = clip_features['embedding']
        laplacian, fft = texture_features['laplacian'], texture_features['fft']
        rows = previous
        jobs = [('scns', str(pair), sides) for pair, sides in zip(pairs['pair_ids'], pairs['scns'])]
        with np.load(root / 'development_random_pairs.npz') as development_random:
            jobs.extend(('development_random', str(pair), sides) for pair, sides in zip(pairs['pair_ids'], development_random['pairs']))
        names = json.loads((root / 'conditions.json').read_text())
        jobs.extend(('fpr', name, sides) for name, sides in zip(names, pairs['evaluation']))
        jobs.extend((target, 'original_knn', [pairs[target], pairs[f'reference_{target}']]) for target in
                    ['laion_aesthetics_v2_5p0', 'commoncatalog_cc_by_sa'])
        for group, pair, sides in jobs:
            if (group, pair) in measured_pairs:
                continue
            a, b = [sorted(side, key=lambda i: keys[i]) for side in sides]
            acc, _, _ = fit_c2st(embedding[a], embedding[b], args.global_seed)
            texture = calc_texture_shift(laplacian[a], laplacian[b], fft[a], fft[b])
            rows.append({'group': group, 'pair': pair, 'delta_sem': 2 * abs(2 * acc - 1), 'delta_txt': texture})
            if len(rows) % 50 == 0:
                print(f'Distances: {len(rows)}/{len(jobs)}', flush=True)
    pd.DataFrame(rows).to_csv(root / 'distances.csv', index=False)


if __name__ == '__main__':
    root, prepared = prepare_pairs(attack_args)
    prepare_development_random(attack_args, root)
    measure_pairs(attack_args, root, prepared)
