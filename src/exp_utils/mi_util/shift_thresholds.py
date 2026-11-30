"""
Compare frozen thresholds across measured nonmember shift conditions.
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

from exp_utils.dataset_process_util.distribution_metrics import fit_c2st, calc_texture_shift


def create_candidates(root, seed):
    keys = [tuple(x) for x in json.loads((root / 'images.json').read_text())]
    lookup = {key: i for i, key in enumerate(keys)}
    development = [lookup[tuple(x)] for x in json.loads((root / 'development_images.json').read_text())]
    with np.load(root / 'pairs.npz') as saved:
        evaluation = saved['evaluation'][-1].flatten().tolist()
    with np.load(root / 'clip_embeddings.npz') as saved:
        embedding = saved['embedding']
    with np.load(root / 'texture_features.npz') as saved:
        lap, fft = saved['laplacian'], saved['fft']
    sources = sorted({keys[i][0] for i in evaluation})
    totals = [sum(keys[i][0] == source for i in evaluation) for source in sources]
    balanced = np.array(totals) // 2
    balanced[0] += 1000 - balanced.sum()
    extreme = np.array([totals[0], 1000 - totals[0], 0])
    rng = random.Random(seed)
    rows, pairs = [], {}

    for group, pool in [('development', development), ('evaluation', evaluation)]:
        for level in range(15):
            counts = np.rint(balanced + (extreme - balanced) * level / 14).astype(int)
            counts[1] += 1000 - counts.sum()
            for repeat in range(3):
                a, b = [], []
                for source, total, count in zip(sources, totals, counts):
                    chosen = rng.sample([i for i in pool if keys[i][0] == source], total)
                    a.extend(chosen[:count])
                    b.extend(chosen[count:])
                a, b = [sorted(side, key=lambda i: keys[i]) for side in (a, b)]
                acc, _, _ = fit_c2st(embedding[a], embedding[b], seed)
                txt = calc_texture_shift(lap[a], lap[b], fft[a], fft[b])
                name = f'{group}_{level}_{repeat}'
                pairs[name] = [a, b]
                rows.append(dict(group=group, name=name, level=level,
                                 delta_sem=2 * abs(2 * acc - 1), delta_txt=txt))
    distances = pd.DataFrame(rows)
    return distances, pairs


def prepare(root, seed):
    inputs = json.loads((root / 'protocol.json').read_text())
    if inputs['global_seed'] != seed or inputs['dataset_total_num'] != 1000:
        raise ValueError('Shift comparison requires the original seed and 1,000-image pairs')
    output = root / 'shift_thresholds'
    output.mkdir(exist_ok=True)
    if (output / 'pairs.npz').exists():
        return
    distances, pairs = create_candidates(root, seed)
    reference = pd.read_csv(root / 'distances.csv').query('group == "scns"')
    centers = reference.delta_sem.quantile([.1, .5, .9]).to_numpy()
    limit_sem, limit_txt = reference.delta_sem.max(), reference.delta_txt.max()
    txt_center = reference.delta_txt.median()
    edges = np.r_[0, (centers[:-1] + centers[1:]) / 2, limit_sem + 1e-6]
    selection, selected_pairs = [], {}
    # Select three semantic shift condition, low, medium, and high, from both the development and evaluation sets, 
    # while ensuring that both the semantic distance and the texture distance remain within the measured range of the SCNS calibration samples.
    for group in ['development', 'evaluation']:
        for index, center in enumerate(centers):
            candidates = distances[(distances.group == group) &
                                    (distances.delta_sem >= edges[index]) &
                                    (distances.delta_sem < edges[index + 1]) &
                                    (distances.delta_txt <= limit_txt)]
            if candidates.empty:
                raise ValueError(f'No measured candidate for {group} stratum {index}')
            costs = ((candidates.delta_sem - center) / limit_sem)**2 + ((candidates.delta_txt - txt_center) / limit_txt)**2
            row = candidates.loc[costs.idxmin()].to_dict()
            row['condition'] = ['low', 'medium', 'high'][index]
            selection.append(row)
            selected_pairs[f'{group}_{row["condition"]}'] = pairs[row['name']]
    distances.to_csv(output / 'candidates.csv', index=False)
    (output / 'selection.json').write_text(json.dumps(selection, indent=2) + '\n')
    protocol = dict(global_seed=seed, semantic_centers=centers.tolist(), semantic_edges=edges.tolist(),
                    texture_center=txt_center, texture_upper=limit_txt,
                    distance_scope='observed SCNS envelope, not a population guarantee',
                    development_pairs=3, repeats_per_pair=100, quantile_percent=99.9,
                    quantile_method='linear', decision='t > threshold',
                    evaluation_scope='nonmember shift varies, original target and CLIP-KNN reference fixed',
                    development_evaluation_images_disjoint=True)
    (output / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    np.savez_compressed(output / 'pairs.npz', **selected_pairs)


def run(args, root, features):
    from exp_utils.mi_util.calibration_baselines import PairLoader
    from main_ttest import process_single_pair

    if args.dataset_total_num != 1000 or args.split_times != 100:
        raise ValueError('Shift comparison uses 1,000-image pairs and 100 splits per pair')
    output = root / 'shift_thresholds'
    directory = output / args.model_name
    directory.mkdir(exist_ok=True)
    with np.load(output / 'pairs.npz') as saved:
        jobs = dict(saved)
    loader = PairLoader(features, jobs)
    # Complete development fits and save thresholds before evaluation begins.
    for group in ['development', 'evaluation']:
        if group == 'evaluation':
            values = np.concatenate([np.load(directory / f'development_{name}.npz')['t_statistic']
                                     for name in ['low', 'medium', 'high']])
            original = json.loads((root / args.model_name / 'thresholds.json').read_text())
            thresholds = dict(standard=original['standard'], scns=original['scns'],
                              development_shifted=float(np.percentile(values, 99.9)))
            threshold_file = directory / 'thresholds.json'
            if threshold_file.exists():
                if json.loads(threshold_file.read_text()) != thresholds:
                    raise ValueError('Development thresholds changed: use a new output root')
            else:
                threshold_file.write_text(json.dumps(thresholds, indent=2) + '\n')
        for name in ['low', 'medium', 'high']:
            job = f'{group}_{name}'
            destination = directory / f'{job}.npz'
            if destination.exists():
                continue
            records, _ = process_single_pair(loader, job, 'D_base_1', 'D_base_2', None, None,
                                             100, 500, seed=args.global_seed)
            pending = destination.with_suffix('.partial.npz')
            np.savez_compressed(pending, t_statistic=[r['t_statistic'] for r in records],
                                predictions=np.stack([r['predictions'] for r in records]),
                                weights=np.stack([r['weights'] for r in records]),
                                bias=[r['bias'] for r in records])
            pending.replace(destination)


def export(root):
    output = root / 'shift_thresholds'
    selection = json.loads((output / 'selection.json').read_text())
    rows = []
    for model in ['stable-diffusion-v1p5', 'commoncanvas-s-c', 'kandinsky-3']:
        directory = output / model
        thresholds = json.loads((directory / 'thresholds.json').read_text())
        with np.load(root / model / 'scns.npz') as saved:
            positive = saved['original_sushold']
        for row in selection:
            if row['group'] != 'evaluation':
                continue
            with np.load(directory / f'evaluation_{row["condition"]}.npz') as saved:
                negative = saved['t_statistic']
            for method, tau in thresholds.items():
                rows.append(dict(model=model, condition=row['condition'], delta_sem=row['delta_sem'],
                                 delta_txt=row['delta_txt'], method=method, threshold=tau,
                                 false_positives=int(np.sum(negative > tau)), null_repeats=len(negative),
                                 detections=int(np.sum(positive > tau)), target_repeats=len(positive),
                                 fpr=float(np.mean(negative > tau)), tpr=float(np.mean(positive > tau))))
    pd.DataFrame(rows).to_csv(root.parent / 'shift_thresholds_summary.csv', index=False)


if __name__ == '__main__':
    from exp_utils.config_util.attack_config import attack_args
    from exp_utils.dataset_process_util.meta_feature_manager import create_loader

    torch.set_num_threads(1)
    cache = Path(attack_args.output_root) / 'experiments/calibration_baselines/cache'
    prepare(cache, attack_args.global_seed)
    with np.load(cache / 'shift_thresholds/pairs.npz') as saved:
        needed = set(np.concatenate(list(saved.values())).flatten().tolist())
    keys = json.loads((cache / 'images.json').read_text())
    loader = create_loader()
    features = {i: loader.get_feature_by_original_index(*keys[i]) for i in needed}
    run(attack_args, cache, features)
