"""
Check independent image representations against DI statistics and errors.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
import json
import multiprocessing
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from exp_utils.dataset_process_util.distribution_metrics import fit_c2st


def extract(args, root, keys):
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel

    destination = root / 'embedding.npz'
    if destination.exists():
        with np.load(destination) as saved:
            return saved['embedding']
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for this image feature extraction run')
    processor = AutoImageProcessor.from_pretrained(args.representation_model)
    model = AutoModel.from_pretrained(args.representation_model).eval().to('cuda')
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    features = []
    # Encode each source image once, then reuse normalized class-token features.
    with torch.inference_mode():
        for offset in range(0, len(keys), args.representation_batch_size):
            images = []
            for source, idx in keys[offset:offset + args.representation_batch_size]:
                split = 'train' if source in ['laion_aesthetics_v2_5p0', 'commoncatalog_cc_by_sa'] else 'val'
                path = Path(args.local_dataset_path) / source / f'data/{split}/{idx}.jpg'
                with Image.open(path) as image:
                    images.append(image.convert('RGB').resize((224, 224)))
            inputs = processor(images=images, do_resize=False, do_center_crop=False,
                               return_tensors='pt').to('cuda')
            values = model(**inputs).last_hidden_state[:, 0].float()
            values = torch.nn.functional.normalize(values, dim=1)
            features.append(values.cpu().numpy())
            if offset == 0 or (offset + len(images)) % 1000 == 0:
                print(f'DINOv2: {offset + len(images)}/{len(keys)} images', flush=True)
    embedding = np.concatenate(features)
    if embedding.shape != (len(keys), 768) or not np.isfinite(embedding).all():
        raise ValueError('Expected finite 768-dimensional DINOv2-B/14 image features')
    np.savez_compressed(destination, embedding=embedding)
    (root / 'extraction.json').write_text(json.dumps({
        'images': len(keys), 
        'seconds': time.perf_counter() - start,
        'gpu': torch.cuda.get_device_name(), 
        'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
        'processor': processor.to_dict(), 
        'image_view': 'RGB resize 224x224, matching the saved CLIP image view',
        'processor_overrides': {'do_resize': False, 'do_center_crop': False},
        'feature': 'L2-normalized class token, float32',
        'model_config': model.config.to_dict(),
    }, indent=2) + '\n')
    del model
    torch.cuda.empty_cache()
    return embedding


def init_measure(embedding):
    global image_features
    image_features = embedding
    torch.set_num_threads(1)


def measure(job):
    name, sides, seed = job
    acc, classifier, split = fit_c2st(image_features[sides[0]], image_features[sides[1]], seed)
    return dict(name=name, delta_dino=2 * abs(2 * acc - 1), accuracy=acc,
                weights=classifier[0].weight.detach().numpy()[0],
                bias=classifier[0].bias.detach().numpy()[0], split=split)


def detect(job):
    model, name, sides, keys, feature_root, destination, seed = job
    from exp_utils.config_util.attack_config import attack_args
    from exp_utils.dataset_process_util.meta_feature_manager import MetadataFeatureLoader
    from exp_utils.mi_util.calibration_baselines import PairLoader
    from main_ttest import process_single_pair

    torch.set_num_threads(1)
    attack_args.model_name = model
    loader = MetadataFeatureLoader(feature_output_dir=feature_root)
    features = {int(i): loader.get_feature_by_original_index(*keys[int(i)]) for i in sides.flatten()}
    records, _ = process_single_pair(PairLoader(features, {name: sides}), name,
                                     'D_base_1', 'D_base_2', None, None, 100, 500, seed=seed)
    pending = destination.with_suffix('.partial.npz')
    np.savez_compressed(pending, t_statistic=[r['t_statistic'] for r in records],
                        predictions=np.stack([r['predictions'] for r in records]),
                        weights=np.stack([r['weights'] for r in records]),
                        bias=[r['bias'] for r in records])
    pending.replace(destination)
    return model, name


def export(root, cache, distances):
    from scipy.stats import rankdata, spearmanr

    models = ['stable-diffusion-v1p5', 'commoncanvas-s-c', 'kandinsky-3']
    rows, originals, correlations = [], [], []
    reference = distances[distances.group == 'scns']
    limits = reference[['delta_sem', 'delta_txt']].max()
    distances = distances.copy()
    distances['within_original_envelope'] = ((distances.delta_sem <= limits.delta_sem) &
                                               (distances.delta_txt <= limits.delta_txt))
    distances['dino_reference_percentile'] = [100 * np.mean(reference.delta_dino <= value)
                                               for value in distances.delta_dino]
    reference[['delta_sem', 'delta_txt', 'delta_dino']].describe(
        percentiles=[.05, .5, .95]).to_csv(root / 'reference.csv')
    for model in models:
        thresholds = json.loads((cache / model / 'thresholds.json').read_text())
        with np.load(cache / model / 'scns.npz') as saved:
            target = 'commoncatalog_cc_by_sa' if model == 'commoncanvas-s-c' else 'laion_aesthetics_v2_5p0'
            for name, values in [('fpr', saved['original_holdhold']),
                                 (target, saved['original_sushold'])]:
                original = distances.loc[distances.name == name].iloc[0].to_dict()
                for method in ['standard', 'scns']:
                    originals.append(dict(original, model=model, method=method,
                                          threshold=thresholds[method], rejections=int(np.sum(values > thresholds[method])),
                                          repeats=len(values), rate=float(np.mean(values > thresholds[method])),
                                          mean_t=float(np.mean(values))))
        for row in distances[distances.group == 'evaluation'].to_dict('records'):
            with np.load(root / model / f'{row["name"]}.npz') as saved:
                values = saved['t_statistic']
            for method in ['standard', 'scns']:
                rows.append(dict(row, model=model, method=method, threshold=thresholds[method],
                                 false_positives=int(np.sum(values > thresholds[method])), repeats=len(values),
                                 fpr=float(np.mean(values > thresholds[method])), mean_t=float(values.mean())))
    table = pd.DataFrame(rows)
    table.to_csv(root / 'evaluation.csv', index=False)
    original_table = pd.DataFrame(originals)
    original_table.to_csv(root / 'original.csv', index=False)
    summaries = []
    # Describe associations across fixed pairs, with the original distance envelope as a secondary scope.
    for model in models:
        model_rows = table[table.model == model]
        for scope, scoped in [('all_candidates', model_rows),
                              ('original_envelope', model_rows[model_rows.within_original_envelope])]:
            for method in ['standard', 'scns']:
                frame = scoped[scoped.method == method]
                summaries.append(dict(model=model, scope=scope, method=method, pairs=len(frame),
                                      false_positives=int(frame.false_positives.sum()),
                                      repeated_splits=int(frame.repeats.sum()),
                                      mean_pair_fpr=float(frame.fpr.mean())))
            frame = scoped[scoped.method == 'standard']
            controls = np.column_stack([np.ones(len(frame)), rankdata(frame.delta_sem), rankdata(frame.delta_txt)])
            dino = rankdata(frame.delta_dino)
            residual_dino = dino - controls @ np.linalg.lstsq(controls, dino, rcond=None)[0]
            for outcome in ['mean_t', 'fpr']:
                values = rankdata(frame[outcome])
                residual = values - controls @ np.linalg.lstsq(controls, values, rcond=None)[0]
                correlations.append(dict(model=model, scope=scope, outcome=outcome, pairs=len(frame),
                                         spearman=float(spearmanr(dino, values).statistic),
                                         partial_spearman=float(np.corrcoef(residual_dino, residual)[0, 1])))
    pd.DataFrame(summaries).to_csv(root / 'summary.csv', index=False)
    pd.DataFrame(correlations).to_csv(root / 'associations.csv', index=False)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
    titles = ['SD-v1-5', 'CommonCanvas-S-C', 'Kandinsky-3']
    for ax, model, title in zip(axes, models, titles):
        for index, (method, marker) in enumerate([('standard', 'o'), ('scns', '^')]):
            frame = table[(table.model == model) & (table.method == method)]
            ax.scatter(frame.delta_dino, frame.fpr * 100, marker=marker, s=22,
                       color=f'C{index}', label=['Standard DI', 'Calibrated DI'][index])
            original = original_table[(original_table.model == model) &
                                      (original_table.name == 'fpr') & (original_table.method == method)]
            ax.scatter(original.delta_dino, original.rate * 100, marker='*', s=85,
                       color=f'C{index}', edgecolor='black', linewidth=.4,
                       label='Original FPR evaluation pair' if index == 0 else None)
        ax.set_title(title)
        ax.set_xlabel('DINOv2 distribution difference')
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Empirical FPR (%)')
    handles, labels = axes[-1].get_legend_handles_labels()
    order = [0, 2, 1]
    fig.legend([handles[i] for i in order], [labels[i] for i in order],
               loc='upper center', bbox_to_anchor=(.5, 1.08), ncol=3,
               frameon=False, fontsize=9)
    fig.tight_layout()
    figure = root.parents[1] / 'plot_analyze/representation'
    figure.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure / 'dino_fpr.pdf', bbox_inches='tight')
    fig.savefig(figure / 'dino_fpr.png', dpi=180, bbox_inches='tight')
    plt.close(fig)


def main():
    from exp_utils.config_util.attack_config import attack_args as args
    from exp_utils.mi_util.shift_thresholds import create_candidates

    torch.set_num_threads(1)
    cache = Path(args.output_root) / 'experiments/calibration_baselines/cache'
    root = Path(args.output_root) / 'experiments/representation'
    root.mkdir(parents=True, exist_ok=True)
    keys = json.loads((cache / 'images.json').read_text())
    protocol = dict(global_seed=args.global_seed, model=args.representation_model,
                    image_batch_size=args.representation_batch_size, input_cache=str(cache.resolve()),
                    image_view='RGB resize 224x224, matching the saved CLIP image view',
                    local_dataset_path=args.local_dataset_path, c2st='existing fit_c2st, 1000 SGD epochs',
                    evaluation='source-proportion repartitions of the original nonmember FPR evaluation images, 100 DI splits per pair',
                    association='descriptive Spearman and partial Spearman controlling CLIP and texture ranks',
                    reference='original 400 SCNS pairs and original CLIP-KNN target pairs, unchanged',
                    command=sys.argv, packages={p: version(p) for p in ['torch', 'transformers', 'numpy', 'scipy', 'scikit-learn']})
    if (root / 'protocol.json').exists():
        previous = json.loads((root / 'protocol.json').read_text())
        previous['command'] = protocol['command']
        if previous != protocol:
            raise ValueError('Representation inputs changed: use a new output root')
    else:
        (root / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
        (root / 'images.json').write_text(json.dumps(keys) + '\n')
    embedding = extract(args, root, keys)

    # Restore the original candidate sequence before adding any new measurements.
    if not (root / 'pairs.npz').exists():
        candidates, pairs = create_candidates(cache, args.global_seed)
        old = pd.read_csv(cache / 'shift_thresholds/candidates.csv')
        if not np.allclose(candidates[['delta_sem', 'delta_txt']], old[['delta_sem', 'delta_txt']], atol=0, rtol=1e-12):
            raise ValueError('Restored candidate distances differ from their saved records')
        with np.load(cache / 'shift_thresholds/pairs.npz') as saved:
            for selected in json.loads((cache / 'shift_thresholds/selection.json').read_text()):
                if not np.array_equal(pairs[selected['name']], saved[f'{selected["group"]}_{selected["condition"]}']):
                    raise ValueError('Restored candidate images differ from the original selection')
        evaluation = candidates[candidates.group == 'evaluation'].copy()
        measured = pd.read_csv(cache / 'distances.csv')
        jobs = {name: np.array(pairs[name], dtype=np.int32) for name in evaluation.name}
        with np.load(cache / 'pairs.npz') as saved:
            for pair_id, sides in zip(saved['pair_ids'], saved['scns']):
                name = f'scns_{pair_id}'
                jobs[name] = sides
                row = measured[(measured.group == 'scns') & (measured.pair == str(pair_id))].iloc[0]
                evaluation = pd.concat([evaluation, pd.DataFrame([dict(name=name, group='scns', delta_sem=row.delta_sem, delta_txt=row.delta_txt)])], ignore_index=True)
            jobs['fpr'] = saved['evaluation'][0]
            for target in ['laion_aesthetics_v2_5p0', 'commoncatalog_cc_by_sa']:
                jobs[target] = np.stack([saved[target], saved[f'reference_{target}']])
        for name in ['fpr', 'laion_aesthetics_v2_5p0', 'commoncatalog_cc_by_sa']:
            row = measured[measured.group == name].iloc[0]
            evaluation = pd.concat([evaluation, pd.DataFrame([dict(name=name, group='original', delta_sem=row.delta_sem, delta_txt=row.delta_txt)])], ignore_index=True)
        np.savez_compressed(root / 'pairs.npz', **jobs)
        evaluation.to_csv(root / 'pairs.csv', index=False)
    with np.load(root / 'pairs.npz') as saved:
        jobs = dict(saved)

    context = multiprocessing.get_context('spawn')
    if not (root / 'distances.csv').exists():
        results = []
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=context,
                                 initializer=init_measure, initargs=(embedding,)) as pool:
            futures = [pool.submit(measure, (name, sides, args.global_seed)) for name, sides in jobs.items()]
            for future in as_completed(futures):
                results.append(future.result())
                if len(results) % 25 == 0:
                    print(f'DINOv2 distances: {len(results)}/{len(jobs)}', flush=True)
        by_name = {row['name']: row for row in results}
        names = list(jobs)
        np.savez_compressed(root / 'classifiers.npz', weights=np.stack([by_name[name]['weights'] for name in names]),
                            bias=[by_name[name]['bias'] for name in names], names=np.array(names),
                            train=np.array(by_name[names[0]]['split']['train']), test=np.array(by_name[names[0]]['split']['test']))
        distances = pd.DataFrame([{k: row[k] for k in ['name', 'delta_dino', 'accuracy']} for row in results])
        distances = pd.read_csv(root / 'pairs.csv').merge(distances, on='name', validate='one_to_one')
        distances.to_csv(root / 'distances.csv', index=False)
    distances = pd.read_csv(root / 'distances.csv')
    models = ['stable-diffusion-v1p5', 'commoncanvas-s-c', 'kandinsky-3']
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
        futures = []
        for model in models:
            directory = root / model
            directory.mkdir(exist_ok=True)
            feature_root = args.feature_root or json.loads((cache / model / 'protocol.json').read_text())['feature_root']
            for name in distances.loc[distances.group == 'evaluation', 'name']:
                destination = directory / f'{name}.npz'
                if not destination.exists():
                    futures.append(pool.submit(detect, (model, name, jobs[name], keys, feature_root, destination, args.global_seed)))
        for number, future in enumerate(as_completed(futures), 1):
            print('DI pair complete:', future.result(), f'{number}/{len(futures)}', flush=True)
    export(root, cache, distances)


if __name__ == '__main__':
    main()
