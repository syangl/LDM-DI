"""
Generate RQ1, RQ2, RQ3, RQ5 and RQ6 figures and tables.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import pandas as pd


def main(results, output, global_seed=12345, prepared_features=None):
    analysis = output / 'plot_analyze'
    analysis.mkdir(parents=True, exist_ok=True)
    scripts = Path(__file__).resolve().parent
    start = time.perf_counter()
    for script, section in [('rq1_plot_vulnerability.py', 'RQ1_standard_di_vulnerability'),
                            ('rq3_plot_calibration.py', 'RQ3_calibration_performance')]:
        subprocess.run([sys.executable, str(scripts / script), '--results', str(results),
                        '--output', str(analysis / section)], check=True)
    for case, section in [('rq2', 'RQ2_hyperparameters'), ('rq5', 'RQ5_distribution_bound_ablation')]:
        command = [sys.executable, str(scripts / 'rq2_rq5_hyperparameter_analysis.py'),
                   '--results', str(results), '--output', str(output), '--case', case,
                   '--global_seed', str(global_seed)]
        if prepared_features is not None:
            command += ['--prepared_features', str(prepared_features)]
        subprocess.run(command, check=True)
    rq6 = analysis / 'RQ6_dataset_size'
    rq6.mkdir(exist_ok=True)
    csv = rq6 / 'stable-diffusion-v1-5.csv'
    subprocess.run([sys.executable, str(scripts / 'rq6_analyze_dataset_sizes.py'),
                    '--results', str(results), '--output', str(csv)], check=True)
    subprocess.run([sys.executable, str(scripts / 'rq6_plot_dataset_sizes.py'), '--csv', str(csv),
                    '--output', str(rq6 / 'rq6_stable-diffusion-v1-5.pdf')], check=True)
    # Export the classifier validation table from saved accuracies.
    shared = analysis / 'shared_res'
    shared.mkdir(exist_ok=True)
    similarity = results / 'experiments/shared_res/classifier_validation'
    rows = []
    for file in sorted((similarity / 'semantic_bound').glob('*metrics.json')):
        with file.open() as f:
            rows.append({'pair': file.stem.removesuffix('_metrics'), 'ACC': json.load(f)['Clf_Acc']})
    pd.DataFrame(rows).to_csv(shared / 'table_II.csv', index=False)
    rows = []
    similarity = results / 'experiments/RQ2_hyperparameters/distribution_metrics'
    for group in ['5p0_hold', 'ccby_hold', 'Dhold12']:
        with next((similarity / group / 'semantic_bound').glob('*metrics.json')).open() as f:
            acc = json.load(f)['Clf_Acc']
        with next((similarity / group / 'texture_bound').glob('*.txt')).open() as f:
            texture = json.load(f)
        rows.append({'pair': group, 'delta_sem': 2 * abs(2 * acc - 1),
                     'delta_txt': max(1 - v['overlap_percent'] / 100 for v in texture.values())})
    pd.DataFrame(rows).to_csv(analysis / 'RQ2_hyperparameters/table_III.csv', index=False)
    with (analysis / 'plot_time.json').open('w') as f:
        json.dump({'operation': 'plot_all', 'elapsed_seconds': time.perf_counter() - start}, f, indent=2)
    print(f'Saved figures and tables to {analysis}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True, help='Input root containing experiments and plot_analyze')
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[3] / 'exp_data',
                        help='Output root for figures, tables, and calibration pools')
    parser.add_argument('--global_seed', type=int, default=12345)
    parser.add_argument('--prepared_features', type=Path, help='Image-feature table for the saved RQ2/RQ5 pairs')
    args = parser.parse_args()
    main(args.results.resolve(), args.output.resolve(), args.global_seed, args.prepared_features)
