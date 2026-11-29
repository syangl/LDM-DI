"""
Compute semantic and textural distances for saved RQ2/RQ5 metadata pairs.
"""
import os
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
if src_path not in sys.path:
    sys.path.insert(0, src_path)

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['font.size'] = 12
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'

from exp_utils.config_util.attack_config import attack_args, HOLD_OUT_OUTPUT_DIR, OUTPUT_ROOT_PATH
from exp_utils.dataset_process_util.distribution_metrics import fit_c2st, calc_texture_shift

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def calc_semantic_shift(emb_a, emb_b):
    acc, _, _ = fit_c2st(emb_a, emb_b, attack_args.global_seed)
    return 2 * abs(2 * acc - 1), acc

def load_base_pair_metadata(pair_idx, base_dataset_path):
    """
    Load source dataset names and original indices for a null pair.
    """
    base1_file = os.path.join(base_dataset_path, f"pair_{pair_idx}_base1.json")
    base2_file = os.path.join(base_dataset_path, f"pair_{pair_idx}_base2.json")
    
    if not os.path.exists(base1_file) or not os.path.exists(base2_file):
        raise FileNotFoundError(f"Missing metadata for pair {pair_idx}: {base1_file}, {base2_file}")
    
    with open(base1_file, 'r', encoding='utf-8') as f:
        base1_meta = json.load(f)
    with open(base2_file, 'r', encoding='utf-8') as f:
        base2_meta = json.load(f)
    
    return base1_meta, base2_meta

def get_features_from_prepared_df(meta_list, prepared_df):
    """
    Resolve metadata entries to their saved image features.
    """
    keys = sorted((row['source_dataset'], int(row['original_index'])) for row in meta_list)
    frame = prepared_df.copy()
    frame['original_index'] = frame['original_index'].astype(int)
    return frame.set_index(['source_dataset', 'original_index']).loc[keys].reset_index()


def save_delta_features(delta_df, delta_outputs):
    """
    Save each measured pair in its corresponding RQ output directory.
    """
    for path in delta_outputs.values():
        if path.exists():
            raise FileExistsError(path)
    for case, path in delta_outputs.items():
        lower, upper = (1, 500) if case == 'rq2' else (501, 1500)
        measured = delta_df[delta_df['pair_id'].between(lower, upper)].reset_index(drop=True)
        if measured.empty:
            raise ValueError(f'No measured pairs for {case}')
        path.parent.mkdir(parents=True, exist_ok=True)
        measured.to_pickle(path)


def process_delta_features(rq2_root, output_dir, num_pairs):
    delta_outputs = {
        'rq2': Path(OUTPUT_ROOT_PATH, 'experiments', 'RQ2_hyperparameters', 'delta_features.pkl'),
        'rq5': Path(OUTPUT_ROOT_PATH, 'experiments', 'RQ5_distribution_bound_ablation', 'delta_features.pkl')
    }

    base_dataset_path = os.path.join(rq2_root, "datasets", "D_base")
    
    prepared_df = pd.read_pickle(attack_args.prepared_features or os.path.join(rq2_root, "intermediate", "prepared_df.pkl"))
    if prepared_df.attrs.get('texture_fft_axes') != 'spatial' or prepared_df.attrs.get('image_resolution') != 224:
        raise ValueError('Expected spatial-FFT features at 224x224. Run data preparation first')
    prepared_df['original_index'] = prepared_df['original_index'].astype(int)

    print("\n[Step 2] Loading base12 pairs and computing deltas...")
    
    delta_data = []
    for pair_idx in tqdm(range(1, num_pairs + 1), desc="Processing pairs"):
        base1_meta, base2_meta = load_base_pair_metadata(pair_idx, base_dataset_path)
        df_a = get_features_from_prepared_df(base1_meta, prepared_df)
        df_b = get_features_from_prepared_df(base2_meta, prepared_df)
        delta_sem, acc = calc_semantic_shift(np.stack(df_a.embedding), np.stack(df_b.embedding))
        delta_txt = calc_texture_shift(df_a.laplacian.to_numpy(), df_b.laplacian.to_numpy(),
                                       df_a.fft.to_numpy(), df_b.fft.to_numpy())
        delta_data.append({'pair_id': pair_idx, 'delta_sem': delta_sem,
                           'delta_txt': delta_txt, 'clf_acc': acc})
        print(f"Pair {pair_idx}: delta_sem={delta_sem:.4f}, delta_txt={delta_txt:.4f}, acc={acc:.4f}")

    delta_df = pd.DataFrame(delta_data) if delta_data else None

    save_delta_features(delta_df, delta_outputs)


    if delta_df is None or len(delta_df) == 0:
        print("Error: No valid pairs processed!")
        return None

def main():
    if not attack_args.rq2_root:
        raise ValueError('--rq2_root must contain the saved dataset and intermediate directories')
    output_dir = os.path.join(OUTPUT_ROOT_PATH, 'experiments', 'shared_res', 'RQ2_RQ5_calibration_pool', 'intermediate')
    os.makedirs(output_dir, exist_ok=True)
    num_pairs = len(list(Path(attack_args.rq2_root, 'datasets', 'D_base').glob('*_base1.json')))
    process_delta_features(attack_args.rq2_root, output_dir, num_pairs)

if __name__ == '__main__':
    main()
