import numpy as np
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer
import clip
import torch
from tqdm import tqdm
import json
import sys, os
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
from exp_utils.load_util.load_data import create_dataset_dataloader
from exp_utils.config_util.attack_config import attack_args, dataset_plot_names, STATISTIC_ROOT_PATH, TRAIN_OUTPUT_DIR, dataset_config_1, HOLD_OUT_OUTPUT_DIR, dataset_config_2


def extract_clip_features(image_tensors, batch_size=32):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = clip.load(os.environ.get("CLIP_MODEL_PATH", "ViT-B/32"), device=device)
    model.eval()

    features = []
    with torch.no_grad():
        for i in tqdm(range(0, len(image_tensors), batch_size), desc="Extracting features"):
            batch = image_tensors[i:i + batch_size]
            batch = torch.stack(batch).to(device)
            # extract feature
            feats = model.encode_image(batch)
            # normalize
            feats = feats / feats.norm(dim=-1, keepdim=True)
            features.append(feats.cpu().numpy())

        return np.vstack(features)


def test_distribution_similarity(features1, features2):
    """
    Test Distribution similarity between two datasets.
    """
    print("Training classifier model...")
    model_save_path = os.path.join(test_sim_dir, f"{PAIR_NAME}_classifier.pt")
    split_seed = 0
    X = torch.FloatTensor(np.vstack([features1, features2]))
    y = torch.cat([torch.ones(len(features1)), torch.zeros(len(features2))])
    train, test = train_test_split(np.arange(len(X)), test_size=0.8, random_state=split_seed)
    X_train, y_train = X[train], y[train]

    torch.save(torch.get_rng_state(), os.path.join(test_sim_dir, f"{PAIR_NAME}_classifier_rng.pt"))
    classifier = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 1), torch.nn.Sigmoid())
    criterion = torch.nn.BCELoss()
    optimizer = torch.optim.SGD(classifier.parameters(), lr=0.01)
    for _ in range(1000):
        optimizer.zero_grad()
        loss = criterion(classifier(X_train).squeeze(), y_train)
        loss.backward()
        optimizer.step()

    classifier.eval()
    with torch.no_grad():
        pred = classifier(X[test]).squeeze() > 0.5
        clf_acc = (pred == y[test]).float().mean().item()

    torch.save(classifier.state_dict(), model_save_path)
    protocol = {'global_seed': attack_args.global_seed,
                'test_size': 0.8,
                'stratified': False,
                'split_seed': split_seed,
                'epochs': 1000,
                'optimizer': 'SGD lr=0.01',
                'split_indices': {'train': train.tolist(), 'test': test.tolist()},
                'classifier_device': 'cpu',
                'torch_version': torch.__version__}
    with open(model_save_path.replace('_classifier.pt', '_protocol.json'), 'w') as f:
        json.dump(protocol, f, indent=2)

    print(f"Classifier Accuracy: {clf_acc:.4f}")
    print(f"---------------------------------")

    result = {
        "Clf_Acc": clf_acc,
        "delta_sem": 2 * abs(2 * clf_acc - 1),
    }

    return result, classifier

if __name__ == "__main__":
    # create_dataset_dataloader needs to load the tokenizer, although we do not use the tokenizer here
    tokenizer = AutoTokenizer.from_pretrained(os.path.join(attack_args.base_model_id, "tokenizer"), use_fast=False)

    dataloader1, _ = create_dataset_dataloader(
        TRAIN_OUTPUT_DIR,
        dataset_config_1,
        tokenizer,
        224,  # required size for CLIP ViT-B/32
        32,  
        need_save=False)
    
    # Keep the two samples disjoint when both come from the same image pool.
    exclude_indices = None
    if dataset_config_1['load_path'] == dataset_config_2['load_path']:
        exclude_indices = {sample['index'] for sample in dataloader1.dataset.data}
    dataloader2, _ = create_dataset_dataloader(
        HOLD_OUT_OUTPUT_DIR,
        dataset_config_2,
        tokenizer,
        224,
        32,
        need_save=False,
        exclude_indices=exclude_indices)

    # get plot dataset names
    DATASET1_NAME = "Dataset 1"
    DATASET2_NAME = "Dataset 2"
    for key, value in dataset_plot_names.items():
        if dataset_config_1['dataset'].startswith(key):
            DATASET1_NAME = value
            break
    for key, value in dataset_plot_names.items():
        if dataset_config_2['dataset'].startswith(key):
            DATASET2_NAME = value
            break

    PAIR_NAME = (attack_args.metric_group if attack_args.metric_group not in (None, 'classifier_validation')
                 else f"{DATASET1_NAME}_{DATASET2_NAME}")

    dataset1, dataset2 = [], []
    print("Loading images from dataset 1...")
    for batch in tqdm(dataloader1, desc="Loading dataset 1"):
        for img in batch['image']:
            dataset1.append(img)
    print("Loading images from dataset 2...")
    for batch in tqdm(dataloader2, desc="Loading dataset 2"):
        for img in batch['image']:
            dataset2.append(img)

    # extract features
    features1 = extract_clip_features(dataset1)
    features2 = extract_clip_features(dataset2)

    # do similarity test
    test_sim_dir = os.path.join(STATISTIC_ROOT_PATH, "semantic_bound")
    os.makedirs(test_sim_dir, exist_ok=True)
    with open(os.path.join(test_sim_dir, f"{PAIR_NAME}_image_ids.json"), 'w') as f:
        json.dump([[{'source_dataset': row['image_path'].split('/')[-4],
                     'original_index': int(os.path.splitext(os.path.basename(row['image_path']))[0])}
                    for row in loader.dataset.data] for loader in [dataloader1, dataloader2]], f, indent=2)
    result, classifier = test_distribution_similarity(features1, features2)

    # save
    metrics_save_path = os.path.join(test_sim_dir, f"{PAIR_NAME}_metrics.json")
    with open(metrics_save_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=4)
    print(f"\nResults and plot saved to: {test_sim_dir}")
