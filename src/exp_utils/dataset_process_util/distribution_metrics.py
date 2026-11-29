"""
Shared image-distribution measurements for DI experiments.
"""
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split


def fit_c2st(emb_a, emb_b, seed=12345):
    X = np.vstack([emb_a, emb_b]).astype(np.float32)
    y = np.r_[np.ones(len(emb_a)), np.zeros(len(emb_b))].astype(np.float32)
    train, test = train_test_split(np.arange(len(X)), test_size=0.8,
                                   random_state=seed, stratify=y)
    X_train, X_test = torch.from_numpy(X[train]), torch.from_numpy(X[test])
    y_train, y_test = torch.from_numpy(y[train])[:, None], torch.from_numpy(y[test])[:, None]
    # Keep image sampling independent of the C2ST initialization.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 1), torch.nn.Sigmoid())
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        criterion = torch.nn.BCELoss()
        for _ in range(1000):
            optimizer.zero_grad()
            loss = criterion(model(X_train), y_train)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            acc = ((model(X_test) > 0.5).float() == y_test).float().mean().item()
    return acc, model, {'train': train.tolist(), 'test': test.tolist()}


def compute_texture_metrics(imgs):
    gray = imgs.mean(dim=1, keepdim=True)
    kernel = imgs.new_tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]]).view(1, 1, 3, 3)
    edges = F.conv2d(gray, kernel, padding=1)
    laplacian = torch.var(edges, dim=[1, 2, 3])
    magnitude = torch.abs(torch.fft.fftshift(torch.fft.fft2(gray.squeeze(1)), dim=(-2, -1)))
    rows, cols = gray.shape[-2:]
    y, x = torch.meshgrid(torch.arange(rows, device=imgs.device),
                          torch.arange(cols, device=imgs.device), indexing='ij')
    mask = (x - cols // 2)**2 + (y - rows // 2)**2 <= int(min(rows, cols) * 0.1)**2
    total = magnitude.sum(dim=[1, 2])
    low = (magnitude * mask).sum(dim=[1, 2])
    return {'laplacian': laplacian.cpu().numpy(), 'fft': ((total - low) / (total + 1e-8)).cpu().numpy()}


def calc_texture_shift(lap_a, lap_b, fft_a=None, fft_b=None):
    pairs = [(lap_a, lap_b)]
    if fft_a is not None and fft_b is not None:
        pairs.append((fft_a, fft_b))
    shifts = []
    for a, b in pairs:
        bins = np.linspace(min(a.min(), b.min()), max(a.max(), b.max()), 50)
        h1, _ = np.histogram(a, bins=bins, density=True)
        h2, _ = np.histogram(b, bins=bins, density=True)
        shifts.append(1 - np.minimum(h1, h2).sum() * (bins[1] - bins[0]))
    return max(shifts)
