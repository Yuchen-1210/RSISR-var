#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm


def load_feature_shards(features_dir: Path, shard_glob: str, max_total_features: int, seed: int) -> np.ndarray:
    shard_paths = sorted(features_dir.glob(shard_glob))
    if not shard_paths:
        raise FileNotFoundError(f'no {shard_glob} files found in {features_dir}')
    rng = np.random.default_rng(seed)
    arrays = []
    for shard_path in tqdm(shard_paths, desc='load feature shards'):
        payload = torch.load(shard_path, map_location='cpu')
        features = payload['features'] if isinstance(payload, dict) else payload
        arrays.append(features.float().numpy())
    if not arrays:
        raise RuntimeError('no features loaded for KMeans')
    features = np.concatenate(arrays, axis=0).astype(np.float32, copy=False)
    if max_total_features > 0 and features.shape[0] > max_total_features:
        indices = rng.choice(features.shape[0], size=max_total_features, replace=False)
        features = features[indices]
    return features


def main():
    parser = argparse.ArgumentParser(description='Run sklearn.cluster.KMeans and save new VQ-VAE codebook centers.')
    parser.add_argument('--features_dir', type=Path, default=Path('results/codebook_expansion/ze_features'))
    parser.add_argument('--shard_glob', type=str, default='ze_shard_*.pt')
    parser.add_argument('--output', type=Path, default=Path('results/codebook_expansion/kmeans_1024_centers.pt'))
    parser.add_argument('--num_new_tokens', type=int, default=1024)
    parser.add_argument('--max_total_features', type=int, default=0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--n_init', type=int, default=10)
    parser.add_argument('--max_iter', type=int, default=300)
    parser.add_argument('--verbose', type=int, default=1)
    args = parser.parse_args()

    try:
        from sklearn.cluster import KMeans
    except ImportError as exc:
        raise ImportError('scikit-learn is required: conda install -n varsr scikit-learn or pip install scikit-learn') from exc

    features = load_feature_shards(args.features_dir, args.shard_glob, args.max_total_features, args.seed)
    if features.shape[0] < args.num_new_tokens:
        raise ValueError(f'need at least {args.num_new_tokens} feature vectors, got {features.shape[0]}')

    kmeans = KMeans(
        n_clusters=args.num_new_tokens,
        random_state=args.seed,
        n_init=args.n_init,
        max_iter=args.max_iter,
        verbose=args.verbose,
    )
    kmeans.fit(features)
    centers = torch.from_numpy(kmeans.cluster_centers_).float()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'centers': centers,
        'num_new_tokens': args.num_new_tokens,
        'feature_dim': int(centers.shape[1]),
        'source_features_dir': str(args.features_dir),
        'source_shard_glob': args.shard_glob,
        'num_features_used': int(features.shape[0]),
        'inertia': float(kmeans.inertia_),
        'n_iter': int(kmeans.n_iter_),
    }
    torch.save(payload, args.output)
    with args.output.with_suffix('.json').open('w') as handle:
        json.dump({k: v for k, v in payload.items() if k != 'centers'}, handle, indent=2)
    print(json.dumps({k: v for k, v in payload.items() if k != 'centers'}, indent=2))


if __name__ == '__main__':
    main()
