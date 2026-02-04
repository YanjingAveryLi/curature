#!/usr/bin/env python3
import argparse
import csv
import json
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler, normalize
from tqdm import tqdm


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def list_model_dirs(emb_root: str) -> List[str]:
    return sorted(
        d for d in os.listdir(emb_root) if os.path.isdir(os.path.join(emb_root, d))
    )


def list_layer_files(model_dir: str) -> List[str]:
    return sorted(
        f
        for f in os.listdir(model_dir)
        if f.startswith("layer") and f.endswith(".npy")
    )


def load_meta(meta_path: str) -> List[Dict]:
    rows = []
    with open(meta_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def infer_label_indices(meta: List[Dict]) -> Dict[str, List[int]]:
    label_idx: Dict[str, List[int]] = {}
    for i, row in enumerate(meta):
        label = row.get("label", "unknown")
        label_idx.setdefault(label, []).append(i)
    return label_idx


def sample_indices(indices: List[int], max_n: int, seed: int) -> List[int]:
    if max_n <= 0 or len(indices) <= max_n:
        return indices
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(indices), size=max_n, replace=False)
    return [indices[i] for i in idx]


def clean_matrix(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(x, posinf=0.0, neginf=0.0)
    x = np.clip(x, -1e3, 1e3)
    return x


def preprocess_embeddings(x: np.ndarray, metric: str) -> np.ndarray:
    x = clean_matrix(x)
    if metric == "cosine":
        x = normalize(x, norm="l2")
    else:
        x = StandardScaler().fit_transform(x)
    return clean_matrix(x)


def compute_k95_from_pca(pca: PCA) -> int:
    if not hasattr(pca, "explained_variance_ratio_"):
        return 0
    cumsum = np.cumsum(pca.explained_variance_ratio_)
    for i, v in enumerate(cumsum, start=1):
        if v >= 0.95:
            return i
    return len(cumsum)


def build_knn_graph(x: np.ndarray, k: int, metric: str) -> csr_matrix:
    nn = NearestNeighbors(n_neighbors=k + 1, metric=metric, n_jobs=-1)
    nn.fit(x)
    distances, indices = nn.kneighbors(x)
    rows = []
    cols = []
    data = []
    n = x.shape[0]
    for i in range(n):
        for d, j in zip(distances[i][1:], indices[i][1:]):
            rows.append(i)
            cols.append(j)
            data.append(float(d))
    return csr_matrix((data, (rows, cols)), shape=(n, n))


def sample_pairs(indices: List[int], k: int, seed: int) -> List[Tuple[int, int]]:
    if not indices:
        return []
    rng = np.random.default_rng(seed)
    pairs: List[Tuple[int, int]] = []
    n = len(indices)
    for _ in range(k):
        i = int(rng.integers(0, n))
        j = int(rng.integers(0, n))
        while j == i:
            j = int(rng.integers(0, n))
        pairs.append((indices[i], indices[j]))
    return pairs


def compute_pair_distances(
    x: np.ndarray,
    graph: csr_matrix,
    pairs: List[Tuple[int, int]],
    metric: str,
) -> Tuple[np.ndarray, np.ndarray]:
    if not pairs:
        return np.array([]), np.array([])
    unique_sources = sorted({i for i, _ in pairs})
    source_to_idx = {s: idx for idx, s in enumerate(unique_sources)}
    dist_graph = dijkstra(csgraph=graph, directed=True, indices=unique_sources)
    de = []
    dg = []
    for i, j in pairs:
        g = dist_graph[source_to_idx[i], j]
        if not np.isfinite(g):
            continue
        if metric == "cosine":
            de.append(1.0 - float(np.dot(x[i], x[j])))
        else:
            de.append(float(np.linalg.norm(x[i] - x[j])))
        dg.append(float(g))
    return np.array(de), np.array(dg)


def compute_correlations(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    if len(x) < 2:
        return float("nan"), float("nan")
    pearson = float(np.corrcoef(x, y)[0, 1])
    rank_x = np.argsort(np.argsort(x))
    rank_y = np.argsort(np.argsort(y))
    spearman = float(np.corrcoef(rank_x, rank_y)[0, 1])
    return pearson, spearman


def score_clusters(x: np.ndarray, labels: np.ndarray) -> Tuple[float, float]:
    if labels.size == 0 or len(set(labels)) < 2:
        return float("nan"), float("nan")
    sil = float(silhouette_score(x, labels))
    db = float(davies_bouldin_score(x, labels))
    return sil, db


def compute_tda_stats(x: np.ndarray, metric: str, maxdim: int) -> Dict[str, float]:
    try:
        from ripser import ripser
    except Exception:
        return {"betti0": 0.0, "betti1": 0.0}
    from sklearn.metrics import pairwise_distances

    dists = pairwise_distances(x, metric=metric, n_jobs=-1)
    res = ripser(dists, maxdim=maxdim, distance_matrix=True)
    dgms = res.get("dgms", [])
    h0 = dgms[0] if len(dgms) > 0 else np.empty((0, 2))
    h1 = dgms[1] if len(dgms) > 1 else np.empty((0, 2))
    return {"betti0": float(len(h0)), "betti1": float(len(h1))}


def run_layer_analysis(task: Tuple[str, str, Dict]) -> List[Dict]:
    model_name, layer_file, cfg = task
    start = time.time()
    rows: List[Dict] = []
    try:
        emb_root = cfg["emb_root"]
        metric = cfg["metric"]
        pca_dims = cfg["pca_dims"]
        knn_k = cfg["knn_k"]
        pairs_per_label = cfg["pairs_per_label"]
        max_per_label = cfg["max_per_label"]
        seed = cfg["seed"]
        n_clusters = cfg["n_clusters"]
        run_tda = cfg["run_tda"]
        tda_max_points = cfg["tda_max_points"]
        tda_metric = cfg["tda_metric"]
        tda_maxdim = cfg["tda_maxdim"]

        model_dir = os.path.join(emb_root, model_name)
        layer_path = os.path.join(model_dir, layer_file)
        meta_path = os.path.join(model_dir, "meta.jsonl")
        if not os.path.exists(layer_path) or not os.path.exists(meta_path):
            raise RuntimeError("missing layer or meta")

        meta = load_meta(meta_path)
        label_idx = infer_label_indices(meta)
        keep_idx: List[int] = []
        for i, (label, indices) in enumerate(sorted(label_idx.items())):
            keep_idx.extend(sample_indices(indices, max_per_label, seed + i))

        if not keep_idx:
            raise RuntimeError("insufficient samples")

        x_mem = np.load(layer_path, mmap_mode="r")
        x = np.asarray(x_mem[keep_idx], dtype=np.float64)
        x = preprocess_embeddings(x, metric)
        pca = PCA(n_components=min(x.shape[0], x.shape[1]), random_state=seed)
        try:
            pca.fit(x)
        except Exception:
            pca = PCA(
                n_components=min(x.shape[0], x.shape[1]),
                svd_solver="full",
                random_state=seed,
            )
            pca.fit(x)
        k95 = compute_k95_from_pca(pca)

        for k_dim in pca_dims:
            pca_k = PCA(
                n_components=min(k_dim, x.shape[0], x.shape[1]),
                svd_solver="randomized",
                random_state=seed,
            )
            try:
                x_red = pca_k.fit_transform(x)
            except Exception:
                pca_k = PCA(
                    n_components=min(k_dim, x.shape[0], x.shape[1]),
                    svd_solver="full",
                    random_state=seed,
                )
                x_red = pca_k.fit_transform(x)
            if metric == "cosine":
                x_red = normalize(x_red, norm="l2")

            graph = build_knn_graph(x_red, knn_k, metric)
            pair_list: List[Tuple[int, int]] = []
            for i, (label, indices) in enumerate(sorted(label_idx.items())):
                sampled = sample_indices(indices, max_per_label, seed + i)
                pair_list.extend(sample_pairs(sampled, pairs_per_label, seed + i))

            de, dg = compute_pair_distances(x_red, graph, pair_list, metric)
            pearson, spearman = compute_correlations(de, dg)

            labels = KMeans(
                n_clusters=min(n_clusters, x_red.shape[0]),
                random_state=seed,
                n_init="auto",
            ).fit_predict(x_red)
            silhouette, db = score_clusters(x_red, labels)

            tda_stats = {"betti0": float("nan"), "betti1": float("nan")}
            if run_tda:
                if x_red.shape[0] > tda_max_points:
                    rng = np.random.default_rng(seed)
                    sel = rng.choice(x_red.shape[0], size=tda_max_points, replace=False)
                    x_tda = x_red[sel]
                else:
                    x_tda = x_red
                tda_stats = compute_tda_stats(x_tda, tda_metric, tda_maxdim)

            rows.append(
                {
                    "model": model_name,
                    "layer": layer_file.replace(".npy", ""),
                    "pca_dim": k_dim,
                    "k95": k95,
                    "pearson": pearson,
                    "spearman": spearman,
                    "silhouette": silhouette,
                    "davies_bouldin": db,
                    "betti0": tda_stats["betti0"],
                    "betti1": tda_stats["betti1"],
                    "elapsed_s": time.time() - start,
                    "error": None,
                }
            )
        return rows
    except Exception:
        return [
            {
                "model": model_name,
                "layer": layer_file.replace(".npy", ""),
                "pca_dim": -1,
                "k95": 0,
                "pearson": float("nan"),
                "spearman": float("nan"),
                "silhouette": float("nan"),
                "davies_bouldin": float("nan"),
                "betti0": float("nan"),
                "betti1": float("nan"),
                "elapsed_s": time.time() - start,
                "error": traceback.format_exc(),
            }
        ]


def save_csv(path: str, header: List[str], rows: List[List]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-layer geometry analysis")
    parser.add_argument("--emb_root", default="emb")
    parser.add_argument("--out_dir", default="results")
    parser.add_argument("--log_dir", default="logs")
    parser.add_argument("--pca_dims", type=str, default="50,100,200")
    parser.add_argument("--pairs_per_label", type=int, default=5000)
    parser.add_argument("--knn_k", type=int, default=10)
    parser.add_argument("--metric", choices=["euclidean", "cosine"], default="cosine")
    parser.add_argument("--max_workers", type=int, default=8)
    parser.add_argument("--max_per_label", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_clusters", type=int, default=5)
    parser.add_argument("--run_tda", action="store_true")
    parser.add_argument("--tda_metric", choices=["euclidean", "cosine"], default="cosine")
    parser.add_argument("--tda_maxdim", type=int, default=1)
    parser.add_argument("--tda_max_points", type=int, default=1000)
    args = parser.parse_args()

    ensure_dir(args.out_dir)
    ensure_dir(args.log_dir)

    pca_dims = [int(x.strip()) for x in args.pca_dims.split(",") if x.strip()]
    models = list_model_dirs(args.emb_root)

    tasks = []
    for model in models:
        model_dir = os.path.join(args.emb_root, model)
        for layer_file in list_layer_files(model_dir):
            tasks.append((model, layer_file, None))

    cfg = {
        "emb_root": args.emb_root,
        "metric": args.metric,
        "pca_dims": pca_dims,
        "knn_k": args.knn_k,
        "pairs_per_label": args.pairs_per_label,
        "max_per_label": args.max_per_label,
        "seed": args.seed,
        "n_clusters": args.n_clusters,
        "run_tda": args.run_tda,
        "tda_metric": args.tda_metric,
        "tda_maxdim": args.tda_maxdim,
        "tda_max_points": args.tda_max_points,
    }

    log_path = os.path.join(args.log_dir, "layer_analysis.log")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(
            "timestamp\tmodel\tlayer\tpca_dim\tpearson\tspearman\t"
            "silhouette\tdavies_bouldin\tk95\telapsed_s\terror\n"
        )

    rows: List[Dict] = []
    with ProcessPoolExecutor(max_workers=args.max_workers) as ex:
        futures = [ex.submit(run_layer_analysis, (m, l, cfg)) for m, l, _ in tasks]
        for fut in tqdm(
            as_completed(futures),
            total=len(futures),
            desc="Analyzing layers × models",
            ncols=100,
        ):
            res_list = fut.result()
            for res in res_list:
                rows.append(res)
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(
                        f"{time.strftime('%Y-%m-%d %H:%M:%S')}\t"
                        f"{res['model']}\t{res['layer']}\t{res['pca_dim']}\t"
                        f"{res['pearson']}\t{res['spearman']}\t"
                        f"{res['silhouette']}\t{res['davies_bouldin']}\t"
                        f"{res['k95']}\t{res['elapsed_s']:.2f}\t"
                        f"{res['error']}\n"
                    )

    save_csv(
        os.path.join(args.out_dir, "layer_metrics.csv"),
        [
            "model",
            "layer",
            "pca_dim",
            "k95",
            "pearson",
            "spearman",
            "silhouette",
            "davies_bouldin",
            "betti0",
            "betti1",
            "elapsed_s",
            "error",
        ],
        [
            [
                r["model"],
                r["layer"],
                r["pca_dim"],
                r["k95"],
                r["pearson"],
                r["spearman"],
                r["silhouette"],
                r["davies_bouldin"],
                r["betti0"],
                r["betti1"],
                r["elapsed_s"],
                r["error"],
            ]
            for r in rows
        ],
    )


if __name__ == "__main__":
    main()
