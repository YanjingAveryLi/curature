#!/usr/bin/env python3
import argparse
import csv
import os
import time
import warnings
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Tuple, Optional

import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler, normalize
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from tqdm import tqdm

warnings.filterwarnings(
    "ignore",
    category=RuntimeWarning,
    module=r"sklearn\.utils\.extmath",
)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def list_labels(emb_dir: str) -> List[str]:
    return sorted(
        d for d in os.listdir(emb_dir) if os.path.isdir(os.path.join(emb_dir, d))
    )


def infer_discipline(label: str) -> str:
    if label.startswith("med_"):
        return "medicine"
    if label.startswith("cs_"):
        return "cs"
    return "other"


def sample_indices(n_total: int, n: int, seed: int) -> np.ndarray:
    if n_total <= n:
        return np.arange(n_total)
    rng = np.random.default_rng(seed)
    return rng.choice(n_total, size=n, replace=False)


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


def sample_pairs(n: int, k: int, seed: int) -> List[Tuple[int, int]]:
    rng = np.random.default_rng(seed)
    pairs = []
    for _ in range(k):
        i = int(rng.integers(0, n))
        j = int(rng.integers(0, n))
        while j == i:
            j = int(rng.integers(0, n))
        pairs.append((i, j))
    return pairs


def compute_pair_distances(
    x: np.ndarray,
    graph: csr_matrix,
    pairs: List[Tuple[int, int]],
    metric: str,
) -> Tuple[np.ndarray, np.ndarray]:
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


def load_label_sample(
    emb_dir: str, label: str, sample_n: int, seed: int
) -> Tuple[np.ndarray, int]:
    x_path = os.path.join(emb_dir, label, "X.npy")
    if not os.path.exists(x_path):
        return np.empty((0, 0)), 0
    x = np.load(x_path, mmap_mode="r")
    n_total = x.shape[0]
    if n_total == 0:
        return np.empty((0, x.shape[1])), 0
    idx = sample_indices(n_total, sample_n, seed)
    x_small = np.asarray(x[idx], dtype=np.float64)
    return x_small, len(idx)


def process_label_k95(args: Tuple[str, Dict]) -> Dict:
    label, cfg = args
    emb_dir = cfg["emb_dir"]
    sample_n = cfg["sample_per_label"]
    seed = cfg["seed"]
    start = time.time()
    try:
        x, n_used = load_label_sample(emb_dir, label, sample_n, seed)
        if x.size == 0 or n_used < 2:
            return {
                "label": label,
                "k95": 0,
                "discipline": infer_discipline(label),
                "n_used": n_used,
                "elapsed": time.time() - start,
                "error": "insufficient_samples",
            }
        x = clean_matrix(x)
        n_components = min(x.shape[0], x.shape[1])
        pca = PCA(n_components=n_components, svd_solver="randomized", random_state=seed)
        try:
            pca.fit(x)
        except Exception:
            pca = PCA(n_components=n_components, svd_solver="full", random_state=seed)
            pca.fit(x)
        k95 = compute_k95_from_pca(pca)
        return {
            "label": label,
            "k95": k95,
            "discipline": infer_discipline(label),
            "n_used": n_used,
            "elapsed": time.time() - start,
            "error": None,
        }
    except Exception:
        return {
            "label": label,
            "k95": 0,
            "discipline": infer_discipline(label),
            "n_used": 0,
            "elapsed": time.time() - start,
            "error": traceback.format_exc(),
        }


def collect_discipline_samples(
    emb_dir: str,
    labels: List[str],
    sample_per_label: int,
    max_points: int,
    seed: int,
) -> np.ndarray:
    blocks = []
    total = 0
    for label in labels:
        x, n_used = load_label_sample(emb_dir, label, sample_per_label, seed)
        if x.size == 0:
            continue
        blocks.append(x)
        total += n_used
    if not blocks:
        return np.empty((0, 0))
    merged = np.vstack(blocks)
    if merged.shape[0] > max_points:
        idx = sample_indices(merged.shape[0], max_points, seed)
        merged = merged[idx]
    return merged


def process_corr_dim(args: Tuple[str, int, Dict]) -> Dict:
    discipline, k_dim, cfg = args
    emb_dir = cfg["emb_dir"]
    sample_per_label = cfg["sample_per_label"]
    max_points = cfg["max_points"]
    seed = cfg["seed"]
    metric = cfg["metric"]
    knn_k = cfg["knn_k"]
    pairs_per_dim = cfg["pairs_per_dim"]
    start = time.time()
    try:
        labels = cfg["discipline_labels"][discipline]
        x = collect_discipline_samples(
            emb_dir, labels, sample_per_label, max_points, seed + k_dim
        )
        if x.size == 0 or x.shape[0] < max(knn_k + 2, 10):
            return {
                "discipline": discipline,
                "k": k_dim,
                "pearson": float("nan"),
                "spearman": float("nan"),
                "n_used": x.shape[0] if x.size else 0,
                "elapsed": time.time() - start,
                "error": "insufficient_samples",
            }
        x = preprocess_embeddings(x.astype(np.float64, copy=False), metric)
        pca = PCA(
            n_components=min(k_dim, x.shape[0], x.shape[1]),
            svd_solver="randomized",
            random_state=seed,
        )
        try:
            x_red = pca.fit_transform(x)
        except Exception:
            pca = PCA(
                n_components=min(k_dim, x.shape[0], x.shape[1]),
                svd_solver="full",
                random_state=seed,
            )
            x_red = pca.fit_transform(x)
        if metric == "cosine":
            x_red = normalize(x_red, norm="l2")
        graph = build_knn_graph(x_red, knn_k, metric)
        pairs = sample_pairs(x_red.shape[0], pairs_per_dim, seed + k_dim)
        de, dg = compute_pair_distances(x_red, graph, pairs, metric)
        pearson, spearman = compute_correlations(de, dg)
        return {
            "discipline": discipline,
            "k": k_dim,
            "pearson": pearson,
            "spearman": spearman,
            "n_used": x_red.shape[0],
            "elapsed": time.time() - start,
            "error": None,
        }
    except Exception:
        return {
            "discipline": discipline,
            "k": k_dim,
            "pearson": float("nan"),
            "spearman": float("nan"),
            "n_used": 0,
            "elapsed": time.time() - start,
            "error": traceback.format_exc(),
        }


def save_csv(path: str, header: List[str], rows: List[List]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def plot_k95_boxplot(rows: List[Dict], out_path: str) -> None:
    import matplotlib.pyplot as plt

    med = [r["k95"] for r in rows if r["discipline"] == "medicine"]
    cs = [r["k95"] for r in rows if r["discipline"] == "cs"]
    plt.figure(figsize=(6, 5))
    plt.boxplot([med, cs], labels=["Medicine", "CS"], showfliers=False)
    plt.ylabel("k95 (PCA components)")
    plt.title("k95 by discipline")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_corr_curves(
    rows: List[Dict],
    discipline: str,
    out_path: str,
    highlight_k: Optional[int] = None,
) -> None:
    import matplotlib.pyplot as plt

    data = sorted([r for r in rows if r["discipline"] == discipline], key=lambda r: r["k"])
    if not data:
        return
    ks = [r["k"] for r in data]
    p = [r["pearson"] for r in data]
    s = [r["spearman"] for r in data]
    plt.figure(figsize=(6.5, 5))
    plt.plot(ks, p, marker="o", label="Pearson")
    plt.plot(ks, s, marker="o", label="Spearman")
    if highlight_k is not None:
        plt.axvline(highlight_k, color="gray", linestyle="--", linewidth=1)
    plt.xlabel("PCA dimension (k)")
    plt.ylabel("Correlation")
    plt.title(f"{discipline} corr vs PCA dimension")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_corr_compare(
    rows: List[Dict], out_path: str, metric: str, use_spearman: bool = True
) -> None:
    import matplotlib.pyplot as plt

    metric_key = "spearman" if use_spearman else "pearson"
    plt.figure(figsize=(7, 5))
    for discipline, label in [("medicine", "Medicine"), ("cs", "CS")]:
        data = sorted([r for r in rows if r["discipline"] == discipline], key=lambda r: r["k"])
        if not data:
            continue
        ks = [r["k"] for r in data]
        vals = [r[metric_key] for r in data]
        plt.plot(ks, vals, marker="o", label=label)
    plt.xlabel("PCA dimension (k)")
    plt.ylabel(f"{metric_key.title()} correlation")
    plt.title(f"{metric_key.title()} corr vs PCA dimension ({metric})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Dimensionality and correlation analysis")
    parser.add_argument("--emb_dir", default="emb")
    parser.add_argument("--out_dir", default="results")
    parser.add_argument("--log_dir", default="logs")
    parser.add_argument("--sample_per_label", type=int, default=1000)
    parser.add_argument("--max_points_per_discipline", type=int, default=20000)
    parser.add_argument("--pairs_per_dim", type=int, default=10000)
    parser.add_argument("--knn_k", type=int, default=10)
    parser.add_argument("--metric", choices=["euclidean", "cosine"], default="cosine")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_workers", type=int, default=0)
    parser.add_argument("--pca_dims", type=str, default="10,20,50,100,200")
    args = parser.parse_args()

    ensure_dir(args.out_dir)
    ensure_dir(args.log_dir)

    labels = list_labels(args.emb_dir)
    pca_log_path = os.path.join(args.log_dir, "pca_task.log")
    corr_log_path = os.path.join(args.log_dir, "corr_task.log")

    max_workers = args.max_workers if args.max_workers > 0 else None

    k95_rows = []
    with open(pca_log_path, "w", encoding="utf-8") as log_f:
        log_f.write("label\tdiscipline\tn_used\tk95\telapsed_s\terror\n")
        cfg = {
            "emb_dir": args.emb_dir,
            "sample_per_label": args.sample_per_label,
            "seed": args.seed,
        }
        tasks = [(label, cfg) for label in labels]
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            futures = [ex.submit(process_label_k95, t) for t in tasks]
            for fut in tqdm(as_completed(futures), total=len(futures), desc="Processing subtopics"):
                res = fut.result()
                log_f.write(
                    f"{res['label']}\t{res['discipline']}\t{res['n_used']}\t{res['k95']}\t"
                    f"{res['elapsed']:.2f}\t{res['error']}\n"
                )
                if res.get("error"):
                    continue
                k95_rows.append(res)

    save_csv(
        os.path.join(args.out_dir, "k95_by_label.csv"),
        ["label", "k95", "discipline"],
        [[r["label"], r["k95"], r["discipline"]] for r in k95_rows],
    )
    plot_k95_boxplot(
        k95_rows, os.path.join(args.out_dir, "k95_boxplot_label1_vs_label2.png")
    )

    discipline_labels = {
        "medicine": [l for l in labels if l.startswith("med_")],
        "cs": [l for l in labels if l.startswith("cs_")],
    }
    dims = [int(x.strip()) for x in args.pca_dims.split(",") if x.strip()]
    corr_rows = []
    with open(corr_log_path, "w", encoding="utf-8") as log_f:
        log_f.write("discipline\tk\tn_used\tpearson\tspearman\telapsed_s\terror\n")
        cfg = {
            "emb_dir": args.emb_dir,
            "sample_per_label": args.sample_per_label,
            "max_points": args.max_points_per_discipline,
            "pairs_per_dim": args.pairs_per_dim,
            "knn_k": args.knn_k,
            "metric": args.metric,
            "seed": args.seed,
            "discipline_labels": discipline_labels,
        }
        tasks = [(disc, k, cfg) for disc in ["medicine", "cs"] for k in dims]
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            futures = [ex.submit(process_corr_dim, t) for t in tasks]
            for fut in tqdm(as_completed(futures), total=len(futures), desc="Disciplines × dims"):
                res = fut.result()
                log_f.write(
                    f"{res['discipline']}\t{res['k']}\t{res['n_used']}\t"
                    f"{res['pearson']:.4f}\t{res['spearman']:.4f}\t"
                    f"{res['elapsed']:.2f}\t{res['error']}\n"
                )
                if res.get("error"):
                    continue
                corr_rows.append(res)

    plot_corr_curves(
        corr_rows,
        "medicine",
        os.path.join(args.out_dir, "corr_vs_dim_med.png"),
    )
    plot_corr_curves(
        corr_rows,
        "cs",
        os.path.join(args.out_dir, "corr_vs_dim_cs.png"),
    )
    plot_corr_compare(
        corr_rows,
        os.path.join(args.out_dir, "corr_vs_dim_compare.png"),
        args.metric,
        use_spearman=True,
    )


if __name__ == "__main__":
    main()
