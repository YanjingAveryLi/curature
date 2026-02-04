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
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler, normalize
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


def pca_reduce(x: np.ndarray, k_dim: int, seed: int) -> np.ndarray:
    x = StandardScaler().fit_transform(clean_matrix(x))
    n_components = min(k_dim, x.shape[0], x.shape[1])
    pca = PCA(n_components=n_components, svd_solver="randomized", random_state=seed)
    try:
        x_red = pca.fit_transform(x)
    except Exception:
        pca = PCA(n_components=n_components, svd_solver="full", random_state=seed)
        x_red = pca.fit_transform(x)
    return clean_matrix(x_red)


def run_kmeans(x: np.ndarray, n_clusters: int, seed: int) -> Tuple[np.ndarray, int]:
    k = min(n_clusters, x.shape[0])
    if k < 2:
        return np.array([], dtype=int), 0
    model = KMeans(n_clusters=k, random_state=seed, n_init="auto")
    labels = model.fit_predict(x)
    return labels, k


def try_hdbscan(x: np.ndarray, min_cluster_size: int, seed: int) -> Tuple[np.ndarray, int]:
    try:
        import hdbscan
    except Exception:
        return np.array([], dtype=int), 0
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=max(5, min_cluster_size // 2),
        prediction_data=False,
        gen_min_span_tree=False,
    )
    labels = clusterer.fit_predict(x)
    n_clusters = len({l for l in labels if l >= 0})
    return labels, n_clusters


def score_clusters(
    x: np.ndarray, labels: np.ndarray, ignore_noise: bool = False
) -> Tuple[float, float]:
    if labels.size == 0:
        return float("nan"), float("nan")
    if ignore_noise:
        keep = labels >= 0
        if keep.sum() < 2:
            return float("nan"), float("nan")
        x = x[keep]
        labels = labels[keep]
    if len(set(labels)) < 2:
        return float("nan"), float("nan")
    sil = float(silhouette_score(x, labels))
    db = float(davies_bouldin_score(x, labels))
    return sil, db


def process_label_dim(args: Tuple[str, int, Dict]) -> Dict:
    label, k_dim, cfg = args
    emb_dir = cfg["emb_dir"]
    sample_n = cfg["sample_per_label"]
    seed = cfg["seed"]
    n_clusters = cfg["n_clusters"]
    algo = cfg["cluster_algo"]
    start = time.time()
    try:
        x, n_used = load_label_sample(emb_dir, label, sample_n, seed + k_dim)
        if x.size == 0 or n_used < 2:
            return {
                "label": label,
                "discipline": infer_discipline(label),
                "k": k_dim,
                "silhouette": float("nan"),
                "davies_bouldin": float("nan"),
                "n_clusters": 0,
                "elapsed_s": time.time() - start,
                "error": "insufficient_samples",
                "algo": algo,
            }
        x_red = pca_reduce(x, k_dim, seed)

        if algo == "hdbscan":
            labels, n_found = try_hdbscan(x_red, min_cluster_size=10, seed=seed)
            if labels.size == 0:
                algo = "kmeans"
            else:
                sil, db = score_clusters(x_red, labels, ignore_noise=True)
                return {
                    "label": label,
                    "discipline": infer_discipline(label),
                    "k": k_dim,
                    "silhouette": sil,
                    "davies_bouldin": db,
                    "n_clusters": n_found,
                    "elapsed_s": time.time() - start,
                    "error": None,
                    "algo": "hdbscan",
                }

        labels, n_found = run_kmeans(x_red, n_clusters, seed)
        sil, db = score_clusters(x_red, labels, ignore_noise=False)
        return {
            "label": label,
            "discipline": infer_discipline(label),
            "k": k_dim,
            "silhouette": sil,
            "davies_bouldin": db,
            "n_clusters": n_found,
            "elapsed_s": time.time() - start,
            "error": None,
            "algo": "kmeans",
        }
    except Exception:
        return {
            "label": label,
            "discipline": infer_discipline(label),
            "k": k_dim,
            "silhouette": float("nan"),
            "davies_bouldin": float("nan"),
            "n_clusters": 0,
            "elapsed_s": time.time() - start,
            "error": traceback.format_exc(),
            "algo": algo,
        }


def save_csv(path: str, header: List[str], rows: List[List]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def summarize_cluster_quality(rows: List[Dict]) -> str:
    by_k: Dict[int, List[Dict]] = {}
    by_label: Dict[str, List[Dict]] = {}
    for r in rows:
        by_k.setdefault(int(r["k"]), []).append(r)
        by_label.setdefault(r["label"], []).append(r)

    lines = ["[Cluster Quality Summary]"]
    for k, items in sorted(by_k.items()):
        sils = [r["silhouette"] for r in items if np.isfinite(r["silhouette"])]
        dbs = [r["davies_bouldin"] for r in items if np.isfinite(r["davies_bouldin"])]
        sil_mean = float(np.mean(sils)) if sils else float("nan")
        db_mean = float(np.mean(dbs)) if dbs else float("nan")
        lines.append(f"k={k}: mean silhouette={sil_mean:.4f}, mean DB={db_mean:.4f}")

    lines.append("")
    lines.append("[Best k per label]")
    for label, items in sorted(by_label.items()):
        best_sil = max(
            items,
            key=lambda r: r["silhouette"]
            if np.isfinite(r["silhouette"])
            else -np.inf,
        )
        best_db = min(
            items,
            key=lambda r: r["davies_bouldin"]
            if np.isfinite(r["davies_bouldin"])
            else np.inf,
        )
        lines.append(
            f"{label}\t{best_sil['discipline']}\t"
            f"best_sil_k={best_sil['k']}({best_sil['silhouette']:.4f})\t"
            f"best_db_k={best_db['k']}({best_db['davies_bouldin']:.4f})"
        )
    return "\n".join(lines) + "\n"


def plot_cluster_boxplot(rows: List[Dict], out_path: str) -> None:
    import matplotlib.pyplot as plt

    ks = sorted({int(r["k"]) for r in rows})
    data = []
    for k in ks:
        vals = [r["silhouette"] for r in rows if int(r["k"]) == k]
        data.append(vals)
    plt.figure(figsize=(6.5, 5))
    plt.boxplot(data, labels=[str(k) for k in ks], showfliers=False)
    plt.xlabel("PCA dimension (k)")
    plt.ylabel("Silhouette score")
    plt.title("Cluster quality vs PCA dimension")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_silhouette_curve(rows: List[Dict], out_path: str) -> None:
    import matplotlib.pyplot as plt

    ks = sorted({int(r["k"]) for r in rows})
    means = []
    stds = []
    for k in ks:
        vals = [r["silhouette"] for r in rows if int(r["k"]) == k]
        vals = [v for v in vals if np.isfinite(v)]
        means.append(float(np.mean(vals)) if vals else float("nan"))
        stds.append(float(np.std(vals)) if vals else float("nan"))
    plt.figure(figsize=(6.5, 5))
    plt.errorbar(ks, means, yerr=stds, marker="o", capsize=3)
    plt.xlabel("PCA dimension (k)")
    plt.ylabel("Mean silhouette score")
    plt.title("Silhouette vs PCA dimension")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def persistence_entropy(lifetimes: np.ndarray) -> float:
    lifetimes = lifetimes[np.isfinite(lifetimes)]
    lifetimes = lifetimes[lifetimes > 0]
    if lifetimes.size == 0:
        return 0.0
    probs = lifetimes / lifetimes.sum()
    return float(-(probs * np.log(probs + 1e-12)).sum())


def compute_pairwise_distances(x: np.ndarray, metric: str) -> np.ndarray:
    from sklearn.metrics import pairwise_distances

    if metric == "cosine":
        x = normalize(x, norm="l2")
    return pairwise_distances(x, metric=metric, n_jobs=-1)


def run_tda(label: str, cfg: Dict) -> Dict:
    emb_dir = cfg["emb_dir"]
    sample_n = cfg["sample_per_label"]
    seed = cfg["seed"]
    metric = cfg["tda_metric"]
    maxdim = cfg["tda_maxdim"]
    start = time.time()
    try:
        from ripser import ripser

        x, n_used = load_label_sample(emb_dir, label, sample_n, seed)
        if x.size == 0 or n_used < 2:
            return {
                "label": label,
                "discipline": infer_discipline(label),
                "n_used": n_used,
                "metric": metric,
                "num_components": 0,
                "num_loops": 0,
                "persistence_entropy": 0.0,
                "max_persistence_h1": 0.0,
                "elapsed_s": time.time() - start,
                "error": "insufficient_samples",
                "dgms": None,
            }
        x = clean_matrix(x.astype(np.float64, copy=False))
        dists = compute_pairwise_distances(x, metric)
        result = ripser(dists, maxdim=maxdim, distance_matrix=True)
        dgms = result.get("dgms", [])
        h0 = dgms[0] if len(dgms) > 0 else np.empty((0, 2))
        h1 = dgms[1] if len(dgms) > 1 else np.empty((0, 2))
        lifetimes = np.concatenate(
            [
                (h0[:, 1] - h0[:, 0]) if h0.size else np.array([]),
                (h1[:, 1] - h1[:, 0]) if h1.size else np.array([]),
            ]
        )
        max_h1 = float(np.max(h1[:, 1] - h1[:, 0])) if h1.size else 0.0
        return {
            "label": label,
            "discipline": infer_discipline(label),
            "n_used": n_used,
            "metric": metric,
            "num_components": int(len(h0)),
            "num_loops": int(len(h1)),
            "persistence_entropy": persistence_entropy(lifetimes),
            "max_persistence_h1": max_h1,
            "elapsed_s": time.time() - start,
            "error": None,
            "dgms": dgms,
        }
    except Exception:
        return {
            "label": label,
            "discipline": infer_discipline(label),
            "n_used": 0,
            "metric": metric,
            "num_components": 0,
            "num_loops": 0,
            "persistence_entropy": 0.0,
            "max_persistence_h1": 0.0,
            "elapsed_s": time.time() - start,
            "error": traceback.format_exc(),
            "dgms": None,
        }


def plot_tda_diagrams(rows: List[Dict], discipline: str, out_path: str) -> None:
    try:
        from persim import plot_diagrams
    except Exception:
        return
    import matplotlib.pyplot as plt

    subset = [r for r in rows if r["discipline"] == discipline and r.get("dgms")]
    if not subset:
        return
    n = len(subset)
    cols = min(2, n)
    rows_n = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(6.5 * cols, 5 * rows_n))
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])
    axes = axes.flatten()
    for ax, item in zip(axes, subset):
        plt.sca(ax)
        plot_diagrams(item["dgms"], show=False)
        ax.set_title(item["label"])
    for ax in axes[len(subset) :]:
        ax.axis("off")
    fig.suptitle(f"TDA persistence diagrams ({discipline})")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Clustering stability and topology analysis")
    parser.add_argument("--emb_dir", default="emb")
    parser.add_argument("--out_dir", default="results")
    parser.add_argument("--plot_dir", default="plots")
    parser.add_argument("--sample_per_label", type=int, default=2000)
    parser.add_argument("--pca_dims", type=str, default="10,50,100")
    parser.add_argument("--n_clusters", type=int, default=5)
    parser.add_argument("--cluster_algo", choices=["kmeans", "hdbscan"], default="kmeans")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_workers", type=int, default=0)
    parser.add_argument("--skip_cluster", action="store_true")
    parser.add_argument("--skip_tda", action="store_true")
    parser.add_argument("--tda_labels", type=str, default="")
    parser.add_argument("--tda_metric", choices=["euclidean", "cosine"], default="cosine")
    parser.add_argument("--tda_maxdim", type=int, default=1)
    parser.add_argument("--max_workers_tda", type=int, default=0)
    args = parser.parse_args()

    ensure_dir(args.out_dir)
    ensure_dir(args.plot_dir)
    labels = list_labels(args.emb_dir)
    dims = [int(x.strip()) for x in args.pca_dims.split(",") if x.strip()]

    if not args.skip_cluster:
        max_workers = args.max_workers if args.max_workers > 0 else None
        cluster_rows: List[Dict] = []
        error_log_path = os.path.join(args.out_dir, "cluster_quality_errors.log")
        cfg = {
            "emb_dir": args.emb_dir,
            "sample_per_label": args.sample_per_label,
            "seed": args.seed,
            "n_clusters": args.n_clusters,
            "cluster_algo": args.cluster_algo,
        }
        tasks = [(label, k_dim, cfg) for label in labels for k_dim in dims]
        with open(error_log_path, "w", encoding="utf-8") as err_f:
            with ProcessPoolExecutor(max_workers=max_workers) as ex:
                futures = [ex.submit(process_label_dim, t) for t in tasks]
                for fut in tqdm(
                    as_completed(futures),
                    total=len(futures),
                    desc="Processing clusters",
                ):
                    res = fut.result()
                    if res.get("error"):
                        err_f.write(f"{res['label']}\t{res['k']}\t{res['error']}\n")
                        continue
                    cluster_rows.append(res)

        save_csv(
            os.path.join(args.out_dir, "cluster_quality_vs_dim.csv"),
            [
                "label",
                "discipline",
                "k",
                "silhouette",
                "davies_bouldin",
                "n_clusters",
                "elapsed_s",
                "algo",
            ],
            [
                [
                    r["label"],
                    r["discipline"],
                    r["k"],
                    r["silhouette"],
                    r["davies_bouldin"],
                    r["n_clusters"],
                    r["elapsed_s"],
                    r["algo"],
                ]
                for r in cluster_rows
            ],
        )

        summary = summarize_cluster_quality(cluster_rows)
        with open(
            os.path.join(args.out_dir, "cluster_quality_summary.txt"),
            "w",
            encoding="utf-8",
        ) as f:
            f.write(summary)

        plot_cluster_boxplot(
            cluster_rows, os.path.join(args.plot_dir, "cluster_quality_boxplot.png")
        )
        plot_silhouette_curve(
            cluster_rows, os.path.join(args.plot_dir, "silhouette_vs_dim.png")
        )

    if not args.skip_tda:
        tda_labels: List[str] = []
        if args.tda_labels:
            tda_labels = [l.strip() for l in args.tda_labels.split(",") if l.strip()]
        else:
            meds = [l for l in labels if l.startswith("med_")][:2]
            css = [l for l in labels if l.startswith("cs_")][:2]
            tda_labels = meds + css

        max_workers_tda = (
            args.max_workers_tda
            if args.max_workers_tda > 0
            else min(4, max(1, (os.cpu_count() or 2) // 2))
        )
        tda_rows: List[Dict] = []
        tda_error_log = os.path.join(args.out_dir, "tda_errors.log")
        cfg = {
            "emb_dir": args.emb_dir,
            "sample_per_label": args.sample_per_label,
            "seed": args.seed,
            "tda_metric": args.tda_metric,
            "tda_maxdim": args.tda_maxdim,
        }
        with open(tda_error_log, "w", encoding="utf-8") as err_f:
            with ProcessPoolExecutor(max_workers=max_workers_tda) as ex:
                futures = [ex.submit(run_tda, l, cfg) for l in tda_labels]
                for fut in tqdm(
                    as_completed(futures),
                    total=len(futures),
                    desc="Computing TDA",
                ):
                    res = fut.result()
                    if res.get("error"):
                        err_f.write(f"{res['label']}\t{res['error']}\n")
                        continue
                    tda_rows.append(res)

        save_csv(
            os.path.join(args.out_dir, "tda_summary.csv"),
            [
                "label",
                "discipline",
                "n_used",
                "metric",
                "num_components",
                "num_loops",
                "persistence_entropy",
                "max_persistence_h1",
                "elapsed_s",
            ],
            [
                [
                    r["label"],
                    r["discipline"],
                    r["n_used"],
                    r["metric"],
                    r["num_components"],
                    r["num_loops"],
                    r["persistence_entropy"],
                    r["max_persistence_h1"],
                    r["elapsed_s"],
                ]
                for r in tda_rows
            ],
        )

        plot_tda_diagrams(
            tda_rows, "medicine", os.path.join(args.plot_dir, "tda_persistence_med.png")
        )
        plot_tda_diagrams(
            tda_rows, "cs", os.path.join(args.plot_dir, "tda_persistence_cs.png")
        )


if __name__ == "__main__":
    main()
