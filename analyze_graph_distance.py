#!/usr/bin/env python3
import argparse
import csv
import hashlib
import json
import math
import os
import random
import warnings
import time
import traceback
from multiprocessing import Pool, cpu_count, Manager
import threading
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


def read_meta(meta_path: str) -> List[Dict]:
    rows = []
    with open(meta_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def sample_pairs(n: int, k: int, seed: int) -> List[Tuple[int, int]]:
    rng = random.Random(seed)
    pairs = []
    for _ in range(k):
        i = rng.randrange(n)
        j = rng.randrange(n)
        while j == i:
            j = rng.randrange(n)
        pairs.append((i, j))
    return pairs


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


def compute_pair_distances(
    x: np.ndarray,
    graph: csr_matrix,
    pairs: List[Tuple[int, int]],
    metric: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    unique_sources = sorted({i for i, _ in pairs})
    source_to_idx = {s: idx for idx, s in enumerate(unique_sources)}
    dist_graph = dijkstra(csgraph=graph, directed=True, indices=unique_sources)
    de = []
    dg = []
    valid_pairs = []
    for i, j in pairs:
        g = dist_graph[source_to_idx[i], j]
        if not np.isfinite(g):
            continue
        if metric == "cosine":
            de.append(1.0 - float(np.dot(x[i], x[j])))
        else:
            de.append(float(np.linalg.norm(x[i] - x[j])))
        dg.append(g)
        valid_pairs.append((i, j))
    return np.array(de), np.array(dg), np.array(valid_pairs)


def compute_correlations(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    if len(x) < 2:
        return float("nan"), float("nan")
    pearson = float(np.corrcoef(x, y)[0, 1])
    rank_x = np.argsort(np.argsort(x))
    rank_y = np.argsort(np.argsort(y))
    spearman = float(np.corrcoef(rank_x, rank_y)[0, 1])
    return pearson, spearman


def plot_scatter(x: np.ndarray, y: np.ndarray, title: str, path: str) -> None:
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 6))
    plt.scatter(x, y, s=6, alpha=0.4)
    if len(x) >= 2:
        coeff = np.polyfit(x, y, 1)
        xs = np.linspace(np.min(x), np.max(x), 100)
        ys = coeff[0] * xs + coeff[1]
        plt.plot(xs, ys, color="red", linewidth=1.2)
    plt.xlabel("d_embed")
    plt.ylabel("d_graph")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def stable_seed(base: int, label: str) -> int:
    h = hashlib.md5(label.encode("utf-8")).hexdigest()
    return base + int(h[:8], 16)


def preprocess_embeddings(x: np.ndarray, metric: str) -> np.ndarray:
    x = np.nan_to_num(x, posinf=0.0, neginf=0.0)
    if metric == "cosine":
        x = normalize(x, norm="l2")
    else:
        x = StandardScaler().fit_transform(x)
    x = np.nan_to_num(x, posinf=0.0, neginf=0.0)
    x = np.clip(x, -1e3, 1e3)
    return x


def compute_k95_from_pca(pca: PCA) -> int:
    if not hasattr(pca, "explained_variance_ratio_"):
        return 0
    cumsum = np.cumsum(pca.explained_variance_ratio_)
    for i, v in enumerate(cumsum, start=1):
        if v >= 0.95:
            return i
    return len(cumsum)


def process_label(args: Tuple[str, Dict]) -> Dict:
    label, cfg = args
    emb_dir = cfg["emb_dir"]
    metric = cfg["metric"]
    n_components = cfg["n_components"]
    k = cfg["k"]
    pairs_per_label = cfg["pairs_per_label"]
    seed = cfg["seed"]

    start = time.time()
    x_path = os.path.join(emb_dir, label, "X.npy")
    progress_q = cfg.get("progress_q")
    if progress_q:
        progress_q.put((label, "load"))
    meta_path = os.path.join(emb_dir, label, "meta.jsonl")
    if not os.path.exists(x_path) or not os.path.exists(meta_path):
        return {"label": label, "error": "missing_files"}

    x = np.load(x_path, mmap_mode="r")
    meta = read_meta(meta_path)
    n = min(x.shape[0], len(meta))
    x = np.asarray(x[:n], dtype=np.float64)
    meta = meta[:n]

    x = preprocess_embeddings(x, metric)
    if progress_q:
        progress_q.put((label, "pca"))
    pca_kwargs = dict(
        n_components=min(n_components, n, x.shape[1]),
        random_state=seed,
    )
    use_full = not np.isfinite(x).all()
    if use_full:
        x = np.nan_to_num(x, posinf=0.0, neginf=0.0)
        pca = PCA(svd_solver="full", **pca_kwargs)
        x_red = pca.fit_transform(x)
    else:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", RuntimeWarning)
            pca = PCA(
                svd_solver="randomized",
                iterated_power=2,
                power_iteration_normalizer="QR",
                **pca_kwargs,
            )
            x_red = pca.fit_transform(x)
            has_warn = any("matmul" in str(wi.message) for wi in w)
        if has_warn or not np.isfinite(x_red).all():
            x = np.nan_to_num(x, posinf=0.0, neginf=0.0)
            pca = PCA(svd_solver="full", **pca_kwargs)
            x_red = pca.fit_transform(x)
    k95 = compute_k95_from_pca(pca)

    if metric == "cosine":
        x_red = normalize(x_red, norm="l2")
    if progress_q:
        progress_q.put((label, "knn"))
    graph = build_knn_graph(x_red, k, metric)

    label_seed = stable_seed(seed, label)
    pairs = sample_pairs(n, pairs_per_label, label_seed)
    if progress_q:
        progress_q.put((label, "dijkstra"))
    de, dg, valid_pairs = compute_pair_distances(x_red, graph, pairs, metric)
    if progress_q:
        progress_q.put((label, "pairs"))
    pearson, spearman = compute_correlations(de, dg)

    ratios = dg / (de + 1e-8)
    fail_rows = []
    top_count = 0
    if len(ratios) > 0:
        thresh = np.quantile(ratios, 0.995)
        top_idx = np.where(ratios >= thresh)[0]
        top_count = len(top_idx)
        for idx in top_idx:
            i, j = valid_pairs[idx]
            m1 = meta[i]
            m2 = meta[j]
            fail_rows.append(
                [
                    label,
                    m1.get("openalex_id"),
                    m1.get("title"),
                    m1.get("year"),
                    m2.get("openalex_id"),
                    m2.get("title"),
                    m2.get("year"),
                    float(de[idx]),
                    float(dg[idx]),
                    float(ratios[idx]),
                ]
            )

    elapsed = time.time() - start
    return {
        "label": label,
        "n_samples": n,
        "k95": k95,
        "n_pairs": len(valid_pairs),
        "pearson": pearson,
        "spearman": spearman,
        "fail_rows": fail_rows,
        "top_count": top_count,
        "de": de,
        "dg": dg,
        "elapsed": elapsed,
        "error": None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Embedding vs graph distance correlation")
    parser.add_argument("--emb_dir", default="emb")
    parser.add_argument("--out_dir", default="reports/graph")
    parser.add_argument("--n_components", type=int, default=100)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--metric", choices=["euclidean", "cosine"], default="cosine")
    parser.add_argument("--pairs_per_label", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--theme_scatter_points", type=int, default=20000)
    parser.add_argument("--max_workers", type=int, default=0)
    parser.add_argument("--labels", type=str, default="")
    parser.add_argument("--max_labels", type=int, default=0)
    parser.add_argument("--fine_progress", type=str, default="false")
    args = parser.parse_args()

    ensure_dir(args.out_dir)
    labels = list_labels(args.emb_dir)
    if args.labels:
        keep = {l.strip() for l in args.labels.split(",") if l.strip()}
        labels = [l for l in labels if l in keep]
    if args.max_labels and args.max_labels > 0:
        labels = labels[: args.max_labels]
    corr_rows: List[List] = []
    fail_rows: List[List] = []
    error_log_path = os.path.join(args.out_dir, "error.log")
    task_log_path = os.path.join(args.out_dir, "graph_task.log")

    theme_de = {"medicine": [], "cs": []}
    theme_dg = {"medicine": [], "cs": []}
    total_pairs = 0
    pearsons = []
    top_counts = []

    progress_q = None
    if args.fine_progress.lower() != "false":
        progress_q = Manager().Queue()

    cfg = {
        "emb_dir": args.emb_dir,
        "metric": args.metric,
        "n_components": args.n_components,
        "k": args.k,
        "pairs_per_label": args.pairs_per_label,
        "seed": args.seed,
        "progress_q": progress_q,
    }

    workers = min(cpu_count(), 8)
    if args.max_workers and args.max_workers > 0:
        workers = min(workers, args.max_workers)

    start_time = time.time()
    with open(task_log_path, "w", encoding="utf-8") as log_f, open(
        error_log_path, "w", encoding="utf-8"
    ) as err_f:
        log_f.write("label\tn_samples\tk95\tn_pairs\tpearson\tspearman\telapsed_s\n")
        with Pool(processes=workers) as pool:
            bar = tqdm(total=len(labels), desc="labels", ncols=100)
            stage_bar = None
            stop_event = threading.Event()

            if progress_q is not None:
                stage_total = len(labels) * 5
                stage_bar = tqdm(total=stage_total, desc="stages", ncols=100, position=1)

                def _drain_queue():
                    while not stop_event.is_set():
                        try:
                            label, stage = progress_q.get(timeout=0.2)
                        except Exception:
                            continue
                        stage_bar.update(1)
                        stage_bar.set_postfix(stage=stage, label=label)

                t = threading.Thread(target=_drain_queue, daemon=True)
                t.start()

            for result in pool.imap_unordered(process_label, [(l, cfg) for l in labels]):
                if result.get("error"):
                    err_f.write(f"{result['label']}\t{result['error']}\n")
                    bar.update(1)
                    continue
                label = result["label"]
                corr_rows.append(
                    [
                        label,
                        result["n_pairs"],
                        result["pearson"],
                        result["spearman"],
                    ]
                )
                fail_rows.extend(result["fail_rows"])
                total_pairs += result["n_pairs"]
                pearsons.append(result["pearson"])
                top_counts.append(result["top_count"])

                log_f.write(
                    f"{label}\t{result['n_samples']}\t{result['k95']}\t{result['n_pairs']}\t"
                    f"{result['pearson']:.4f}\t{result['spearman']:.4f}\t{result['elapsed']:.2f}\n"
                )

                theme = (
                    "medicine"
                    if label.startswith("med_")
                    else "cs"
                    if label.startswith("cs_")
                    else None
                )
                if theme:
                    theme_de[theme].extend(result["de"].tolist())
                    theme_dg[theme].extend(result["dg"].tolist())

                bar.update(1)
                done = bar.n
                elapsed = time.time() - start_time
                avg_per = elapsed / max(done, 1)
                eta = avg_per * (len(labels) - done)
                bar.set_postfix(
                    avg_s=f"{avg_per:.1f}",
                    eta_s=f"{eta:.0f}",
                    last=f"{result['elapsed']:.1f}s",
                )
            bar.close()
            if stage_bar:
                stop_event.set()
                stage_bar.close()

    with open(os.path.join(args.out_dir, "corr_table.csv"), "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "n_pairs", "pearson", "spearman"])
        writer.writerows(corr_rows)

    with open(os.path.join(args.out_dir, "fail_pairs_top.csv"), "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "label",
                "openalex_id_1",
                "title_1",
                "year_1",
                "openalex_id_2",
                "title_2",
                "year_2",
                "d_embed",
                "d_graph",
                "ratio",
            ]
        )
        writer.writerows(fail_rows)

    for theme in ["medicine", "cs"]:
        if not theme_de[theme]:
            continue
        de = np.array(theme_de[theme], dtype=np.float64)
        dg = np.array(theme_dg[theme], dtype=np.float64)
        if len(de) > args.theme_scatter_points:
            idx = np.random.default_rng(args.seed).choice(len(de), args.theme_scatter_points, replace=False)
            de = de[idx]
            dg = dg[idx]
        plot_scatter(
            de,
            dg,
            f"{theme} d_graph vs d_embed ({args.metric})",
            os.path.join(args.out_dir, f"scatter_{theme}.png"),
        )

    avg_corr = float(np.nanmean(pearsons)) if pearsons else float("nan")
    avg_top = float(np.mean(top_counts)) if top_counts else 0.0
    std_top = float(np.std(top_counts)) if top_counts else 0.0
    summary = (
        "[Summary]\n"
        f"Total labels processed: {len(corr_rows)}\n"
        f"Total valid pairs: {total_pairs}\n"
        f"Average corr (Pearson): {avg_corr:.4f}\n"
        f"Avg ratio top-0.5% count: {avg_top:.1f} ± {std_top:.1f}\n"
    )
    with open(task_log_path, "a", encoding="utf-8") as log_f:
        log_f.write(summary)
    print(summary)


if __name__ == "__main__":
    main()
