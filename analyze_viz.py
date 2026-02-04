#!/usr/bin/env python3
import argparse
import csv
import json
import os
import random
from typing import Dict, List, Tuple, Optional

import matplotlib.pyplot as plt
import numpy as np
import glob
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_distances
from sklearn.preprocessing import StandardScaler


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


def read_works_index(works_path: str) -> Dict[str, Dict]:
    index = {}
    if not os.path.exists(works_path):
        return index
    with open(works_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            openalex_id = rec.get("openalex_id")
            if not openalex_id:
                continue
            index[openalex_id] = rec
    return index


def concepts_entropy(concepts: List[Dict]) -> float:
    if not concepts:
        return float("nan")
    uniq = {c.get("id") for c in concepts if c.get("id")}
    n = len(uniq)
    if n == 0:
        return float("nan")
    return float(np.log(n))


def compute_direction(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, float]:
    x64 = x.astype(np.float64, copy=False)
    y64 = y.astype(np.float64, copy=False)
    xz = StandardScaler().fit_transform(x64)
    yz = (y64 - np.mean(y64)) / (np.std(y64) + 1e-8)
    coef, _, _, _ = np.linalg.lstsq(xz, yz, rcond=None)
    norm = np.linalg.norm(coef)
    if norm == 0:
        return coef, 0.0
    coef = coef / norm
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        y_pred = xz @ coef
    corr = float(np.corrcoef(yz, y_pred)[0, 1])
    return coef, corr


def compute_k95(x: np.ndarray, max_components: int) -> int:
    n_components = min(max_components, x.shape[0], x.shape[1])
    x64 = x.astype(np.float64, copy=False)
    pca = PCA(n_components=n_components, svd_solver="full")
    pca.fit(x64)
    cumsum = np.cumsum(pca.explained_variance_ratio_)
    for i, v in enumerate(cumsum, start=1):
        if v >= 0.95:
            return i
    return n_components


def save_csv(path: str, header: List[str], rows: List[List]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def maybe_umap(enabled: bool):
    if not enabled:
        return None
    try:
        import umap  # type: ignore
    except Exception:
        return None
    return umap.UMAP(n_components=2, random_state=42)


def scatter_points(points: np.ndarray, labels: List[str], title: str, path: str) -> None:
    plt.figure(figsize=(10, 8))
    unique = sorted(set(labels))
    colors = plt.cm.tab20(np.linspace(0, 1, len(unique)))
    for i, lab in enumerate(unique):
        idx = [j for j, v in enumerate(labels) if v == lab]
        pts = points[idx]
        plt.scatter(pts[:, 0], pts[:, 1], s=6, alpha=0.5, color=colors[i], label=lab)
    plt.title(title)
    plt.legend(markerscale=2, fontsize=8, loc="best")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def scatter_centroids(points: np.ndarray, labels: List[str], title: str, path: str) -> None:
    plt.figure(figsize=(8, 6))
    plt.scatter(points[:, 0], points[:, 1], s=40, alpha=0.9)
    for i, lab in enumerate(labels):
        plt.text(points[i, 0], points[i, 1], lab, fontsize=8)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def scatter_points_3d(points: np.ndarray, labels: List[str], title: str, path: str) -> None:
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    unique = sorted(set(labels))
    colors = plt.cm.tab20(np.linspace(0, 1, len(unique)))
    for i, lab in enumerate(unique):
        idx = [j for j, v in enumerate(labels) if v == lab]
        pts = points[idx]
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=6, alpha=0.5, color=colors[i], label=lab)
    ax.set_title(title)
    ax.legend(markerscale=2, fontsize=8, loc="best")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def scatter_centroids_3d(points: np.ndarray, labels: List[str], title: str, path: str) -> None:
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=40, alpha=0.9)
    for i, lab in enumerate(labels):
        ax.text(points[i, 0], points[i, 1], points[i, 2], lab, fontsize=8)
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def scatter_points_3d_html(points: np.ndarray, labels: List[str], title: str, path: str) -> None:
    try:
        import plotly.express as px  # type: ignore
    except Exception:
        return
    fig = px.scatter_3d(
        x=points[:, 0],
        y=points[:, 1],
        z=points[:, 2],
        color=labels,
        title=title,
        opacity=0.6,
    )
    fig.update_traces(marker=dict(size=3))
    fig.write_html(path)


def scatter_centroids_3d_html(points: np.ndarray, labels: List[str], title: str, path: str) -> None:
    try:
        import plotly.express as px  # type: ignore
    except Exception:
        return
    fig = px.scatter_3d(
        x=points[:, 0],
        y=points[:, 1],
        z=points[:, 2],
        color=labels,
        title=title,
        opacity=0.9,
    )
    fig.update_traces(marker=dict(size=6))
    fig.write_html(path)


def scatter_points_3d_html_color(
    points: np.ndarray,
    values: np.ndarray,
    title: str,
    path: str,
    cbar_label: str,
    highlight_mask: Optional[np.ndarray] = None,
) -> None:
    try:
        import plotly.express as px  # type: ignore
    except Exception:
        return
    fig = px.scatter_3d(
        x=points[:, 0],
        y=points[:, 1],
        z=points[:, 2],
        color=values,
        title=title,
        labels={"color": cbar_label},
        opacity=0.6,
        color_continuous_scale="Viridis",
    )
    fig.update_traces(marker=dict(size=3))
    if highlight_mask is not None and highlight_mask.any():
        fig.add_scatter3d(
            x=points[highlight_mask, 0],
            y=points[highlight_mask, 1],
            z=points[highlight_mask, 2],
            mode="markers",
            marker=dict(size=5, color="red", symbol="circle-open"),
            name="interdisciplinary",
        )
    fig.write_html(path)


def plot_heatmap(matrix: np.ndarray, labels: List[str], title: str, path: str) -> None:
    plt.figure(figsize=(10, 8))
    plt.imshow(matrix, cmap="viridis")
    plt.colorbar()
    plt.xticks(range(len(labels)), labels, rotation=90, fontsize=8)
    plt.yticks(range(len(labels)), labels, fontsize=8)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def read_csv_table(path: str) -> Tuple[List[str], List[List[str]]]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        rows = list(reader)
    if not rows:
        return [], []
    return rows[0], rows[1:]


def plot_direction_bar(csv_path: str, out_path: str, title: str) -> None:
    header, rows = read_csv_table(csv_path)
    if not rows:
        return
    labels = []
    values = []
    for r in rows:
        if len(r) < 3:
            continue
        labels.append(r[0])
        try:
            values.append(float(r[2]))
        except Exception:
            values.append(float("nan"))
    order = np.argsort(np.nan_to_num(values, nan=-1.0))
    labels = [labels[i] for i in order]
    values = [values[i] for i in order]
    plt.figure(figsize=(10, 6))
    plt.barh(labels, values)
    plt.title(title)
    plt.xlabel("corr")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_matrix_from_csv(csv_path: str, out_path: str, title: str) -> None:
    header, rows = read_csv_table(csv_path)
    if not rows or len(header) < 2:
        return
    labels = header[1:]
    matrix = []
    for r in rows:
        vals = []
        for v in r[1:]:
            try:
                vals.append(float(v))
            except Exception:
                vals.append(float("nan"))
        matrix.append(vals)
    mat = np.array(matrix, dtype=np.float64)
    plot_heatmap(mat, labels, title, out_path)


def plot_from_csvs(csv_dir: str, out_dir: str) -> None:
    ensure_dir(out_dir)
    mapping = {
        "time_direction.csv": "Time direction corr",
        "influence_direction.csv": "Influence direction corr",
        "entropy_direction.csv": "Entropy direction corr",
    }
    for fname, title in mapping.items():
        path = os.path.join(csv_dir, fname)
        if os.path.exists(path):
            out_path = os.path.join(out_dir, fname.replace(".csv", ".png"))
            plot_direction_bar(path, out_path, title)

    for csv_path in glob.glob(os.path.join(csv_dir, "within_*_direction_cosine.csv")):
        base = os.path.basename(csv_path).replace(".csv", "")
        out_path = os.path.join(out_dir, base + ".png")
        title = base.replace("_", " ")
        plot_matrix_from_csv(csv_path, out_path, title)


def sample_points(x: np.ndarray, n: int, seed: int) -> np.ndarray:
    if x.shape[0] <= n:
        return x
    rng = np.random.default_rng(seed)
    idx = rng.choice(x.shape[0], size=n, replace=False)
    return x[idx]


def sample_indices(n_total: int, n: int, seed: int) -> np.ndarray:
    if n_total <= n:
        return np.arange(n_total)
    rng = np.random.default_rng(seed)
    return rng.choice(n_total, size=n, replace=False)


def scatter_points_color(
    points: np.ndarray,
    values: np.ndarray,
    title: str,
    path: str,
    cbar_label: str,
    highlight_mask: Optional[np.ndarray] = None,
) -> None:
    plt.figure(figsize=(10, 8))
    sc = plt.scatter(points[:, 0], points[:, 1], c=values, cmap="viridis", s=6, alpha=0.6)
    if highlight_mask is not None and highlight_mask.any():
        plt.scatter(
            points[highlight_mask, 0],
            points[highlight_mask, 1],
            s=20,
            facecolors="none",
            edgecolors="red",
            linewidths=0.8,
            label="interdisciplinary",
        )
        plt.legend(loc="best", fontsize=8)
    plt.colorbar(sc, label=cbar_label)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def scatter_points_3d_color(
    points: np.ndarray,
    values: np.ndarray,
    title: str,
    path: str,
    cbar_label: str,
    highlight_mask: Optional[np.ndarray] = None,
) -> None:
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter(points[:, 0], points[:, 1], points[:, 2], c=values, cmap="viridis", s=6, alpha=0.6)
    if highlight_mask is not None and highlight_mask.any():
        ax.scatter(
            points[highlight_mask, 0],
            points[highlight_mask, 1],
            points[highlight_mask, 2],
            s=20,
            facecolors="none",
            edgecolors="red",
            linewidths=0.8,
            label="interdisciplinary",
        )
        ax.legend(loc="best", fontsize=8)
    fig.colorbar(sc, ax=ax, label=cbar_label)
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Embedding 可视化与分析")
    parser.add_argument("--emb_dir", default="emb")
    parser.add_argument("--out_dir", default="reports")
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--sample_points_per_label", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--umap", type=str, default="true")
    parser.add_argument("--pca_components", type=int, default=256)
    parser.add_argument("--plot_mode", choices=["2d", "3d", "both"], default="both")
    parser.add_argument("--interactive3d", type=str, default="false")
    parser.add_argument("--plot_from_csv", type=str, default="false")
    parser.add_argument("--csv_dir", default="reports")
    parser.add_argument("--highlight_interdisciplinary", type=str, default="true")
    args = parser.parse_args()

    if args.plot_from_csv.lower() != "false":
        plot_from_csvs(args.csv_dir, args.out_dir)
        return

    ensure_dir(args.out_dir)
    umap_model = maybe_umap(args.umap.lower() != "false") if args.plot_mode != "3d" else None
    interactive3d = args.interactive3d.lower() != "false"
    highlight_interdisciplinary = args.highlight_interdisciplinary.lower() != "false"

    labels = list_labels(args.emb_dir)
    centroids = {}
    counts = {}
    summary_rows = []
    time_rows = []
    influence_rows = []
    entropy_rows = []
    time_dirs = {}
    influence_dirs = {}
    entropy_dirs = {}

    for label in labels:
        x_path = os.path.join(args.emb_dir, label, "X.npy")
        meta_path = os.path.join(args.emb_dir, label, "meta.jsonl")
        if not os.path.exists(x_path) or not os.path.exists(meta_path):
            continue
        x = np.load(x_path, mmap_mode="r")
        meta = read_meta(meta_path)
        n = min(x.shape[0], len(meta))
        x = x[:n]
        x = x.astype(np.float64, copy=False)
        meta = meta[:n]
        works_index = read_works_index(os.path.join(args.data_dir, label, "works.jsonl"))
        has_abs = sum(1 for m in meta if m.get("has_abstract"))
        missing_rate = 1.0 - (has_abs / n if n else 0.0)
        k95 = compute_k95(x, args.pca_components)
        summary_rows.append([label, n, k95, f"{missing_rate:.4f}"])
        centroids[label] = np.mean(x, axis=0)
        counts[label] = n

        years = []
        influence = []
        entropy = []
        for m in meta:
            rec = works_index.get(m.get("openalex_id"), {})
            year = rec.get("publication_year")
            cited = rec.get("cited_by_count")
            concepts = rec.get("concepts") or []
            years.append(float(year) if year is not None else float("nan"))
            influence.append(float(np.log((cited or 0) + 1)))
            entropy.append(concepts_entropy(concepts))
        years_arr = np.array(years, dtype=np.float64)
        infl_arr = np.array(influence, dtype=np.float64)
        ent_arr = np.array(entropy, dtype=np.float64)

        for name, arr, store, rows in [
            ("time", years_arr, time_dirs, time_rows),
            ("influence", infl_arr, influence_dirs, influence_rows),
            ("entropy", ent_arr, entropy_dirs, entropy_rows),
        ]:
            mask = ~np.isnan(arr)
            if mask.sum() >= 10:
                coef, corr = compute_direction(x[mask], arr[mask])
                store[label] = coef
                rows.append([label, int(mask.sum()), f"{corr:.4f}"])
            else:
                rows.append([label, int(mask.sum()), "nan"])

    save_csv(
        os.path.join(args.out_dir, "summary_k95.csv"),
        ["label", "n", "k95", "missing_abstract_rate"],
        summary_rows,
    )

    save_csv(
        os.path.join(args.out_dir, "time_direction.csv"),
        ["label", "n_valid", "corr"],
        time_rows,
    )
    save_csv(
        os.path.join(args.out_dir, "influence_direction.csv"),
        ["label", "n_valid", "corr"],
        influence_rows,
    )
    save_csv(
        os.path.join(args.out_dir, "entropy_direction.csv"),
        ["label", "n_valid", "corr"],
        entropy_rows,
    )

    centroid_labels = sorted(centroids.keys())
    centroid_matrix = np.vstack([centroids[l] for l in centroid_labels])
    np.save(os.path.join(args.out_dir, "centroids.npy"), centroid_matrix)
    save_csv(
        os.path.join(args.out_dir, "centroids.csv"),
        ["label", "index"],
        [[lab, i] for i, lab in enumerate(centroid_labels)],
    )

    def theme_labels(prefix: str) -> List[str]:
        return [l for l in centroid_labels if l.startswith(prefix)]

    med_labels = theme_labels("med_")
    cs_labels = theme_labels("cs_")

    def within_theme(name: str, labs: List[str]) -> None:
        if len(labs) < 2:
            return
        c = np.vstack([centroids[l] for l in labs])
        if args.plot_mode in ("2d", "both"):
            pca = PCA(n_components=2, svd_solver="full")
            c_pca = pca.fit_transform(c.astype(np.float64, copy=False))
            scatter_centroids(
                c_pca,
                labs,
                f"{name} centroids (PCA)",
                os.path.join(args.out_dir, f"within_{name}_centroids_pca.png"),
            )
        if c.shape[0] >= 6 and c.shape[1] >= 6 and args.plot_mode in ("3d", "both"):
            pca6 = PCA(n_components=6, svd_solver="full")
            c6 = pca6.fit_transform(c.astype(np.float64, copy=False))
            scatter_centroids_3d(
                c6[:, 0:3],
                labs,
                f"{name} centroids (PCA 1-3)",
                os.path.join(args.out_dir, f"within_{name}_centroids_pca3d_1_3.png"),
            )
            if interactive3d:
                scatter_centroids_3d_html(
                    c6[:, 0:3],
                    labs,
                    f"{name} centroids (PCA 1-3)",
                    os.path.join(args.out_dir, f"within_{name}_centroids_pca3d_1_3.html"),
                )
            scatter_centroids_3d(
                c6[:, 3:6],
                labs,
                f"{name} centroids (PCA 4-6)",
                os.path.join(args.out_dir, f"within_{name}_centroids_pca3d_4_6.png"),
            )
            if interactive3d:
                scatter_centroids_3d_html(
                    c6[:, 3:6],
                    labs,
                    f"{name} centroids (PCA 4-6)",
                    os.path.join(args.out_dir, f"within_{name}_centroids_pca3d_4_6.html"),
                )
        if umap_model and args.plot_mode in ("2d", "both"):
            c_umap = umap_model.fit_transform(c)
            scatter_centroids(
                c_umap,
                labs,
                f"{name} centroids (UMAP)",
                os.path.join(args.out_dir, f"within_{name}_centroids_umap.png"),
            )
        dist = cosine_distances(c)
        save_csv(
            os.path.join(args.out_dir, f"within_{name}_centroid_distance.csv"),
            ["label"] + labs,
            [[lab] + list(map(float, dist[i])) for i, lab in enumerate(labs)],
        )
        if args.plot_mode in ("2d", "both"):
            plot_heatmap(
                dist,
                labs,
                f"{name} centroid distance",
                os.path.join(args.out_dir, f"within_{name}_centroid_distance.png"),
            )

        for metric, store in [
            ("time", time_dirs),
            ("influence", influence_dirs),
            ("entropy", entropy_dirs),
        ]:
            dirs = [store.get(l) for l in labs if l in store]
            labels_ok = [l for l in labs if l in store]
            if len(dirs) >= 2:
                mat = cosine_distances(np.vstack(dirs))
                save_csv(
                    os.path.join(args.out_dir, f"within_{name}_{metric}_direction_cosine.csv"),
                    ["label"] + labels_ok,
                    [[lab] + list(map(float, mat[i])) for i, lab in enumerate(labels_ok)],
                )
                if args.plot_mode in ("2d", "both"):
                    plot_heatmap(
                        mat,
                        labels_ok,
                        f"{name} {metric} direction cosine",
                        os.path.join(args.out_dir, f"within_{name}_{metric}_direction_cosine.png"),
                    )

        points = []
        point_labels = []
        point_years = []
        point_influence = []
        point_entropy = []
        for lab in labs:
            x = np.load(os.path.join(args.emb_dir, lab, "X.npy"), mmap_mode="r")
            meta = read_meta(os.path.join(args.emb_dir, lab, "meta.jsonl"))
            works_index = read_works_index(os.path.join(args.data_dir, lab, "works.jsonl"))
            n = min(x.shape[0], len(meta))
            idx = sample_indices(n, args.sample_points_per_label, args.seed)
            pts = x[idx]
            years = []
            influence = []
            entropy = []
            for i in idx:
                openalex_id = meta[i].get("openalex_id")
                rec = works_index.get(openalex_id, {})
                year = rec.get("publication_year")
                cited = rec.get("cited_by_count")
                concepts = rec.get("concepts") or []
                years.append(float(year) if year is not None else float("nan"))
                influence.append(float(np.log((cited or 0) + 1)))
                entropy.append(concepts_entropy(concepts))
            points.append(pts)
            point_labels += [lab] * pts.shape[0]
            point_years += years
            point_influence += influence
            point_entropy += entropy
        all_points = np.vstack(points)
        point_years_arr = np.array(point_years, dtype=np.float64)
        point_influence_arr = np.array(point_influence, dtype=np.float64)
        point_entropy_arr = np.array(point_entropy, dtype=np.float64)
        if args.plot_mode in ("2d", "both"):
            pca_points = PCA(n_components=2, svd_solver="full").fit_transform(
                all_points.astype(np.float64, copy=False)
            )
            scatter_points(
                pca_points,
                point_labels,
                f"{name} points (PCA)",
                os.path.join(args.out_dir, f"within_{name}_points_pca.png"),
            )
            if np.isfinite(point_years_arr).any():
                scatter_points_color(
                    pca_points,
                    point_years_arr,
                    f"{name} points (PCA, colored by year)",
                    os.path.join(args.out_dir, f"within_{name}_points_pca_time.png"),
                    "year",
                )
            if np.isfinite(point_influence_arr).any():
                scatter_points_color(
                    pca_points,
                    point_influence_arr,
                    f"{name} points (PCA, influence)",
                    os.path.join(args.out_dir, f"within_{name}_points_pca_influence.png"),
                    "log(cited_by_count+1)",
                )
        if all_points.shape[0] >= 6 and all_points.shape[1] >= 6 and args.plot_mode in ("3d", "both"):
            pca6 = PCA(n_components=6, svd_solver="full").fit_transform(
                all_points.astype(np.float64, copy=False)
            )
            scatter_points_3d(
                pca6[:, 0:3],
                point_labels,
                f"{name} points (PCA 1-3)",
                os.path.join(args.out_dir, f"within_{name}_points_pca3d_1_3.png"),
            )
            if np.isfinite(point_years_arr).any():
                scatter_points_3d_color(
                    pca6[:, 0:3],
                    point_years_arr,
                    f"{name} points (PCA 1-3, year)",
                    os.path.join(args.out_dir, f"within_{name}_points_pca3d_1_3_time.png"),
                    "year",
                )
                if interactive3d:
                    scatter_points_3d_html_color(
                        pca6[:, 0:3],
                        point_years_arr,
                        f"{name} points (PCA 1-3, year)",
                        os.path.join(args.out_dir, f"within_{name}_points_pca3d_1_3_time.html"),
                        "year",
                        highlight_mask=None,
                    )
            if np.isfinite(point_influence_arr).any():
                scatter_points_3d_color(
                    pca6[:, 0:3],
                    point_influence_arr,
                    f"{name} points (PCA 1-3, influence)",
                    os.path.join(args.out_dir, f"within_{name}_points_pca3d_1_3_influence.png"),
                    "log(cited_by_count+1)",
                )
                if interactive3d:
                    scatter_points_3d_html_color(
                        pca6[:, 0:3],
                        point_influence_arr,
                        f"{name} points (PCA 1-3, influence)",
                        os.path.join(args.out_dir, f"within_{name}_points_pca3d_1_3_influence.html"),
                        "log(cited_by_count+1)",
                        highlight_mask=None,
                    )
            if interactive3d:
                scatter_points_3d_html(
                    pca6[:, 0:3],
                    point_labels,
                    f"{name} points (PCA 1-3)",
                    os.path.join(args.out_dir, f"within_{name}_points_pca3d_1_3.html"),
                )
            scatter_points_3d(
                pca6[:, 3:6],
                point_labels,
                f"{name} points (PCA 4-6)",
                os.path.join(args.out_dir, f"within_{name}_points_pca3d_4_6.png"),
            )
            if interactive3d:
                scatter_points_3d_html(
                    pca6[:, 3:6],
                    point_labels,
                    f"{name} points (PCA 4-6)",
                    os.path.join(args.out_dir, f"within_{name}_points_pca3d_4_6.html"),
                )
        if umap_model and args.plot_mode in ("2d", "both"):
            umap_points = umap_model.fit_transform(all_points)
            scatter_points(
                umap_points,
                point_labels,
                f"{name} points (UMAP)",
                os.path.join(args.out_dir, f"within_{name}_points_umap.png"),
            )

    within_theme("medicine", med_labels)
    within_theme("cs", cs_labels)

    # cross-theme point cloud
    if med_labels and cs_labels:
        points = []
        point_labels = []
        point_years = []
        point_influence = []
        point_entropy = []
        for lab in med_labels:
            x = np.load(os.path.join(args.emb_dir, lab, "X.npy"), mmap_mode="r")
            meta = read_meta(os.path.join(args.emb_dir, lab, "meta.jsonl"))
            works_index = read_works_index(os.path.join(args.data_dir, lab, "works.jsonl"))
            n = min(x.shape[0], len(meta))
            idx = sample_indices(n, args.sample_points_per_label, args.seed)
            pts = x[idx]
            years = []
            influence = []
            entropy = []
            for i in idx:
                openalex_id = meta[i].get("openalex_id")
                rec = works_index.get(openalex_id, {})
                year = rec.get("publication_year")
                cited = rec.get("cited_by_count")
                concepts = rec.get("concepts") or []
                years.append(float(year) if year is not None else float("nan"))
                influence.append(float(np.log((cited or 0) + 1)))
                entropy.append(concepts_entropy(concepts))
            points.append(pts)
            point_labels += ["medicine"] * pts.shape[0]
            point_years += years
            point_influence += influence
            point_entropy += entropy
        for lab in cs_labels:
            x = np.load(os.path.join(args.emb_dir, lab, "X.npy"), mmap_mode="r")
            meta = read_meta(os.path.join(args.emb_dir, lab, "meta.jsonl"))
            works_index = read_works_index(os.path.join(args.data_dir, lab, "works.jsonl"))
            n = min(x.shape[0], len(meta))
            idx = sample_indices(n, args.sample_points_per_label, args.seed)
            pts = x[idx]
            years = []
            influence = []
            entropy = []
            for i in idx:
                openalex_id = meta[i].get("openalex_id")
                rec = works_index.get(openalex_id, {})
                year = rec.get("publication_year")
                cited = rec.get("cited_by_count")
                concepts = rec.get("concepts") or []
                years.append(float(year) if year is not None else float("nan"))
                influence.append(float(np.log((cited or 0) + 1)))
                entropy.append(concepts_entropy(concepts))
            points.append(pts)
            point_labels += ["cs"] * pts.shape[0]
            point_years += years
            point_influence += influence
            point_entropy += entropy
        all_points = np.vstack(points)
        point_years_arr = np.array(point_years, dtype=np.float64)
        point_influence_arr = np.array(point_influence, dtype=np.float64)
        point_entropy_arr = np.array(point_entropy, dtype=np.float64)
        highlight_mask = None
        if highlight_interdisciplinary:
            with np.errstate(all="ignore"):
                entropy_thresh = (
                    np.nanpercentile(point_entropy_arr, 80)
                    if np.isfinite(point_entropy_arr).any()
                    else np.nan
                )
            highlight_mask = np.isfinite(point_entropy_arr) & (point_entropy_arr >= entropy_thresh)
        if args.plot_mode in ("2d", "both"):
            pca_points = PCA(n_components=2, svd_solver="full").fit_transform(
                all_points.astype(np.float64, copy=False)
            )
            scatter_points(
                pca_points,
                point_labels,
                "Cross-theme points (PCA)",
                os.path.join(args.out_dir, "cross_theme_points_pca.png"),
            )
            if np.isfinite(point_years_arr).any():
                scatter_points_color(
                    pca_points,
                    point_years_arr,
                    "Cross-theme points (PCA, year)",
                    os.path.join(args.out_dir, "cross_theme_points_pca_time.png"),
                    "year",
                    highlight_mask,
                )
            if np.isfinite(point_influence_arr).any():
                scatter_points_color(
                    pca_points,
                    point_influence_arr,
                    "Cross-theme points (PCA, influence)",
                    os.path.join(args.out_dir, "cross_theme_points_pca_influence.png"),
                    "log(cited_by_count+1)",
                    highlight_mask,
                )
        if all_points.shape[0] >= 6 and all_points.shape[1] >= 6 and args.plot_mode in ("3d", "both"):
            pca6 = PCA(n_components=6, svd_solver="full").fit_transform(
                all_points.astype(np.float64, copy=False)
            )
            scatter_points_3d(
                pca6[:, 0:3],
                point_labels,
                "Cross-theme points (PCA 1-3)",
                os.path.join(args.out_dir, "cross_theme_points_pca3d_1_3.png"),
            )
            if np.isfinite(point_years_arr).any():
                scatter_points_3d_color(
                    pca6[:, 0:3],
                    point_years_arr,
                    "Cross-theme points (PCA 1-3, year)",
                    os.path.join(args.out_dir, "cross_theme_points_pca3d_1_3_time.png"),
                    "year",
                    highlight_mask,
                )
                if interactive3d:
                    scatter_points_3d_html_color(
                        pca6[:, 0:3],
                        point_years_arr,
                        "Cross-theme points (PCA 1-3, year)",
                        os.path.join(args.out_dir, "cross_theme_points_pca3d_1_3_time.html"),
                        "year",
                        highlight_mask if highlight_interdisciplinary else None,
                    )
            if np.isfinite(point_influence_arr).any():
                scatter_points_3d_color(
                    pca6[:, 0:3],
                    point_influence_arr,
                    "Cross-theme points (PCA 1-3, influence)",
                    os.path.join(args.out_dir, "cross_theme_points_pca3d_1_3_influence.png"),
                    "log(cited_by_count+1)",
                    highlight_mask,
                )
                if interactive3d:
                    scatter_points_3d_html_color(
                        pca6[:, 0:3],
                        point_influence_arr,
                        "Cross-theme points (PCA 1-3, influence)",
                        os.path.join(args.out_dir, "cross_theme_points_pca3d_1_3_influence.html"),
                        "log(cited_by_count+1)",
                        highlight_mask if highlight_interdisciplinary else None,
                    )
            if interactive3d:
                scatter_points_3d_html(
                    pca6[:, 0:3],
                    point_labels,
                    "Cross-theme points (PCA 1-3)",
                    os.path.join(args.out_dir, "cross_theme_points_pca3d_1_3.html"),
                )
            scatter_points_3d(
                pca6[:, 3:6],
                point_labels,
                "Cross-theme points (PCA 4-6)",
                os.path.join(args.out_dir, "cross_theme_points_pca3d_4_6.png"),
            )
            if interactive3d:
                scatter_points_3d_html(
                    pca6[:, 3:6],
                    point_labels,
                    "Cross-theme points (PCA 4-6)",
                    os.path.join(args.out_dir, "cross_theme_points_pca3d_4_6.html"),
                )
        if umap_model and args.plot_mode in ("2d", "both"):
            umap_points = umap_model.fit_transform(all_points)
            scatter_points(
                umap_points,
                point_labels,
                "Cross-theme points (UMAP)",
                os.path.join(args.out_dir, "cross_theme_points_umap.png"),
            )

    # theme centroids and distance
    def theme_centroid(labs: List[str]) -> np.ndarray:
        total = sum(counts[l] for l in labs)
        if total == 0:
            return np.zeros_like(next(iter(centroids.values())))
        return sum(centroids[l] * counts[l] for l in labs) / total

    if med_labels and cs_labels:
        med_cent = theme_centroid(med_labels)
        cs_cent = theme_centroid(cs_labels)
        dist = cosine_distances([med_cent], [cs_cent])[0, 0]
        with open(os.path.join(args.out_dir, "cross_theme_centroid_distance.txt"), "w") as f:
            f.write(f"cosine_distance: {dist:.6f}\n")

        bridge_rows = []
        for lab in centroid_labels:
            d_med = cosine_distances([centroids[lab]], [med_cent])[0, 0]
            d_cs = cosine_distances([centroids[lab]], [cs_cent])[0, 0]
            bridge_rows.append([lab, float(d_med), float(d_cs), float(d_med + d_cs)])
        bridge_rows.sort(key=lambda r: r[3])
        save_csv(
            os.path.join(args.out_dir, "bridge_candidates.csv"),
            ["label", "dist_to_med", "dist_to_cs", "sum_distance"],
            bridge_rows,
        )


if __name__ == "__main__":
    main()
