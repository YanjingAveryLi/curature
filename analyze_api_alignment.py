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
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import normalize
from tqdm import tqdm


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def corpus_name_from_path(path: str) -> str:
    base = os.path.basename(path)
    name, _ = os.path.splitext(base)
    return name or "corpus"


def sampled_distance_correlation(
    x: np.ndarray, y: np.ndarray, max_pairs: int, seed: int
) -> float:
    n = x.shape[0]
    if n < 2:
        return float("nan")
    x = normalize(x, norm="l2")
    y = normalize(y, norm="l2")
    total_pairs = n * (n - 1) // 2
    if max_pairs == 0:
        max_pairs = min(200000, total_pairs)
    max_pairs = min(max_pairs, total_pairs)
    rng = np.random.default_rng(seed)
    i = rng.integers(0, n, size=max_pairs)
    j = rng.integers(0, n, size=max_pairs)
    mask = i < j
    if not np.any(mask):
        return float("nan")
    i = i[mask]
    j = j[mask]
    vx = 1.0 - np.sum(x[i] * x[j], axis=1)
    vy = 1.0 - np.sum(y[i] * y[j], axis=1)
    if vx.size < 2:
        return float("nan")
    return float(np.corrcoef(vx, vy)[0, 1])


def fit_alignment(x_src: np.ndarray, x_tgt: np.ndarray, alpha: float) -> np.ndarray:
    model = Ridge(alpha=alpha, fit_intercept=False)
    model.fit(x_src, x_tgt)
    return model.coef_.T


def fit_procrustes(
    x_src: np.ndarray, x_tgt: np.ndarray, center: bool
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if center:
        mean_src = np.mean(x_src, axis=0)
        mean_tgt = np.mean(x_tgt, axis=0)
        a = x_src - mean_src
        b = x_tgt - mean_tgt
    else:
        mean_src = np.zeros(x_src.shape[1], dtype=x_src.dtype)
        mean_tgt = np.zeros(x_tgt.shape[1], dtype=x_tgt.dtype)
        a = x_src
        b = x_tgt
    m = a.T @ b
    u, _, vt = np.linalg.svd(m, full_matrices=False)
    q = u @ vt
    if np.linalg.det(q) < 0:
        u[:, -1] *= -1
        q = u @ vt
    return q, mean_src, mean_tgt


def apply_procrustes(
    x_src: np.ndarray, q: np.ndarray, mean_src: np.ndarray, mean_tgt: np.ndarray
) -> np.ndarray:
    return (x_src - mean_src) @ q + mean_tgt


def reduce_to_common_dim(
    x_openai_train: np.ndarray,
    x_gemini_train: np.ndarray,
    x_openai_test: np.ndarray,
    x_gemini_test: np.ndarray,
    k: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pca_o = PCA(n_components=k, random_state=0)
    pca_g = PCA(n_components=k, random_state=0)
    x_openai_train_red = pca_o.fit_transform(x_openai_train)
    x_gemini_train_red = pca_g.fit_transform(x_gemini_train)
    x_openai_test_red = pca_o.transform(x_openai_test)
    x_gemini_test_red = pca_g.transform(x_gemini_test)
    return x_openai_train_red, x_gemini_train_red, x_openai_test_red, x_gemini_test_red

def retrieval_recall(x_src: np.ndarray, x_tgt: np.ndarray, ks: List[int]) -> Dict[str, float]:
    x_src = normalize(x_src, norm="l2")
    x_tgt = normalize(x_tgt, norm="l2")
    sims = x_tgt @ x_src.T
    ranks = np.argsort(-sims, axis=1)
    recalls = {}
    for k in ks:
        hit = (ranks[:, :k] == np.arange(x_tgt.shape[0])[:, None]).any(axis=1)
        recalls[f"top{k}"] = float(np.mean(hit))
    return recalls


def project_and_plot(
    x_a: np.ndarray,
    x_b: np.ndarray,
    out_path: str,
    seed: int,
    use_umap: bool,
) -> str:
    method = "PCA"
    x = np.vstack([x_a, x_b])
    if use_umap:
        try:
            import umap  # type: ignore

            reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=seed)
            proj = reducer.fit_transform(x)
            method = "UMAP"
        except Exception:
            proj = PCA(n_components=2, random_state=seed).fit_transform(x)
    else:
        proj = PCA(n_components=2, random_state=seed).fit_transform(x)

    import matplotlib.pyplot as plt

    n = x_a.shape[0]
    plt.figure(figsize=(7, 5))
    plt.scatter(proj[:n, 0], proj[:n, 1], s=10, alpha=0.5, label="OpenAI")
    plt.scatter(proj[n:, 0], proj[n:, 1], s=10, alpha=0.5, label="Gemini")
    plt.legend()
    plt.title(f"API Embedding Alignment ({method})")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    return method


def load_ids(path: str) -> List[str]:
    ids = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            payload = json.loads(line)
            ids.append(str(payload.get("id")))
    return ids


def ids_check(model_dir: str, n_openai: int, n_gemini: int) -> Tuple[bool, str]:
    ids_path = os.path.join(model_dir, "ids.jsonl")
    ids_openai_path = os.path.join(model_dir, "ids_openai.jsonl")
    ids_gemini_path = os.path.join(model_dir, "ids_gemini.jsonl")

    if os.path.exists(ids_openai_path) or os.path.exists(ids_gemini_path):
        if not os.path.exists(ids_openai_path) or not os.path.exists(ids_gemini_path):
            return False, "ids_openai/ids_gemini 缺失"
        ids_o = load_ids(ids_openai_path)
        ids_g = load_ids(ids_gemini_path)
        if not ids_o or not ids_g:
            return False, "ids_openai/ids_gemini 为空"
        if len(ids_o) != n_openai or len(ids_g) != n_gemini:
            return False, "ids_openai/ids_gemini 行数与 embedding 不一致"
        if ids_o != ids_g:
            return False, "ids_openai 与 ids_gemini 不一致"
        return True, "ids_openai/ids_gemini 一致"

    if not os.path.exists(ids_path):
        return False, "ids.jsonl 缺失"
    ids = load_ids(ids_path)
    if not ids:
        return False, "ids.jsonl 为空"
    if len(ids) != n_openai or len(ids) != n_gemini:
        return False, "ids.jsonl 行数与 embedding 不一致"
    return True, "ids.jsonl 存在且长度一致"


def split_train_test(n: int, test_ratio: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_test = max(1, int(round(n * test_ratio)))
    n_test = min(n_test, n - 1) if n > 1 else 1
    test_idx = idx[:n_test]
    train_idx = idx[n_test:]
    return train_idx, test_idx


def compute_stats(x: np.ndarray) -> Dict[str, float]:
    norms = np.linalg.norm(x, axis=1)
    mean_vec = np.mean(x, axis=0)
    centered = x - mean_vec
    return {
        "mean_norm": float(np.mean(norms)),
        "mean_vec_norm": float(np.linalg.norm(mean_vec)),
        "centered_mean_norm": float(np.mean(np.linalg.norm(centered, axis=1))),
    }


def compare_models(cfg: Dict) -> Dict:
    start = time.time()
    ids_ok = True
    ids_note = ""
    try:
        x_openai = np.load(cfg["openai_path"], mmap_mode="r")
        x_gemini = np.load(cfg["gemini_path"], mmap_mode="r")
        n = min(x_openai.shape[0], x_gemini.shape[0])
        x_openai = np.asarray(x_openai[:n], dtype=np.float64)
        x_gemini = np.asarray(x_gemini[:n], dtype=np.float64)

        ids_ok, ids_note = ids_check(cfg["model_dir"], x_openai.shape[0], x_gemini.shape[0])
        if not ids_ok:
            raise RuntimeError(ids_note)

        train_idx, test_idx = split_train_test(n, cfg["test_ratio"], cfg["seed"])
        if train_idx.size < 2 or test_idx.size < 2:
            raise RuntimeError("样本不足，无法进行 train/test 评估")

        x_openai_train = x_openai[train_idx]
        x_gemini_train = x_gemini[train_idx]
        x_openai_test = x_openai[test_idx]
        x_gemini_test = x_gemini[test_idx]

        w = fit_alignment(x_openai_train, x_gemini_train, cfg["alpha"])
        x_openai_test_aligned = x_openai_test @ w

        dim_openai = x_openai_train.shape[1]
        dim_gemini = x_gemini_train.shape[1]
        k = min(dim_openai, dim_gemini)
        if cfg["procrustes_dim"] > 0:
            k = min(k, cfg["procrustes_dim"])
        if k < 1:
            raise RuntimeError("procrustes_dim 无效")
        if dim_openai != dim_gemini or k != dim_openai or k != dim_gemini:
            (
                x_openai_train_p,
                x_gemini_train_p,
                x_openai_test_p,
                x_gemini_test_p,
            ) = reduce_to_common_dim(
                x_openai_train, x_gemini_train, x_openai_test, x_gemini_test, k
            )
        else:
            x_openai_train_p = x_openai_train
            x_gemini_train_p = x_gemini_train
            x_openai_test_p = x_openai_test
            x_gemini_test_p = x_gemini_test

        q, mean_o, mean_g = fit_procrustes(
            x_openai_train_p, x_gemini_train_p, cfg["procrustes_center"]
        )
        x_openai_test_procrustes = apply_procrustes(
            x_openai_test_p, q, mean_o, mean_g
        )
        q_rev, mean_g_rev, mean_o_rev = fit_procrustes(
            x_gemini_train_p, x_openai_train_p, cfg["procrustes_center"]
        )
        x_gemini_test_procrustes = apply_procrustes(
            x_gemini_test_p, q_rev, mean_g_rev, mean_o_rev
        )

        corr_raw_test = sampled_distance_correlation(
            x_openai_test, x_gemini_test, cfg["max_pairs"], cfg["seed"]
        )
        corr_aligned_test = sampled_distance_correlation(
            x_openai_test_aligned, x_gemini_test, cfg["max_pairs"], cfg["seed"]
        )
        corr_procrustes_test = sampled_distance_correlation(
            x_openai_test_procrustes,
            x_gemini_test_p,
            cfg["max_pairs"],
            cfg["seed"],
        )
        mse_test = float(
            np.mean(np.sum((x_gemini_test - x_openai_test_aligned) ** 2, axis=1))
        )
        mse_procrustes_test = float(
            np.mean(np.sum((x_gemini_test_p - x_openai_test_procrustes) ** 2, axis=1))
        )

        raw_g2o = retrieval_recall(x_openai_test, x_gemini_test, [1, 5])
        raw_o2g = retrieval_recall(x_gemini_test, x_openai_test, [1, 5])
        aligned_o2g = retrieval_recall(x_gemini_test, x_openai_test_aligned, [1, 5])
        procrustes_o2g = retrieval_recall(
            x_gemini_test_p, x_openai_test_procrustes, [1, 5]
        )
        procrustes_g2o = retrieval_recall(
            x_openai_test_p, x_gemini_test_procrustes, [1, 5]
        )

        method = project_and_plot(
            x_openai_test,
            x_gemini_test,
            cfg["plot_path"],
            cfg["seed"],
            cfg["use_umap"],
        )

        if cfg["save_aligned_plot"]:
            project_and_plot(
                x_openai_test_aligned,
                x_gemini_test,
                cfg["plot_aligned_path"],
                cfg["seed"],
                cfg["use_umap"],
            )
            project_and_plot(
                x_openai_test_procrustes,
                x_gemini_test_p,
                cfg["plot_procrustes_path"],
                cfg["seed"],
                cfg["use_umap"],
            )

        stats_openai = compute_stats(x_openai_test)
        stats_gemini = compute_stats(x_gemini_test)

        return {
            "n": n,
            "n_train": int(train_idx.size),
            "n_test": int(test_idx.size),
            "ids_ok": ids_ok,
            "ids_note": ids_note,
            "corr_raw_test": corr_raw_test,
            "corr_aligned_test": corr_aligned_test,
            "corr_ridge_test": corr_aligned_test,
            "corr_procrustes_test": corr_procrustes_test,
            "mse_test": mse_test,
            "mse_ridge_test": mse_test,
            "mse_procrustes_test": mse_procrustes_test,
            "top1_raw_g2o": raw_g2o["top1"],
            "top5_raw_g2o": raw_g2o["top5"],
            "top1_raw_o2g": raw_o2g["top1"],
            "top5_raw_o2g": raw_o2g["top5"],
            "top1_aligned_o2g": aligned_o2g["top1"],
            "top5_aligned_o2g": aligned_o2g["top5"],
            "top1_ridge_aligned_o2g": aligned_o2g["top1"],
            "top5_ridge_aligned_o2g": aligned_o2g["top5"],
            "top1_procrustes_o2g": procrustes_o2g["top1"],
            "top5_procrustes_o2g": procrustes_o2g["top5"],
            "top1_procrustes_g2o": procrustes_g2o["top1"],
            "top5_procrustes_g2o": procrustes_g2o["top5"],
            "mean_norm_openai": stats_openai["mean_norm"],
            "mean_norm_gemini": stats_gemini["mean_norm"],
            "mean_vec_norm_openai": stats_openai["mean_vec_norm"],
            "mean_vec_norm_gemini": stats_gemini["mean_vec_norm"],
            "centered_mean_norm_openai": stats_openai["centered_mean_norm"],
            "centered_mean_norm_gemini": stats_gemini["centered_mean_norm"],
            "plot_method": method,
            "elapsed_s": time.time() - start,
            "error": None,
        }
    except Exception:
        return {
            "n": 0,
            "n_train": 0,
            "n_test": 0,
            "ids_ok": ids_ok,
            "ids_note": ids_note or "ids_check_failed",
            "corr_raw_test": float("nan"),
            "corr_aligned_test": float("nan"),
            "corr_ridge_test": float("nan"),
            "corr_procrustes_test": float("nan"),
            "mse_test": float("nan"),
            "mse_ridge_test": float("nan"),
            "mse_procrustes_test": float("nan"),
            "top1_raw_g2o": float("nan"),
            "top5_raw_g2o": float("nan"),
            "top1_raw_o2g": float("nan"),
            "top5_raw_o2g": float("nan"),
            "top1_aligned_o2g": float("nan"),
            "top5_aligned_o2g": float("nan"),
            "top1_ridge_aligned_o2g": float("nan"),
            "top5_ridge_aligned_o2g": float("nan"),
            "top1_procrustes_o2g": float("nan"),
            "top5_procrustes_o2g": float("nan"),
            "top1_procrustes_g2o": float("nan"),
            "top5_procrustes_g2o": float("nan"),
            "mean_norm_openai": float("nan"),
            "mean_norm_gemini": float("nan"),
            "mean_vec_norm_openai": float("nan"),
            "mean_vec_norm_gemini": float("nan"),
            "centered_mean_norm_openai": float("nan"),
            "centered_mean_norm_gemini": float("nan"),
            "plot_method": "",
            "elapsed_s": time.time() - start,
            "error": traceback.format_exc(),
        }


def save_csv(path: str, header: List[str], rows: List[List]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-API embedding alignment")
    parser.add_argument("--openai_path", default="embeddings/emb_openai.npy")
    parser.add_argument("--gemini_path", default="embeddings/emb_gemini.npy")
    parser.add_argument("--corpora", type=str, default="")
    parser.add_argument("--emb_root", default="embeddings")
    parser.add_argument("--out_dir", default="results")
    parser.add_argument("--plot_dir", default="plots")
    parser.add_argument("--log_dir", default="logs")
    parser.add_argument("--alpha", type=float, default=1e-3)
    parser.add_argument("--max_pairs", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use_umap", action="store_true")
    parser.add_argument("--test_ratio", type=float, default=0.2)
    parser.add_argument("--save_aligned_plot", action="store_true")
    parser.add_argument("--procrustes_dim", type=int, default=0)
    parser.add_argument("--procrustes_center", type=str, default="true")
    parser.add_argument("--max_workers", type=int, default=1)
    args = parser.parse_args()

    ensure_dir(args.out_dir)
    ensure_dir(args.plot_dir)
    ensure_dir(args.log_dir)

    corpora = [c.strip() for c in args.corpora.split(",") if c.strip()]
    tasks: List[Tuple[str, Dict]] = []
    if corpora:
        for corpus_path in corpora:
            name = corpus_name_from_path(corpus_path)
            model_dir = os.path.join(args.emb_root, name)
            openai_path = os.path.join(model_dir, "emb_openai.npy")
            gemini_path = os.path.join(model_dir, "emb_gemini.npy")
            plot_path = os.path.join(args.plot_dir, f"api_alignment_{name}.png")
            plot_aligned_path = os.path.join(
                args.plot_dir, f"api_alignment_{name}_aligned.png"
            )
            plot_procrustes_path = os.path.join(
                args.plot_dir, f"api_alignment_{name}_procrustes.png"
            )
            tasks.append(
                (
                    name,
                    {
                        "openai_path": openai_path,
                        "gemini_path": gemini_path,
                        "model_dir": model_dir,
                        "alpha": args.alpha,
                        "max_pairs": args.max_pairs,
                        "seed": args.seed,
                        "use_umap": args.use_umap,
                        "test_ratio": args.test_ratio,
                        "save_aligned_plot": args.save_aligned_plot,
                        "procrustes_dim": args.procrustes_dim,
                        "procrustes_center": args.procrustes_center.lower() != "false",
                        "plot_path": plot_path,
                        "plot_aligned_path": plot_aligned_path,
                        "plot_procrustes_path": plot_procrustes_path,
                    },
                )
            )
    else:
        name = "default"
        plot_path = os.path.join(args.plot_dir, "api_alignment.png")
        plot_aligned_path = os.path.join(args.plot_dir, "api_alignment_aligned.png")
        plot_procrustes_path = os.path.join(
            args.plot_dir, "api_alignment_procrustes.png"
        )
        tasks.append(
            (
                name,
                {
                    "openai_path": args.openai_path,
                    "gemini_path": args.gemini_path,
                    "model_dir": os.path.dirname(args.openai_path) or ".",
                    "alpha": args.alpha,
                    "max_pairs": args.max_pairs,
                    "seed": args.seed,
                    "use_umap": args.use_umap,
                    "test_ratio": args.test_ratio,
                    "save_aligned_plot": args.save_aligned_plot,
                    "procrustes_dim": args.procrustes_dim,
                    "procrustes_center": args.procrustes_center.lower() != "false",
                    "plot_path": plot_path,
                    "plot_aligned_path": plot_aligned_path,
                    "plot_procrustes_path": plot_procrustes_path,
                },
            )
        )

    results: List[Tuple[str, Dict]] = []
    with ProcessPoolExecutor(max_workers=args.max_workers) as ex:
        futures = {ex.submit(compare_models, cfg): name for name, cfg in tasks}
        for fut in tqdm(
            as_completed(futures),
            total=len(futures),
            desc="Comparing model spaces",
            ncols=100,
        ):
            name = futures[fut]
            res = fut.result()
            results.append((name, res))

            log_path = os.path.join(args.log_dir, f"api_alignment_{name}.log")
            if not os.path.exists(log_path):
                with open(log_path, "w", encoding="utf-8") as f:
                    f.write(
                        "timestamp\tn\tn_train\tn_test\tids_ok\tids_note\t"
                        "corr_raw_test\tcorr_aligned_test\tcorr_ridge_test\tcorr_procrustes_test\t"
                        "mse_test\tmse_ridge_test\tmse_procrustes_test\t"
                        "top1_raw_g2o\ttop5_raw_g2o\ttop1_raw_o2g\ttop5_raw_o2g\t"
                        "top1_aligned_o2g\ttop5_aligned_o2g\t"
                        "top1_ridge_aligned_o2g\ttop5_ridge_aligned_o2g\t"
                        "top1_procrustes_o2g\ttop5_procrustes_o2g\t"
                        "top1_procrustes_g2o\ttop5_procrustes_g2o\t"
                        "mean_norm_openai\tmean_norm_gemini\tmean_vec_norm_openai\tmean_vec_norm_gemini\t"
                        "centered_mean_norm_openai\tcentered_mean_norm_gemini\t"
                        "plot_method\telapsed_s\terror\n"
                    )
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(
                    f"{time.strftime('%Y-%m-%d %H:%M:%S')}\t"
                    f"{res['n']}\t{res['n_train']}\t{res['n_test']}\t"
                    f"{res['ids_ok']}\t{res['ids_note']}\t"
                    f"{res['corr_raw_test']}\t{res['corr_aligned_test']}\t{res['corr_ridge_test']}\t{res['corr_procrustes_test']}\t"
                    f"{res['mse_test']}\t{res['mse_ridge_test']}\t{res['mse_procrustes_test']}\t"
                    f"{res['top1_raw_g2o']}\t{res['top5_raw_g2o']}\t"
                    f"{res['top1_raw_o2g']}\t{res['top5_raw_o2g']}\t"
                    f"{res['top1_aligned_o2g']}\t{res['top5_aligned_o2g']}\t"
                    f"{res['top1_ridge_aligned_o2g']}\t{res['top5_ridge_aligned_o2g']}\t"
                    f"{res['top1_procrustes_o2g']}\t{res['top5_procrustes_o2g']}\t"
                    f"{res['top1_procrustes_g2o']}\t{res['top5_procrustes_g2o']}\t"
                    f"{res['mean_norm_openai']}\t{res['mean_norm_gemini']}\t"
                    f"{res['mean_vec_norm_openai']}\t{res['mean_vec_norm_gemini']}\t"
                    f"{res['centered_mean_norm_openai']}\t{res['centered_mean_norm_gemini']}\t"
                    f"{res['plot_method']}\t{res['elapsed_s']:.2f}\t{res['error']}\n"
                )

    for name, res in results:
        out_path = os.path.join(args.out_dir, f"api_alignment_{name}.csv")
        save_csv(
            out_path,
            [
                "n",
                "n_train",
                "n_test",
                "ids_ok",
                "ids_note",
                "corr_raw_test",
                "corr_aligned_test",
                "corr_ridge_test",
                "corr_procrustes_test",
                "mse_test",
                "mse_ridge_test",
                "mse_procrustes_test",
                "top1_raw_g2o",
                "top5_raw_g2o",
                "top1_raw_o2g",
                "top5_raw_o2g",
                "top1_aligned_o2g",
                "top5_aligned_o2g",
                "top1_ridge_aligned_o2g",
                "top5_ridge_aligned_o2g",
                "top1_procrustes_o2g",
                "top5_procrustes_o2g",
                "top1_procrustes_g2o",
                "top5_procrustes_g2o",
                "mean_norm_openai",
                "mean_norm_gemini",
                "mean_vec_norm_openai",
                "mean_vec_norm_gemini",
                "centered_mean_norm_openai",
                "centered_mean_norm_gemini",
                "plot_method",
                "elapsed_s",
                "error",
            ],
            [
                [
                    res["n"],
                    res["n_train"],
                    res["n_test"],
                    res["ids_ok"],
                    res["ids_note"],
                    res["corr_raw_test"],
                    res["corr_aligned_test"],
                    res["corr_ridge_test"],
                    res["corr_procrustes_test"],
                    res["mse_test"],
                    res["mse_ridge_test"],
                    res["mse_procrustes_test"],
                    res["top1_raw_g2o"],
                    res["top5_raw_g2o"],
                    res["top1_raw_o2g"],
                    res["top5_raw_o2g"],
                    res["top1_aligned_o2g"],
                    res["top5_aligned_o2g"],
                    res["top1_ridge_aligned_o2g"],
                    res["top5_ridge_aligned_o2g"],
                    res["top1_procrustes_o2g"],
                    res["top5_procrustes_o2g"],
                    res["top1_procrustes_g2o"],
                    res["top5_procrustes_g2o"],
                    res["mean_norm_openai"],
                    res["mean_norm_gemini"],
                    res["mean_vec_norm_openai"],
                    res["mean_vec_norm_gemini"],
                    res["centered_mean_norm_openai"],
                    res["centered_mean_norm_gemini"],
                    res["plot_method"],
                    res["elapsed_s"],
                    res["error"],
                ]
            ],
        )


if __name__ == "__main__":
    main()
