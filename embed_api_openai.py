#!/usr/bin/env python3
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Tuple

import numpy as np
from tqdm import tqdm


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def load_corpus(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def batched_indices(n: int, batch_size: int) -> List[List[int]]:
    return [list(range(i, min(n, i + batch_size))) for i in range(0, n, batch_size)]


def corpus_name_from_path(path: str) -> str:
    base = os.path.basename(path)
    name, _ = os.path.splitext(base)
    return name or "corpus"


def get_client() -> Any:
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    key = os.getenv("AZURE_OPENAI_KEY")
    if endpoint or key:
        try:
            from openai import AzureOpenAI
        except Exception as exc:  # pragma: no cover - env dependent
            raise RuntimeError(
                "检测到 Azure 环境变量，但缺少 openai 依赖。"
                "请安装 openai。"
            ) from exc
        if not endpoint or not key:
            raise RuntimeError("请同时设置 AZURE_OPENAI_ENDPOINT 和 AZURE_OPENAI_KEY")
        api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
        try:
            return AzureOpenAI(
                api_version=api_version,
                azure_endpoint=endpoint,
                api_key=key,
            )
        except TypeError:
            try:
                return AzureOpenAI(
                    api_version=api_version,
                    base_url=endpoint,
                    api_key=key,
                )
            except TypeError as exc:
                raise RuntimeError(
                    "AzureOpenAI 初始化失败：当前 openai 版本不支持 azure_endpoint/base_url。"
                    "请升级 openai 版本。"
                ) from exc

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("未配置 Azure，且缺少 OPENAI_API_KEY")
    try:
        from openai import OpenAI
    except Exception as exc:  # pragma: no cover - env dependent
        raise RuntimeError("缺少 openai 依赖，请安装 openai") from exc
    base_url = os.getenv("OPENAI_BASE_URL")
    if base_url:
        return OpenAI(api_key=api_key, base_url=base_url)
    return OpenAI(api_key=api_key)


def fetch_batch(
    client: Any,
    model: str,
    texts: List[str],
    retries: int,
    backoff: float,
) -> List[List[float]]:
    last_exc: Exception = RuntimeError("unknown")
    for attempt in range(retries + 1):
        try:
            resp = client.embeddings.create(input=texts, model=model)
            return [item.embedding for item in resp.data]
        except Exception as exc:
            last_exc = exc
            time.sleep(backoff * (2**attempt))
    raise RuntimeError(f"embedding 请求失败: {last_exc}")


def write_ids(path: str, rows: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps({"id": row.get("id")}, ensure_ascii=False) + "\n")


def log_line(path: str, row: List[Any]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write("\t".join(str(x) for x in row) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenAI (Azure) embedding collector")
    parser.add_argument("--corpus", default="corpus.jsonl")
    parser.add_argument("--corpora", type=str, default="")
    parser.add_argument("--out_root", default="embeddings")
    parser.add_argument("--model", default="text-embedding-3-large")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_workers", type=int, default=8)
    parser.add_argument("--max_n", type=int, default=0)
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--backoff", type=float, default=1.0)
    parser.add_argument("--write_ids", type=str, default="true")
    args = parser.parse_args()

    ensure_dir(args.out_root)
    ensure_dir("logs")

    corpora = [c.strip() for c in args.corpora.split(",") if c.strip()]
    if not corpora:
        corpora = [args.corpus]

    client = get_client()

    for corpus_path in corpora:
        rows = load_corpus(corpus_path)
        if args.max_n and args.max_n > 0:
            rows = rows[: args.max_n]
        if not rows:
            raise RuntimeError("语料为空")

        corpus_name = corpus_name_from_path(corpus_path)
        out_dir = os.path.join(args.out_root, corpus_name)
        ensure_dir(out_dir)

        ids_path = os.path.join(out_dir, "ids.jsonl")
        if args.write_ids.lower() != "false":
            write_ids(ids_path, rows)

        n = len(rows)
        idx_batches = batched_indices(n, args.batch_size)

        log_path = os.path.join("logs", f"api_openai_embed_{corpus_name}.log")
        err_path = os.path.join("logs", f"api_openai_embed_{corpus_name}_errors.log")
        with open(log_path, "w", encoding="utf-8") as f:
            f.write("timestamp\tbatch_idx\tbatch_size\telapsed_s\terror\n")
        with open(err_path, "w", encoding="utf-8") as f:
            f.write("batch_idx\terror\n")

        first_batch = idx_batches[0]
        first_texts = [rows[i]["text"] for i in first_batch]
        first_embs = fetch_batch(client, args.model, first_texts, args.retries, args.backoff)
        dim = len(first_embs[0])
        emb_path = os.path.join(out_dir, "emb_openai.npy")
        emb = np.lib.format.open_memmap(
            emb_path, mode="w+", dtype="float32", shape=(n, dim)
        )
        emb[first_batch] = np.asarray(first_embs, dtype="float32")
        emb.flush()

        def _job(batch_idx: int, batch: List[int]) -> Tuple[int, List[List[float]], float]:
            start = time.time()
            texts = [rows[i]["text"] for i in batch]
            embs = fetch_batch(client, args.model, texts, args.retries, args.backoff)
            return batch_idx, embs, time.time() - start

        with ThreadPoolExecutor(max_workers=args.max_workers) as ex:
            futures = []
            future_to_idx: Dict[Any, int] = {}
            for batch_idx, batch in enumerate(idx_batches[1:], start=1):
                fut = ex.submit(_job, batch_idx, batch)
                futures.append(fut)
                future_to_idx[fut] = batch_idx
            for fut in tqdm(
                as_completed(futures),
                total=len(futures),
                desc=f"Fetching embeddings (OpenAI: {corpus_name})",
                ncols=100,
            ):
                try:
                    batch_idx, embs, elapsed = fut.result()
                    batch = idx_batches[batch_idx]
                    emb[batch] = np.asarray(embs, dtype="float32")
                    emb.flush()
                    log_line(
                        log_path,
                        [
                            time.strftime("%Y-%m-%d %H:%M:%S"),
                            batch_idx,
                            len(batch),
                            f"{elapsed:.2f}",
                            "",
                        ],
                    )
                except Exception as exc:
                    batch_idx = future_to_idx.get(fut, -1)
                    with open(err_path, "a", encoding="utf-8") as ef:
                        ef.write(f"{batch_idx}\t{type(exc).__name__}: {exc}\n")

        print(f"[done] {corpus_name} -> {emb_path} shape={emb.shape}")


if __name__ == "__main__":
    main()
