#!/usr/bin/env python3
import argparse
import json
import os
import random
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def load_label_dirs(data_dir: str) -> List[str]:
    return sorted(
        d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))
    )


def load_works(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def sample_records(records: List[Dict[str, Any]], max_n: int, seed: int) -> List[Dict[str, Any]]:
    if max_n <= 0 or max_n >= len(records):
        return records
    rng = random.Random(seed)
    idx = sorted(rng.sample(range(len(records)), max_n))
    return [records[i] for i in idx]


def build_text(title: str, abstract: Optional[str], mode: str, truncate_chars: int) -> str:
    title = (title or "").strip()
    abstract = (abstract or "").strip()
    if mode == "title_abstract" and abstract:
        text = f"{title}\n\n{abstract}"
    else:
        text = title
    return text[:truncate_chars]


def collect_texts(
    data_dir: str,
    max_per_label: int,
    seed: int,
    mode: str,
    truncate_chars: int,
    max_total: int,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    labels = load_label_dirs(data_dir)
    texts: List[str] = []
    meta: List[Dict[str, Any]] = []
    for label in labels:
        works_path = os.path.join(data_dir, label, "works.jsonl")
        if not os.path.exists(works_path):
            continue
        records = load_works(works_path)
        sampled = sample_records(records, max_per_label, seed)
        for rec in sampled:
            text = build_text(
                rec.get("title") or "",
                rec.get("abstract"),
                mode,
                truncate_chars,
            )
            if not text.strip():
                continue
            texts.append(text)
            meta.append(
                {
                    "label": label,
                    "openalex_id": rec.get("openalex_id"),
                    "year": rec.get("publication_year"),
                    "title": rec.get("title"),
                    "has_abstract": bool(rec.get("abstract")),
                }
            )
        if max_total > 0 and len(texts) >= max_total:
            texts = texts[:max_total]
            meta = meta[:max_total]
            break
    return texts, meta


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.unsqueeze(-1).type_as(x)
    denom = mask.sum(dim=1).clamp(min=1.0)
    return (x * mask).sum(dim=1) / denom


def save_jsonl(path: str, rows: Iterable[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def ensure_memmaps(
    out_dir: str, n_layers: int, n_samples: int, dim: int
) -> List[np.memmap]:
    memmaps = []
    for layer in range(n_layers):
        path = os.path.join(out_dir, f"layer{layer:02d}.npy")
        mem = np.lib.format.open_memmap(
            path, mode="w+", dtype="float32", shape=(n_samples, dim)
        )
        memmaps.append(mem)
    return memmaps


def resolve_models(model_arg: str, model_map_path: Optional[str]) -> Dict[str, str]:
    default_map = {
        "bert-base": "bert-base-uncased",
        "scibert": "allenai/scibert_scivocab_uncased",
        "specter2": "allenai/specter2_base",
    }
    models = default_map.copy()
    if model_map_path:
        with open(model_map_path, "r", encoding="utf-8") as f:
            models.update(json.load(f))
    if model_arg:
        custom = {}
        for item in model_arg.split(","):
            item = item.strip()
            if not item:
                continue
            if "=" in item:
                name, mid = item.split("=", 1)
                custom[name.strip()] = mid.strip()
            else:
                custom[item] = item
        models = custom
    return models


def log_line(path: str, row: List[Any]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write("\t".join(str(x) for x in row) + "\n")


def resolve_device(requested: str) -> str:
    device = requested.strip().lower()
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            print("[warn] CUDA 不可用，已切换到 CPU。")
            return "cpu"
    return device


def extract_model_layers(
    model_name: str,
    model_id: str,
    texts: List[str],
    meta: List[Dict[str, Any]],
    out_root: str,
    log_path: str,
    batch_size: int,
    max_length: int,
    device: str,
) -> None:
    out_dir = os.path.join(out_root, model_name)
    ensure_dir(out_dir)
    meta_path = os.path.join(out_dir, "meta.jsonl")
    save_jsonl(meta_path, meta)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id, output_hidden_states=True)
    model.to(device)
    model.eval()

    n_samples = len(texts)
    if n_samples == 0:
        return

    with torch.no_grad():
        sample_inputs = tokenizer(
            texts[:1],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        sample_inputs = {k: v.to(device) for k, v in sample_inputs.items()}
        outputs = model(**sample_inputs, output_hidden_states=True)
        hidden = outputs.hidden_states
        n_layers = len(hidden)
        dim = hidden[0].shape[-1]

    memmaps = ensure_memmaps(out_dir, n_layers, n_samples, dim)
    layer_bar = tqdm(total=n_layers, desc=f"Extracting layers ({model_name})", ncols=100)

    start = time.time()
    write_idx = 0
    batches = range(0, n_samples, batch_size)
    for i in tqdm(batches, desc=f"Encoding batches ({model_name})", ncols=100):
        batch_texts = texts[i : i + batch_size]
        batch_inputs = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        batch_inputs = {k: v.to(device) for k, v in batch_inputs.items()}
        outputs = model(**batch_inputs, output_hidden_states=True)
        hidden_states = outputs.hidden_states
        mask = batch_inputs.get("attention_mask")
        if mask is None:
            mask = torch.ones(hidden_states[0].shape[:2], device=device)
        for layer_idx, layer_tensor in enumerate(hidden_states):
            pooled = masked_mean(layer_tensor, mask)
            arr = pooled.detach().cpu().numpy().astype("float32", copy=False)
            memmaps[layer_idx][write_idx : write_idx + arr.shape[0]] = arr
        write_idx += len(batch_texts)

    for mem in memmaps:
        mem.flush()

    for layer_idx in range(n_layers):
        elapsed = time.time() - start
        log_line(
            log_path,
            [
                time.strftime("%Y-%m-%d %H:%M:%S"),
                model_name,
                layer_idx,
                n_samples,
                dim,
                f"{elapsed:.2f}",
                "",
            ],
        )
        layer_bar.update(1)
    layer_bar.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Transformer layer extraction")
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--out_root", default="emb")
    parser.add_argument("--models", type=str, default="")
    parser.add_argument("--model_map", type=str, default="")
    parser.add_argument("--max_per_label", type=int, default=2000)
    parser.add_argument("--max_total", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=["title_only", "title_abstract"], default="title_only")
    parser.add_argument("--truncate_chars", type=int, default=2500)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--log_dir", default="logs")
    args = parser.parse_args()

    ensure_dir(args.out_root)
    ensure_dir(args.log_dir)

    model_map_path = args.model_map if args.model_map else None
    models = resolve_models(args.models, model_map_path)

    texts, meta = collect_texts(
        args.data_dir,
        args.max_per_label,
        args.seed,
        args.mode,
        args.truncate_chars,
        args.max_total,
    )

    log_path = os.path.join(args.log_dir, "layer_extraction.log")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("timestamp\tmodel\tlayer\tn_samples\tdim\telapsed_s\terror\n")

    device = resolve_device(args.device)
    for name, model_id in models.items():
        try:
            extract_model_layers(
                name,
                model_id,
                texts,
                meta,
                args.out_root,
                log_path,
                args.batch_size,
                args.max_length,
                device,
            )
        except Exception as exc:
            log_line(
                log_path,
                [
                    time.strftime("%Y-%m-%d %H:%M:%S"),
                    name,
                    "NA",
                    len(texts),
                    "NA",
                    "0.0",
                    f"{type(exc).__name__}: {exc}",
                ],
            )


if __name__ == "__main__":
    main()
