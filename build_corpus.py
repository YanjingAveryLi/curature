#!/usr/bin/env python3
import argparse
import json
import os
import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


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


def infer_discipline(label: str, level: str) -> str:
    if level == "label":
        return label
    if label.startswith("med_"):
        return "medicine"
    if label.startswith("cs_"):
        return "cs"
    return "other"


def parse_year_bins(spec: str) -> List[Tuple[int, int]]:
    bins = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" not in part:
            raise ValueError("year_bins 必须形如 2010-2014,2015-2019")
        start, end = part.split("-", 1)
        bins.append((int(start.strip()), int(end.strip())))
    return bins


def assign_year_group(year: Optional[int], bins: List[Tuple[int, int]]) -> str:
    if year is None:
        return "unknown"
    if not bins:
        return str(year)
    for start, end in bins:
        if start <= year <= end:
            return f"{start}-{end}"
    return "other"


def parse_quantiles(spec: str) -> List[float]:
    vals = [float(x.strip()) for x in spec.split(",") if x.strip()]
    if not vals or vals[0] != 0.0 or vals[-1] != 1.0:
        raise ValueError("impact_quantiles 必须以 0 开头、以 1 结尾")
    return vals


def build_impact_bins(values: List[float], quantiles: List[float]) -> List[float]:
    if not values:
        return []
    return [float(np.quantile(values, q)) for q in quantiles]  # type: ignore[name-defined]


def assign_impact_group(value: Optional[float], bins: List[float]) -> str:
    if value is None or not bins:
        return "unknown"
    for i in range(len(bins) - 1):
        lo = bins[i]
        hi = bins[i + 1]
        if lo <= value <= hi:
            return f"q{i:02d}"
    return "other"


def collect_candidates(
    data_dir: str,
    max_per_label: int,
    seed: int,
    mode: str,
    truncate_chars: int,
) -> List[Dict[str, Any]]:
    labels = load_label_dirs(data_dir)
    rows: List[Dict[str, Any]] = []
    for label in labels:
        works_path = os.path.join(data_dir, label, "works.jsonl")
        if not os.path.exists(works_path):
            continue
        records = load_works(works_path)
        sampled = sample_records(records, max_per_label, seed)
        for rec in sampled:
            text = build_text(rec.get("title") or "", rec.get("abstract"), mode, truncate_chars)
            if not text.strip():
                continue
            rows.append(
                {
                    "id": rec.get("openalex_id"),
                    "text": text,
                    "label": label,
                    "year": rec.get("publication_year"),
                    "title": rec.get("title"),
                    "impact": rec.get("cited_by_count"),
                }
            )
    return rows


def write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def sample_by_group(
    rows: List[Dict[str, Any]],
    group_key: str,
    per_group: int,
    max_total: int,
    seed: int,
) -> List[Dict[str, Any]]:
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        key = row.get(group_key, "unknown")
        groups.setdefault(key, []).append(row)
    rng = random.Random(seed)
    sampled: List[Dict[str, Any]] = []
    for key, items in sorted(groups.items()):
        if per_group <= 0:
            take = items
        else:
            take_n = min(per_group, len(items))
            idx = rng.sample(range(len(items)), take_n)
            take = [items[i] for i in idx]
        sampled.extend(take)
    if max_total > 0 and len(sampled) > max_total:
        idx = rng.sample(range(len(sampled)), max_total)
        sampled = [sampled[i] for i in idx]
    return sampled


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a fixed corpus for API embeddings")
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--out_path", default="corpus.jsonl")
    parser.add_argument("--out_prefix", default="corpus")
    parser.add_argument("--modes", type=str, default="")
    parser.add_argument("--max_per_label", type=int, default=60)
    parser.add_argument("--max_total", type=int, default=1000)
    parser.add_argument("--per_group", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=["title_only", "title_abstract"], default="title_only")
    parser.add_argument("--truncate_chars", type=int, default=2500)
    parser.add_argument("--discipline_level", choices=["field", "label"], default="field")
    parser.add_argument("--year_bins", type=str, default="")
    parser.add_argument("--impact_quantiles", type=str, default="0,0.5,0.8,0.95,1.0")
    args = parser.parse_args()

    candidates = collect_candidates(
        args.data_dir,
        args.max_per_label,
        args.seed,
        args.mode,
        args.truncate_chars,
    )
    if not candidates:
        raise RuntimeError("语料为空")

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    if not modes:
        rows = candidates
        if args.max_total > 0 and len(rows) > args.max_total:
            rng = random.Random(args.seed)
            idx = rng.sample(range(len(rows)), args.max_total)
            rows = [rows[i] for i in idx]
        write_jsonl(args.out_path, rows)
        print(f"[done] corpus size={len(rows)} -> {args.out_path}")
        return

    year_bins = parse_year_bins(args.year_bins) if args.year_bins else []
    impact_quantiles = parse_quantiles(args.impact_quantiles)
    impact_vals = [r.get("impact") for r in candidates if isinstance(r.get("impact"), (int, float))]
    impact_bins = build_impact_bins(impact_vals, impact_quantiles) if impact_vals else []

    for row in candidates:
        row["discipline_group"] = infer_discipline(row["label"], args.discipline_level)
        row["year_group"] = assign_year_group(row.get("year"), year_bins)
        row["impact_group"] = assign_impact_group(row.get("impact"), impact_bins)

    for mode in modes:
        if mode == "discipline":
            rows = sample_by_group(
                candidates, "discipline_group", args.per_group, args.max_total, args.seed
            )
            out_path = f"{args.out_prefix}_discipline.jsonl"
        elif mode == "year":
            rows = sample_by_group(
                candidates, "year_group", args.per_group, args.max_total, args.seed
            )
            out_path = f"{args.out_prefix}_year.jsonl"
        elif mode == "impact":
            rows = sample_by_group(
                candidates, "impact_group", args.per_group, args.max_total, args.seed
            )
            out_path = f"{args.out_prefix}_impact.jsonl"
        else:
            raise ValueError("modes 只支持 discipline,year,impact")
        write_jsonl(out_path, rows)
        print(f"[done] {mode} corpus size={len(rows)} -> {out_path}")


if __name__ == "__main__":
    main()
