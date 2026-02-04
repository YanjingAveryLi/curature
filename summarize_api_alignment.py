#!/usr/bin/env python3
import argparse
import csv
import glob
import os
from typing import List


def read_csv(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader)


def write_csv(path: str, header: List[str], rows: List[List[str]]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize API alignment results")
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--out_path", default="results/api_alignment_summary.csv")
    parser.add_argument("--pattern", default="api_alignment_corpus_*.csv")
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.results_dir, args.pattern)))
    if not files:
        raise RuntimeError("未找到匹配的结果文件")

    rows_out = []
    header = ["corpus"] + []
    for path in files:
        rows = read_csv(path)
        if not rows:
            continue
        row = rows[0]
        if not header or header == ["corpus"]:
            header = ["corpus"] + list(row.keys())
        corpus = os.path.splitext(os.path.basename(path))[0].replace("api_alignment_", "")
        rows_out.append([corpus] + [row.get(k, "") for k in row.keys()])

    write_csv(args.out_path, header, rows_out)
    print(f"[done] summary -> {args.out_path}")


if __name__ == "__main__":
    main()
