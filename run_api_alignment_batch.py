#!/usr/bin/env python3
import argparse
import subprocess
import sys
from typing import List


def run_cmd(cmd: List[str]) -> None:
    print("[run]", " ".join(cmd))
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"命令失败: {' '.join(cmd)} (code={proc.returncode})")


def main() -> None:
    parser = argparse.ArgumentParser(description="One-click batch API alignment pipeline")
    parser.add_argument(
        "--corpora",
        type=str,
        default="corpus_discipline.jsonl,corpus_year.jsonl,corpus_impact.jsonl",
    )
    parser.add_argument("--out_root", default="embeddings")
    parser.add_argument("--max_workers", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--openai_model", default="text-embedding-3-large")
    parser.add_argument("--max_n", type=int, default=0)
    parser.add_argument("--use_umap", action="store_true")
    args = parser.parse_args()

    corpora = [c.strip() for c in args.corpora.split(",") if c.strip()]
    if not corpora:
        raise RuntimeError("corpora 为空")

    corpora_arg = ",".join(corpora)

    run_cmd(
        [
            sys.executable,
            "embed_api_openai.py",
            "--corpora",
            corpora_arg,
            "--out_root",
            args.out_root,
            "--model",
            args.openai_model,
            "--batch_size",
            str(args.batch_size),
            "--max_workers",
            str(args.max_workers),
            "--max_n",
            str(args.max_n),
        ]
    )

    run_cmd(
        [
            sys.executable,
            "embed_api_gemini.py",
            "--corpora",
            corpora_arg,
            "--out_root",
            args.out_root,
            "--batch_size",
            str(args.batch_size),
            "--max_workers",
            str(args.max_workers),
            "--max_n",
            str(args.max_n),
        ]
    )

    align_cmd = [
        sys.executable,
        "analyze_api_alignment.py",
        "--corpora",
        corpora_arg,
        "--emb_root",
        args.out_root,
        "--max_workers",
        str(min(4, args.max_workers)),
    ]
    if args.use_umap:
        align_cmd.append("--use_umap")
    run_cmd(align_cmd)


if __name__ == "__main__":
    main()
