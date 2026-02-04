#!/usr/bin/env python3
import argparse
import concurrent.futures
import importlib.util
import json
import os
import random
import sqlite3
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

MODEL_NAME = "gemini-embedding-001"
DEBUG_LOG_PATH = "/Users/1532016078qq.com/Desktop/James-KL/Curvature/PoC/.cursor/debug.log"


def _spec_info(name: str) -> Dict[str, Any]:
    spec = importlib.util.find_spec(name)
    if spec is None:
        return {"name": name, "found": False}
    return {
        "name": name,
        "found": True,
        "origin": getattr(spec, "origin", None),
        "submodule_search_locations": list(spec.submodule_search_locations or []),
    }


def _debug_log(payload: Dict[str, Any]) -> None:
    try:
        with open(DEBUG_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    except Exception:
        pass


def get_api_key() -> str:
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError("请设置环境变量 GEMINI_API_KEY 或 GOOGLE_API_KEY")
    return key


def load_works(path: str) -> List[Dict[str, Any]]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            records.append(json.loads(line))
    return records


def sample_records(records: List[Dict[str, Any]], max_n: Optional[int], seed: int) -> List[Dict[str, Any]]:
    if not max_n or max_n >= len(records):
        return records
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(records)), max_n))
    return [records[i] for i in indices]


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def init_done_db(path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE IF NOT EXISTS done (id TEXT PRIMARY KEY)")
    conn.commit()
    return conn


def load_done_ids(conn: sqlite3.Connection) -> set:
    cur = conn.execute("SELECT id FROM done")
    return {row[0] for row in cur.fetchall()}


def mark_done(conn: sqlite3.Connection, ids: Iterable[str]) -> None:
    conn.executemany("INSERT OR IGNORE INTO done(id) VALUES (?)", [(i,) for i in ids])
    conn.commit()


def truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars]


def try_langdetect(text: str) -> Optional[str]:
    try:
        from langdetect import detect  # type: ignore
    except Exception:
        return None
    try:
        return detect(text)
    except Exception:
        return None


def is_english(text: str) -> Optional[bool]:
    lang = try_langdetect(text)
    if not lang:
        return None
    return lang == "en"


def build_text(
    title: str,
    abstract: Optional[str],
    mode: str,
    lang_guard: bool,
    truncate_chars: int,
) -> Tuple[str, str]:
    title = (title or "").strip()
    abstract = (abstract or "").strip()
    used_mode = "title_only"
    text = title
    if mode == "title_abstract" and abstract:
        if lang_guard:
            title_en = is_english(title)
            abstract_en = is_english(abstract)
            if title_en is True and abstract_en is False:
                text = title
                used_mode = "title_only"
            else:
                text = f"{title}\n\n{abstract}"
                used_mode = "title_abstract"
        else:
            text = f"{title}\n\n{abstract}"
            used_mode = "title_abstract"
    text = truncate_text(text, truncate_chars)
    return text, used_mode


def _extract_embedding_values(resp: Any) -> Optional[List[float]]:
    if isinstance(resp, dict):
        emb = resp.get("embedding") or resp.get("embeddings")
        if isinstance(emb, dict):
            values = emb.get("values")
            if isinstance(values, list):
                return values
        if isinstance(emb, list):
            return emb
    emb = getattr(resp, "embedding", None)
    if emb is not None:
        values = getattr(emb, "values", None)
        if isinstance(values, list):
            return values
    values = getattr(resp, "values", None)
    if isinstance(values, list):
        return values
    return None


def request_embeddings(client: Any, texts: List[str], retries: int, backoff: float) -> List[List[float]]:
    last_exc: Optional[Exception] = None
    # region agent log
    _debug_log(
        {
            "sessionId": "debug-session",
            "runId": "run1",
            "hypothesisId": "H3",
            "location": "embed_gemini.py:request_embeddings:entry",
            "message": "request_embeddings_entry",
            "data": {
                "texts_len": len(texts),
                "client_type": type(client).__name__,
                "has_models": bool(getattr(client, "models", None)),
                "has_embed_content": hasattr(client, "embed_content"),
            },
            "timestamp": int(time.time() * 1000),
        }
    )
    # endregion
    for attempt in range(retries + 1):
        try:
            if hasattr(client, "models") and hasattr(client.models, "embed_content"):
                # region agent log
                _debug_log(
                    {
                        "sessionId": "debug-session",
                        "runId": "run1",
                        "hypothesisId": "H3",
                        "location": "embed_gemini.py:request_embeddings:branch",
                        "message": "use_client_models_embed_content",
                        "data": {"attempt": attempt},
                        "timestamp": int(time.time() * 1000),
                    }
                )
                # endregion
                resp = client.models.embed_content(model=MODEL_NAME, contents=texts)
                return [e.values for e in resp.embeddings]
            if hasattr(client, "embed_content"):
                # region agent log
                _debug_log(
                    {
                        "sessionId": "debug-session",
                        "runId": "run1",
                        "hypothesisId": "H3",
                        "location": "embed_gemini.py:request_embeddings:branch",
                        "message": "use_module_embed_content",
                        "data": {"attempt": attempt},
                        "timestamp": int(time.time() * 1000),
                    }
                )
                # endregion
                outputs: List[List[float]] = []
                for text in texts:
                    resp = client.embed_content(model=MODEL_NAME, content=text)
                    values = _extract_embedding_values(resp)
                    if values is None:
                        raise RuntimeError("embedding 响应结构无法解析")
                    outputs.append(values)
                # region agent log
                _debug_log(
                    {
                        "sessionId": "debug-session",
                        "runId": "run1",
                        "hypothesisId": "H3",
                        "location": "embed_gemini.py:request_embeddings:parsed",
                        "message": "module_embed_content_parsed",
                        "data": {"count": len(outputs), "dim": len(outputs[0]) if outputs else 0},
                        "timestamp": int(time.time() * 1000),
                    }
                )
                # endregion
                return outputs
            raise RuntimeError("embedding 客户端缺少 embed_content")
        except Exception as exc:
            last_exc = exc
            time.sleep(backoff * (2 ** attempt))
    raise RuntimeError(f"embedding 请求失败: {last_exc}")


def count_lines(path: str) -> int:
    if not os.path.exists(path):
        return 0
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for _ in f)


def load_state(path: str) -> Dict[str, Any]:
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_state(path: str, state: Dict[str, Any]) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def ensure_memmap(x_path: str, total: int, dim: int) -> np.memmap:
    if os.path.exists(x_path):
        arr = np.load(x_path, mmap_mode="r+")
        if arr.shape[1] != dim:
            raise RuntimeError("X.npy 维度与新 embedding 维度不一致")
        if arr.shape[0] >= total:
            return arr
        tmp = x_path + ".tmp"
        new_arr = np.lib.format.open_memmap(tmp, mode="w+", dtype="float32", shape=(total, dim))
        new_arr[: arr.shape[0]] = arr[:]
        new_arr.flush()
        os.replace(tmp, x_path)
        return np.load(x_path, mmap_mode="r+")
    return np.lib.format.open_memmap(x_path, mode="w+", dtype="float32", shape=(total, dim))


def append_meta(path: str, rows: List[Dict[str, Any]]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_label_dirs(data_dir: str) -> List[str]:
    return sorted(
        d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))
    )


def _create_client():
    # region agent log
    _debug_log(
        {
            "sessionId": "debug-session",
            "runId": "run1",
            "hypothesisId": "H1",
            "location": "embed_gemini.py:create_client:entry",
            "message": "create_client_entry",
            "data": {
                "python": sys.version,
                "executable": sys.executable,
                "cwd": os.getcwd(),
                "has_api_key": bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")),
                "sys_path_head": sys.path[:5],
            },
            "timestamp": int(time.time() * 1000),
        }
    )
    # endregion
    # region agent log
    _debug_log(
        {
            "sessionId": "debug-session",
            "runId": "run1",
            "hypothesisId": "H2",
            "location": "embed_gemini.py:create_client:specs",
            "message": "module_specs",
            "data": {
                "google": _spec_info("google"),
                "google_genai": _spec_info("google.genai"),
                "google_generativeai": _spec_info("google.generativeai"),
            },
            "timestamp": int(time.time() * 1000),
        }
    )
    # endregion

    try:
        from google import genai  # type: ignore

        # region agent log
        _debug_log(
            {
                "sessionId": "debug-session",
                "runId": "run1",
                "hypothesisId": "H1",
                "location": "embed_gemini.py:create_client:import_ok",
                "message": "import_google_genai_ok",
                "data": {
                    "genai_file": getattr(genai, "__file__", None),
                    "genai_package": getattr(genai, "__package__", None),
                },
                "timestamp": int(time.time() * 1000),
            }
        )
        # endregion
        client = genai.Client(api_key=get_api_key())
        return client
    except Exception as exc:
        # region agent log
        _debug_log(
            {
                "sessionId": "debug-session",
                "runId": "run1",
                "hypothesisId": "H1",
                "location": "embed_gemini.py:create_client:import_fail",
                "message": "import_google_genai_failed",
                "data": {
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "google_spec": _spec_info("google"),
                },
                "timestamp": int(time.time() * 1000),
            }
        )
        # endregion
        import google.generativeai as genai  # type: ignore

        genai.configure(api_key=get_api_key())
        client = genai
        # region agent log
        _debug_log(
            {
                "sessionId": "debug-session",
                "runId": "run1",
                "hypothesisId": "H3",
                "location": "embed_gemini.py:create_client:import_fallback",
                "message": "using_google_generativeai_fallback",
                "data": {"genai_file": getattr(genai, "__file__", None)},
                "timestamp": int(time.time() * 1000),
            }
        )
        # endregion
        return client


def _process_label(
    label: str,
    data_dir: str,
    out_dir: str,
    mode: str,
    max_per_subtopic: int,
    seed: int,
    batch_size: int,
    truncate_chars: int,
    resume: bool,
    lang_guard: bool,
) -> None:
    client = _create_client()

    works_path = os.path.join(data_dir, label, "works.jsonl")
    if not os.path.exists(works_path):
        return
    out_label_dir = os.path.join(out_dir, label)
    ensure_dir(out_label_dir)

    x_path = os.path.join(out_label_dir, "X.npy")
    meta_path = os.path.join(out_label_dir, "meta.jsonl")
    state_path = os.path.join(out_label_dir, "state.json")
    done_db_path = os.path.join(out_label_dir, "done.sqlite")
    error_path = os.path.join(out_label_dir, "errors.jsonl")

    records = load_works(works_path)
    sampled = sample_records(records, max_per_subtopic or None, seed)
    total_target = len(sampled)

    conn = init_done_db(done_db_path)
    done_ids = load_done_ids(conn) if resume else set()

    pending = [r for r in sampled if r.get("openalex_id") not in done_ids]
    existing_written = count_lines(meta_path)

    state = load_state(state_path) if resume else {}
    dim = state.get("dim")

    write_index = existing_written
    if write_index != len(done_ids) and resume:
        print(f"[{label}] 提示：done 数量与 meta 不一致，使用 meta 计数继续。")

    if not pending:
        print(f"[{label}] 已完成，跳过。")
        return

    print(f"[{label}] 待处理 {len(pending)} / {total_target}")

    processed = 0
    failures = 0
    start = time.time()

    i = 0
    while i < len(pending):
        batch = pending[i : i + batch_size]
        texts = []
        meta_rows = []
        ids = []
        for rec in batch:
            title = rec.get("title") or ""
            abstract = rec.get("abstract")
            text, used_mode = build_text(title, abstract, mode, lang_guard, truncate_chars)
            if not text.strip():
                failures += 1
                with open(error_path, "a", encoding="utf-8") as f:
                    f.write(
                        json.dumps(
                            {
                                "openalex_id": rec.get("openalex_id"),
                                "error": "empty_text",
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                continue
            texts.append(text)
            ids.append(rec.get("openalex_id"))
            meta_rows.append(
                {
                    "label": label,
                    "openalex_id": rec.get("openalex_id"),
                    "year": rec.get("publication_year"),
                    "title": title,
                    "has_abstract": bool(abstract),
                    "used_mode": used_mode,
                }
            )

        if not texts:
            i += batch_size
            continue

        try:
            embs = request_embeddings(client, texts, retries=5, backoff=1.0)
        except Exception:
            embs = []
            for text, rec in zip(texts, batch):
                try:
                    e = request_embeddings(client, [text], retries=5, backoff=1.0)
                    embs.append(e[0])
                except Exception as ex2:
                    failures += 1
                    with open(error_path, "a", encoding="utf-8") as f:
                        f.write(
                            json.dumps(
                                {"openalex_id": rec.get("openalex_id"), "error": str(ex2)},
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
            if not embs:
                i += batch_size
                continue

        embs = np.asarray(embs, dtype="float32")
        if dim is None:
            dim = embs.shape[1]
        x_mem = ensure_memmap(x_path, total_target, dim)
        end_index = write_index + embs.shape[0]
        x_mem[write_index:end_index] = embs
        x_mem.flush()
        write_index = end_index

        append_meta(meta_path, meta_rows)
        mark_done(conn, ids)

        processed += embs.shape[0]
        if processed % 1000 == 0:
            elapsed = max(1.0, time.time() - start)
            rate = processed / elapsed
            print(f"[{label}] 已完成 {processed}，速率 {rate:.2f} 条/秒，失败 {failures}")

        state = {
            "written": write_index,
            "total_target": total_target,
            "dim": dim,
            "updated_at": time.time(),
        }
        save_state(state_path, state)

        i += batch_size

    conn.close()

    if write_index < total_target and os.path.exists(x_path):
        # region agent log
        _debug_log(
            {
                "sessionId": "debug-session",
                "runId": "run1",
                "hypothesisId": "H4",
                "location": "embed_gemini.py:process_label:trim_start",
                "message": "trim_start",
                "data": {
                    "write_index": write_index,
                    "total_target": total_target,
                    "x_path": x_path,
                    "x_exists": os.path.exists(x_path),
                },
                "timestamp": int(time.time() * 1000),
            }
        )
        # endregion
        arr = np.load(x_path, mmap_mode="r")
        trimmed = np.asarray(arr[:write_index], dtype="float32")
        tmp = x_path + ".tmp"
        # region agent log
        _debug_log(
            {
                "sessionId": "debug-session",
                "runId": "run1",
                "hypothesisId": "H4",
                "location": "embed_gemini.py:process_label:trim_before_save",
                "message": "trim_before_save",
                "data": {
                    "tmp_path": tmp,
                    "tmp_exists_before": os.path.exists(tmp),
                    "tmp_npy_path": tmp + ".npy",
                    "tmp_npy_exists_before": os.path.exists(tmp + ".npy"),
                },
                "timestamp": int(time.time() * 1000),
            }
        )
        # endregion
        with open(tmp, "wb") as f:
            np.save(f, trimmed)
        # region agent log
        _debug_log(
            {
                "sessionId": "debug-session",
                "runId": "run1",
                "hypothesisId": "H4",
                "location": "embed_gemini.py:process_label:trim_after_save",
                "message": "trim_after_save",
                "data": {
                    "tmp_exists_after": os.path.exists(tmp),
                    "tmp_npy_exists_after": os.path.exists(tmp + ".npy"),
                },
                "timestamp": int(time.time() * 1000),
            }
        )
        # endregion
        os.replace(tmp, x_path)

    print(f"[{label}] 完成，写入 {write_index} 条，失败 {failures}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Gemini embedding 生成器")
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--out_dir", default="emb")
    parser.add_argument("--mode", choices=["title_only", "title_abstract"], default="title_only")
    parser.add_argument("--max_per_subtopic", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--truncate_chars", type=int, default=2500)
    parser.add_argument("--resume", type=str, default="true")
    parser.add_argument("--lang_guard", type=str, default="true")
    parser.add_argument("--label_workers", type=int, default=1)
    args = parser.parse_args()

    resume = args.resume.lower() != "false"
    lang_guard = args.lang_guard.lower() != "false"

    ensure_dir(args.out_dir)
    labels = load_label_dirs(args.data_dir)

    workers = max(1, args.label_workers)
    if workers == 1:
        for label in labels:
            _process_label(
                label,
                args.data_dir,
                args.out_dir,
                args.mode,
                args.max_per_subtopic,
                args.seed,
                args.batch_size,
                args.truncate_chars,
                resume,
                lang_guard,
            )
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            futures = []
            for label in labels:
                futures.append(
                    executor.submit(
                        _process_label,
                        label,
                        args.data_dir,
                        args.out_dir,
                        args.mode,
                        args.max_per_subtopic,
                        args.seed,
                        args.batch_size,
                        args.truncate_chars,
                        resume,
                        lang_guard,
                    )
                )
            for fut in concurrent.futures.as_completed(futures):
                fut.result()


if __name__ == "__main__":
    main()
