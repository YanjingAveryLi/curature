#!/usr/bin/env python3
import argparse
import base64
import csv
import datetime as dt
import hashlib
import json
import os
import random
import sqlite3
import time
import urllib.parse
import urllib.request
from typing import Any, Dict, Iterable, List, Optional, Tuple


OPENALEX_WORKS_URL = "https://api.openalex.org/works"
OPENALEX_TOPICS_URL = "https://api.openalex.org/topics"
OPENALEX_CONCEPTS_URL = "https://api.openalex.org/concepts"
DEFAULT_PER_PAGE = 200


def load_config(path: str) -> Dict[str, Any]:
    if path.lower().endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    try:
        import yaml  # type: ignore
    except Exception as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("需要安装 pyyaml 或使用 .json 配置文件") from exc
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def parse_tasks(cfg: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    defaults = cfg.get("defaults", {})
    if "tasks" in cfg:
        tasks = cfg["tasks"]
    elif isinstance(cfg, list):
        tasks = cfg
    else:
        tasks = cfg.get("task", [])
    if not isinstance(tasks, list):
        raise ValueError("配置中 tasks 必须是列表")
    return defaults, tasks


def urlencode_params(params: Dict[str, Any]) -> str:
    clean = {k: v for k, v in params.items() if v is not None and v != ""}
    return urllib.parse.urlencode(clean, doseq=True)


def request_json(url: str, retries: int, backoff_base: float, backoff_max: float) -> Dict[str, Any]:
    last_exc: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "openalex-fetcher/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read().decode("utf-8")
                return json.loads(data)
        except urllib.error.HTTPError as exc:
            last_exc = exc
            status = exc.code
            if status in (429, 500, 502, 503, 504):
                sleep_s = min(backoff_max, backoff_base * (2 ** attempt))
                time.sleep(sleep_s)
                continue
            raise
        except Exception as exc:
            last_exc = exc
            sleep_s = min(backoff_max, backoff_base * (2 ** attempt))
            time.sleep(sleep_s)
            continue
    raise RuntimeError(f"请求失败，已重试：{last_exc}")


def decode_abstract(inv_idx: Optional[Dict[str, List[int]]]) -> Optional[str]:
    if not inv_idx:
        return None
    max_pos = -1
    for positions in inv_idx.values():
        if positions:
            max_pos = max(max_pos, max(positions))
    if max_pos < 0:
        return None
    tokens = [""] * (max_pos + 1)
    for token, positions in inv_idx.items():
        for pos in positions:
            if 0 <= pos < len(tokens):
                tokens[pos] = token
    return " ".join(t for t in tokens if t)


def stable_random_key(seed: str, openalex_id: str) -> str:
    h = hashlib.sha1(f"{seed}:{openalex_id}".encode("utf-8")).hexdigest()
    return h


def init_id_db(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE IF NOT EXISTS ids (id TEXT PRIMARY KEY)")
    conn.commit()
    return conn


def id_is_new(conn: sqlite3.Connection, openalex_id: str) -> bool:
    cur = conn.execute("INSERT OR IGNORE INTO ids(id) VALUES (?)", (openalex_id,))
    conn.commit()
    return cur.rowcount == 1


def transform_record(work: Dict[str, Any], field_set: str, authorship_mode: str) -> Dict[str, Any]:
    openalex_id = work.get("id")
    doi = work.get("doi")
    title = work.get("title") or ""
    abstract = decode_abstract(work.get("abstract_inverted_index"))
    publication_year = work.get("publication_year")
    publication_date = work.get("publication_date")
    primary_source = None
    if work.get("primary_location") and work["primary_location"].get("source"):
        primary_source = work["primary_location"]["source"].get("display_name")

    topics = []
    for t in work.get("topics") or []:
        if t and t.get("id"):
            topics.append({"id": t.get("id"), "display_name": t.get("display_name")})

    concepts = []
    for c in work.get("concepts") or []:
        if c and c.get("id"):
            concepts.append({"id": c.get("id"), "display_name": c.get("display_name")})

    cited_by_count = work.get("cited_by_count")

    base = {
        "openalex_id": openalex_id,
        "doi": doi,
        "title": title,
        "abstract": abstract,
        "publication_year": publication_year,
        "primary_source": primary_source,
        "topics": topics or None,
        "concepts": concepts or None,
        "cited_by_count": cited_by_count,
    }

    authorships = work.get("authorships") or []
    if authorship_mode == "count":
        base["author_count"] = len(authorships)
    elif authorship_mode == "first":
        first = authorships[0] if authorships else None
        if first and first.get("author"):
            base["first_author"] = {
                "id": first["author"].get("id"),
                "display_name": first["author"].get("display_name"),
            }
        else:
            base["first_author"] = None
    else:
        cleaned = []
        for a in authorships:
            author = a.get("author") or {}
            cleaned.append(
                {
                    "author": {
                        "id": author.get("id"),
                        "display_name": author.get("display_name"),
                    },
                    "author_position": a.get("author_position"),
                    "institutions": [
                        {"id": i.get("id"), "display_name": i.get("display_name")}
                        for i in (a.get("institutions") or [])
                    ],
                }
            )
        base["authorships"] = cleaned

    if field_set == "full":
        base["publication_date"] = publication_date
        base["type"] = work.get("type")
        base["language"] = work.get("language")
        base["open_access"] = (work.get("open_access") or {}).get("is_oa")

    return base


def get_select_fields(field_set: str, authorship_mode: str) -> str:
    fields = [
        "id",
        "doi",
        "title",
        "abstract_inverted_index",
        "publication_year",
        "publication_date",
        "primary_location",
        "topics",
        "concepts",
        "cited_by_count",
        "authorships",
        "type",
        "language",
        "open_access",
    ]
    if field_set == "light":
        fields = [
            "id",
            "doi",
            "title",
            "abstract_inverted_index",
            "publication_year",
            "primary_location",
            "topics",
            "concepts",
            "cited_by_count",
            "authorships",
        ]
    if authorship_mode == "count":
        return ",".join(fields)
    return ",".join(fields)


def write_jsonl(path: str, records: Iterable[Dict[str, Any]], mode: str) -> None:
    with open(path, mode, encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def save_state(path: str, state: Dict[str, Any]) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def save_reservoir(path: str, reservoir: List[Dict[str, Any]]) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for rec in reservoir:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def load_state(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def serialize_rng_state(rng: random.Random) -> str:
    raw = json.dumps(rng.getstate(), ensure_ascii=False)
    return base64.b64encode(raw.encode("utf-8")).decode("ascii")


def deserialize_rng_state(payload: str) -> Tuple[Any, ...]:
    raw = base64.b64decode(payload.encode("ascii")).decode("utf-8")
    return tuple(json.loads(raw))


def probe_topic_concept_id(
    base_filter: str,
    entity_id: str,
    mailto: Optional[str],
    retries: int,
    backoff_base: float,
    backoff_max: float,
) -> str:
    candidates = ["topics.id", "concepts.id"]
    for field in candidates:
        f = base_filter.strip().strip(",")
        filter_str = f"{f},{field}:{entity_id}" if f else f"{field}:{entity_id}"
        params = {
            "filter": filter_str,
            "per-page": 1,
            "cursor": "*",
            "select": "id",
            "mailto": mailto,
        }
        url = OPENALEX_WORKS_URL + "?" + urlencode_params(params)
        try:
            request_json(url, retries=retries, backoff_base=backoff_base, backoff_max=backoff_max)
            return field
        except Exception:
            continue
    return "topics.id"


def resolve_entity_id(
    entity_type: str,
    query: str,
    mailto: Optional[str],
    retries: int,
    backoff_base: float,
    backoff_max: float,
) -> Optional[Tuple[str, str]]:
    if entity_type == "topics":
        base = OPENALEX_TOPICS_URL
    elif entity_type == "concepts":
        base = OPENALEX_CONCEPTS_URL
    else:
        raise ValueError("entity_type 只能是 topics 或 concepts")

    candidates = [
        {"search": query, "per-page": 1, "mailto": mailto},
        {"filter": f"display_name.search:{query}", "per-page": 1, "mailto": mailto},
        {"filter": f"display_name:{query}", "per-page": 1, "mailto": mailto},
    ]
    for params in candidates:
        url = base + "?" + urlencode_params(params)
        data = request_json(url, retries=retries, backoff_base=backoff_base, backoff_max=backoff_max)
        results = data.get("results") or []
        if results:
            return results[0].get("id"), results[0].get("display_name")
    return None


def maybe_export_parquet(jsonl_path: str, parquet_path: str) -> bool:
    try:
        import pyarrow as pa  # type: ignore
        import pyarrow.parquet as pq  # type: ignore
    except Exception:
        return False
    records = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    if not records:
        return False
    table = pa.Table.from_pylist(records)
    pq.write_table(table, parquet_path)
    return True


def fetch_task(
    task: Dict[str, Any],
    defaults: Dict[str, Any],
    outdir: str,
    mailto: Optional[str],
    only_labels: Optional[set],
) -> None:
    label = task["label"]
    if only_labels and label not in only_labels:
        return

    filter_str = task.get("filter", "")
    target_n = int(task.get("target_n", defaults.get("target_n", 10000)))
    per_page = int(task.get("per_page", defaults.get("per_page", DEFAULT_PER_PAGE)))
    per_page = min(per_page, DEFAULT_PER_PAGE)
    field_set = task.get("field_set", defaults.get("field_set", "light"))
    authorship_mode = task.get("authorships_mode", defaults.get("authorships_mode", "count"))
    sample_mode = task.get("sample_mode", defaults.get("sample_mode", "sequential"))
    sample_seed = str(task.get("sample_seed", defaults.get("sample_seed", "42")))
    oversample_factor = float(task.get("oversample_factor", defaults.get("oversample_factor", 3.0)))
    export_parquet = bool(task.get("export_parquet", defaults.get("export_parquet", False)))
    retry_max = int(task.get("retry_max", defaults.get("retry_max", 5)))
    backoff_base = float(task.get("backoff_base", defaults.get("backoff_base", 1.0)))
    backoff_max = float(task.get("backoff_max", defaults.get("backoff_max", 30.0)))
    sleep_min = float(task.get("sleep_min", defaults.get("sleep_min", 0.2)))
    sleep_max = float(task.get("sleep_max", defaults.get("sleep_max", 0.5)))
    probe_id = task.get("probe_topic_or_concept_id")
    topic_id = task.get("topic_id")
    concept_id = task.get("concept_id")
    topic_search = task.get("topic_search")
    concept_search = task.get("concept_search")

    label_dir = os.path.join(outdir, label)
    ensure_dir(label_dir)
    state_path = os.path.join(label_dir, "state.json")
    ids_db_path = os.path.join(label_dir, "ids.sqlite")
    jsonl_path = os.path.join(label_dir, "works.jsonl")
    buffer_path = os.path.join(label_dir, "sample_buffer.jsonl")

    if topic_id or topic_search:
        used_concept = False
        if not topic_id and topic_search:
            resolved = resolve_entity_id(
                "topics",
                topic_search,
                mailto,
                retry_max,
                backoff_base,
                backoff_max,
            )
            if not resolved:
                fallback = resolve_entity_id(
                    "concepts",
                    topic_search,
                    mailto,
                    retry_max,
                    backoff_base,
                    backoff_max,
                )
                if not fallback:
                    raise RuntimeError(f"无法解析 topic_search: {topic_search}")
                concept_id, display_name = fallback
                used_concept = True
                print(f"[{label}] topic_search '{topic_search}' -> 概念 {display_name} ({concept_id})")
            else:
                topic_id, display_name = resolved
                print(f"[{label}] topic_search '{topic_search}' -> 主题 {display_name} ({topic_id})")
        if used_concept:
            base_filter = filter_str
            filter_str = (
                f"{base_filter},concepts.id:{concept_id}"
                if base_filter
                else f"concepts.id:{concept_id}"
            )
        else:
            base_filter = filter_str
            filter_str = f"{base_filter},topics.id:{topic_id}" if base_filter else f"topics.id:{topic_id}"
    elif concept_id or concept_search:
        if not concept_id and concept_search:
            resolved = resolve_entity_id(
                "concepts",
                concept_search,
                mailto,
                retry_max,
                backoff_base,
                backoff_max,
            )
            if not resolved:
                raise RuntimeError(f"无法解析 concept_search: {concept_search}")
            concept_id, display_name = resolved
            print(f"[{label}] concept_search '{concept_search}' -> {display_name} ({concept_id})")
        base_filter = filter_str
        filter_str = f"{base_filter},concepts.id:{concept_id}" if base_filter else f"concepts.id:{concept_id}"
    elif probe_id:
        base_filter = filter_str
        field = probe_topic_concept_id(
            base_filter,
            probe_id,
            mailto,
            retry_max,
            backoff_base,
            backoff_max,
        )
        filter_str = f"{base_filter},{field}:{probe_id}" if base_filter else f"{field}:{probe_id}"

    state = load_state(state_path) or {}
    cursor = state.get("cursor", "*")
    fetched = int(state.get("fetched", 0))
    missing_abstract = int(state.get("missing_abstract", 0))
    total_seen = int(state.get("total_seen", 0))

    rng = random.Random(sample_seed)
    if state.get("rng_state"):
        try:
            rng.setstate(deserialize_rng_state(state["rng_state"]))
        except Exception:
            pass

    reservoir: List[Dict[str, Any]] = []
    if sample_mode == "random" and os.path.exists(buffer_path):
        with open(buffer_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    reservoir.append(json.loads(line))

    conn = init_id_db(ids_db_path)

    select_fields = get_select_fields(field_set, authorship_mode)
    start_time = time.time()
    last_log = fetched

    if sample_mode == "random":
        max_scan = int(target_n * oversample_factor)
    else:
        max_scan = target_n

    while True:
        if sample_mode == "sequential" and fetched >= target_n:
            break
        if sample_mode == "random" and total_seen >= max_scan:
            break

        params = {
            "filter": filter_str,
            "per-page": per_page,
            "cursor": cursor,
            "select": select_fields,
            "mailto": mailto,
        }
        url = OPENALEX_WORKS_URL + "?" + urlencode_params(params)
        data = request_json(url, retries=retry_max, backoff_base=backoff_base, backoff_max=backoff_max)
        results = data.get("results") or []
        meta = data.get("meta") or {}
        next_cursor = meta.get("next_cursor")

        if not results:
            break

        batch_out = []
        for work in results:
            openalex_id = work.get("id")
            if not openalex_id:
                continue
            if not id_is_new(conn, openalex_id):
                continue

            total_seen += 1
            rec = transform_record(work, field_set, authorship_mode)
            if not rec.get("abstract"):
                missing_abstract += 1

            if sample_mode == "random":
                if len(reservoir) < target_n:
                    reservoir.append(rec)
                else:
                    j = rng.randint(0, total_seen - 1)
                    if j < target_n:
                        reservoir[j] = rec
            else:
                batch_out.append(rec)
                fetched += 1
                if fetched >= target_n:
                    break

        if sample_mode == "sequential" and batch_out:
            write_jsonl(jsonl_path, batch_out, "a")

        if fetched - last_log >= 1000:
            elapsed = max(1.0, time.time() - start_time)
            rate = fetched / elapsed
            print(f"[{label}] 已抓取 {fetched} 条，速率 {rate:.2f} 条/秒")
            last_log = fetched

        cursor = next_cursor or cursor
        if sample_mode == "random":
            fetched = len(reservoir)
            save_reservoir(buffer_path, reservoir)
        state = {
            "cursor": cursor,
            "fetched": fetched,
            "missing_abstract": missing_abstract,
            "total_seen": total_seen,
            "rng_state": serialize_rng_state(rng),
        }
        save_state(state_path, state)

        if not next_cursor:
            break
        time.sleep(random.uniform(sleep_min, sleep_max))

    if sample_mode == "random":
        if reservoir:
            reservoir.sort(key=lambda r: stable_random_key(sample_seed, r["openalex_id"]))
            write_jsonl(jsonl_path, reservoir, "w")
            fetched = len(reservoir)
            with open(buffer_path, "w", encoding="utf-8") as f:
                for rec in reservoir:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    conn.close()

    if export_parquet and os.path.exists(jsonl_path):
        parquet_path = os.path.join(label_dir, "works.parquet")
        maybe_export_parquet(jsonl_path, parquet_path)

    missing_rate = (missing_abstract / fetched) if fetched else 0.0
    index_path = os.path.join(outdir, "index.csv")
    write_header = not os.path.exists(index_path)
    with open(index_path, "a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(
                [
                    "label",
                    "filter",
                    "fetched_at",
                    "count",
                    "missing_abstract_rate",
                    "field_set",
                    "sample_mode",
                ]
            )
        writer.writerow(
            [
                label,
                filter_str,
                dt.datetime.utcnow().isoformat(),
                fetched,
                f"{missing_rate:.4f}",
                field_set,
                sample_mode,
            ]
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenAlex works 抓取器")
    parser.add_argument("--config", required=True, help="配置文件路径（yaml/json）")
    parser.add_argument("--outdir", required=True, help="输出目录")
    parser.add_argument("--mailto", required=False, help="OpenAlex mailto 参数")
    parser.add_argument("--label", action="append", help="只运行指定 label，可多次传入")
    args = parser.parse_args()

    cfg = load_config(args.config)
    defaults, tasks = parse_tasks(cfg)
    outdir = args.outdir
    ensure_dir(outdir)
    only_labels = set(args.label) if args.label else None

    for task in tasks:
        fetch_task(task, defaults, outdir, args.mailto, only_labels)


if __name__ == "__main__":
    main()
