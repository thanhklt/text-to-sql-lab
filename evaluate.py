import asyncio
import hashlib
import json
import multiprocessing as mp
import os
import random
import re
from itertools import zip_longest
from pathlib import Path
from urllib.parse import urlsplit

from openai import AsyncOpenAI, OpenAIError
from pydantic import TypeAdapter

from config import Config
from extract.db_id import DB_IDS
from extract.paths import DATA_DIR
from extract.extract_sql import OUTPUT_PATH as SQL_PATH, OutputQuery as QueryGroup
from main import EXAMPLE_DB, META_PROMPT, generate_sql_async, _examples, remove_accent
from metrics import evaluate_sql, normalize_sql, report

WORKERS = 8
provider = urlsplit(Config.OPENAI_URL).hostname
model_slug = re.sub(r"[^A-Za-z0-9._-]", "_", Config.OPENAI_MODEL)
OUTPUT = Path(__file__).parent / "output"
prompt_id = hashlib.sha256(META_PROMPT.encode()).hexdigest()[:12]
CACHE = OUTPUT / f"{provider}_{model_slug}" / DATA_DIR.name / f"examples_{EXAMPLE_DB}" / prompt_id


def load_groups():
    data = TypeAdapter(list[QueryGroup]).validate_json(SQL_PATH.read_bytes())
    by_id = {g.db_id: g for g in data}
    return [by_id[key] for key in DB_IDS if key != EXAMPLE_DB]


def read_records(path, tasks):
    records = {}
    if path.exists():
        for line in path.read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            key = row["db_id"], row["index"]
            if tasks.get(key) == row["question"]:
                records[key] = row["sql"]
    return records


async def collect(groups, mode, no_accent=False):
    cache = CACHE / "no_accent" if no_accent else CACHE
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / ("few_indexed.jsonl" if mode else "zero_indexed.jsonl")
    tasks = {(g.db_id, q.index): remove_accent(q.question) if no_accent else q.question
             for g in groups for q in g.queries}
    records = read_records(path, tasks)
    queue = asyncio.Queue()
    queues = [[(g.db_id, q.index) for q in g.queries] for g in groups]
    for batch in zip_longest(*queues):
        for key in batch:
            if key is not None and key not in records:
                queue.put_nowait(key)

    stop = asyncio.Event()
    async def worker():
        while not stop.is_set() and not queue.empty():
            key = queue.get_nowait()
            for attempt in range(3):
                if stop.is_set():
                    return
                try:
                    sql = await generate_sql_async(client, key[0], tasks[key], mode)
                except (OpenAIError, ValueError) as exc:
                    status = getattr(exc, "status_code", None)
                    print(mode, key, type(exc).__name__, status, flush=True)
                    if status in (401, 402, 403, 404) or (
                        status == 429 and ("per-day" in str(exc).lower() or attempt == 2)
                    ):
                        stop.set()
                        return
                    if attempt < 2:
                        delay = 61 if status == 429 else 2 ** attempt
                        await asyncio.sleep(delay + random.random())
                    continue
                records[key] = sql
                row = dict(db_id=key[0], index=key[1], question=tasks[key], sql=sql)
                print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
                if len(records) % 15 == 0:
                    print(f"few_shot={mode} {len(records)}/{len(tasks)}", flush=True)
                break

    print(f"pid={os.getpid()} few_shot={mode} workers={WORKERS} pending={queue.qsize()}", flush=True)
    async with AsyncOpenAI(api_key=Config.OPENAI_KEY, base_url=Config.OPENAI_URL,
                           timeout=90, max_retries=0) as client:
        with path.open("a", encoding="utf8") as out:
            await asyncio.gather(*(worker() for _ in range(WORKERS)))
    return records


def export_predictions(groups, records, mode, no_accent=False):
    rows = []
    for group in groups:
        for item in group.queries:
            predicted = records.get((group.db_id, item.index))
            user_input = remove_accent(item.question) if no_accent else item.question
            examples = _examples(user_input) if mode and predicted else []
            rows.append({
                "db_id": group.db_id,
                "index": item.index,
                "question": item.question,
                "user_input": user_input.strip(),
                "gold_sql": item.query,
                "predicted_sql": predicted,
                "scores": evaluate_sql(predicted, item.query, group.db_id) if predicted else None,
                "example_indices": [example.index for example in examples],
                "gold_in_examples": any(
                    normalize_sql(example.query) == normalize_sql(item.query) for example in examples
                ),
            })
    folder = OUTPUT / "no_accent" if no_accent else OUTPUT
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ("fewshot.json" if mode else "oneshot.json")
    result = {"model": Config.OPENAI_MODEL, "few_shot": mode, "no_accent": no_accent,
              "example_db": EXAMPLE_DB if mode else None, "predictions": rows}
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    return rows


def _run_mode(mode, no_accent):
    groups = load_groups()
    records = asyncio.run(collect(groups, mode, no_accent))
    export_predictions(groups, records, mode, no_accent)
    report(groups, records, mode)


def run(no_accent=False):
    ctx = mp.get_context("spawn")
    processes = [ctx.Process(target=_run_mode, args=(mode, no_accent)) for mode in (False, True)]
    try:
        for process in processes:
            process.start()
        for process in processes:
            process.join()
        if any(p.exitcode for p in processes):
            raise RuntimeError("Evaluation process failed")
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join()


if __name__ == "__main__":
    run()
