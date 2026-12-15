"""Luồng chạy chính: sinh SQL cho mọi file sample ở 4 điều kiện rồi gọi src.evaluate để so sánh.

Chạy: python -m src.main
"""
import asyncio
import multiprocessing as mp
import os
import random
import re
import time
from functools import lru_cache
from pathlib import Path

from openai import AsyncOpenAI, OpenAI, OpenAIError
from pydantic import BaseModel, TypeAdapter

from src.config import Config
from src.extract.extract_schemas import OUTPUT_PATH as SCHEMA_PATH, OutputSchema
from src.extract.extract_sql import OUTPUT_DIR as SAMPLE_DIR, Query
from src.utils import normalize_text

ROOT = Path(__file__).resolve().parents[1]
MODEL_SLUG = re.sub(r"[^A-Za-z0-9._-]", "_", Config.OPENAI_MODEL)
OUTPUT_DIR = ROOT / "data/output" / MODEL_SLUG

MODES = {False: "zero-shot", True: "few-shot"}
ACCENTS = {False: "Có dấu", True: "Không dấu"}
CONDITIONS = [(few_shot, remove_accent) for few_shot in MODES for remove_accent in ACCENTS]

WORKERS = 5  # số worker async mỗi process
RETRIES = 3
RATE_LIMIT_DELAY = 61  # giây chờ khi bị 429
FATAL_STATUS = {401, 402, 403, 404}  # sai key, hết tiền, sai model: dừng hẳn


def condition_name(few_shot: bool, remove_accent: bool) -> str:
    return f"{'few' if few_shot else 'zero'}_{'no_accent' if remove_accent else 'accent'}"


class OutputQuery(BaseModel):
    sql: str  # Câu SQL mô hình trả về


class Prediction(BaseModel):
    id: int
    question: str  # Câu hỏi gốc (có dấu)
    user_input: str  # Câu hỏi thực sự gửi cho mô hình
    query: str  # SQL chuẩn
    predicted: str | None  # SQL mô hình sinh ra, None nếu lỗi


FEW_SHOT_NOTE = (
    "\nCác ví dụ dưới đây chỉ minh họa cách viết SQL. "
    "Với câu hỏi cuối, chỉ dùng bảng và cột trong schema đích bên trên."
)


def load_samples(sample_dir: Path = SAMPLE_DIR) -> dict[str, list[Query]]:
    """Đọc các file <db_id>.json trong sample, trả về {db_id: danh sách câu hỏi}."""
    adapter = TypeAdapter(list[Query])
    return {
        db_id: adapter.validate_json((sample_dir / f"{db_id}.json").read_bytes())
        for db_id in Config.DB_IDS
        if (sample_dir / f"{db_id}.json").exists()
    }


@lru_cache
def _schemas() -> dict[str, str]:
    items = TypeAdapter(list[OutputSchema]).validate_json(SCHEMA_PATH.read_bytes())
    return {item.db_id: item.sql for item in items}


@lru_cache
def _few_shot_examples() -> list[Query]:
    return TypeAdapter(list[Query]).validate_python(Config.SAMPLE_FOR_FEWSHOT)


def _messages(db_id: str, user_input: str, few_shot: bool) -> list[dict]:
    user_input = user_input.strip()
    if not user_input:
        raise ValueError("Câu hỏi không được để trống.")
    schema = _schemas().get(db_id)
    if schema is None:
        raise ValueError(f"Không tìm thấy schema cho: {db_id}")

    system = f"{Config.META_PROMPT}\n\n{schema}"
    # Câu hỏi ví dụ few-shot luôn giữ dấu, kể cả khi câu hỏi đang thử đã bỏ dấu.
    examples = _few_shot_examples() if few_shot else []
    if examples:
        system += FEW_SHOT_NOTE
    messages = [{"role": "system", "content": system}]
    for example in examples:
        messages.extend([
            {"role": "user", "content": example.question},
            {"role": "assistant", "content": OutputQuery(sql=example.query).model_dump_json()},
        ])
    messages.append({"role": "user", "content": user_input})
    return messages


def _params(db_id: str, user_input: str, few_shot: bool) -> dict:
    return dict(
        model=Config.OPENAI_MODEL,
        messages=_messages(db_id, user_input, few_shot),
        response_format={"type": "json_object"},
        temperature=0,
    )


def _parse(response) -> str:
    if not response.choices:
        raise ValueError("Empty completion")
    content = response.choices[0].message.content
    if not content:
        raise ValueError("Mô hình không trả về nội dung.")
    sql = OutputQuery.model_validate_json(content).sql.strip()
    if not sql:
        raise ValueError("Mô hình trả về SQL rỗng.")
    return sql


def _client() -> OpenAI:
    return OpenAI(api_key=Config.OPENAI_KEY, base_url=Config.OPENAI_URL, timeout=90)


def generate_sql(db_id: str, user_input: str, few_shot: bool = False, remove_accent: bool = False) -> str:
    if remove_accent:
        user_input = normalize_text(user_input)
    with _client() as client:
        return _parse(client.chat.completions.create(**_params(db_id, user_input, few_shot)))


async def generate_sql_async(
    client: AsyncOpenAI, db_id: str, user_input: str, few_shot: bool = False, remove_accent: bool = False
) -> str:
    if remove_accent:
        user_input = normalize_text(user_input)
    response = await client.chat.completions.create(**_params(db_id, user_input, few_shot))
    return _parse(response)


def generate_from_file(
    json_file: str | Path, few_shot: bool = False, remove_accent: bool = False
) -> list[Prediction]:
    """Sinh SQL cho mọi câu hỏi trong json_file (tên file là db_id).

    few_shot=False: zero-shot. few_shot=True: thêm 3 ví dụ trong Config.SAMPLE_FOR_FEWSHOT.
    remove_accent=False: giữ dấu. remove_accent=True: chỉ bỏ dấu câu hỏi đang thử;
    schema và ví dụ few-shot (câu hỏi lẫn SQL) luôn giữ nguyên dấu.
    """
    path = Path(json_file)
    db_id = path.stem
    queries = TypeAdapter(list[Query]).validate_json(path.read_bytes())
    predictions = []
    with _client() as client:
        for item in queries:
            user_input = normalize_text(item.question) if remove_accent else item.question
            try:
                params = _params(db_id, user_input, few_shot)
                response = client.chat.completions.create(**params)
                predicted = _parse(response)
            except (OpenAIError, ValueError) as exc:
                print(f"{db_id}#{item.id}: {type(exc).__name__}: {exc}")
                predicted = None
            predictions.append(
                Prediction(
                    id=item.id, question=item.question, user_input=user_input,
                    query=item.query, predicted=predicted,
                )
            )
    return predictions


def run_predictions(output_dir: Path = OUTPUT_DIR, force: bool = False) -> None:
    """Sinh SQL cho mọi file sample ở 4 điều kiện; bỏ qua file đã có trừ khi force=True.

    Hai process chạy song song: một cho zero-shot, một cho few-shot. Mỗi process dùng asyncio
    với WORKERS worker cùng gọi API (I/O bound) và lo cả hai dạng câu hỏi có dấu, không dấu.
    """
    ctx = mp.get_context("spawn")
    processes = [ctx.Process(target=_run_mode, args=(few_shot, output_dir, force), name=MODES[few_shot])
                 for few_shot in MODES]
    try:
        for process in processes:
            process.start()
        for process in processes:
            process.join()
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join()
    failed = [p.name for p in processes if p.exitcode]
    if failed:
        raise RuntimeError(f"Process sinh SQL dừng giữa chừng: {', '.join(failed)}")


def _run_mode(few_shot: bool, output_dir: Path, force: bool) -> None:
    if not asyncio.run(_collect(few_shot, output_dir, force)):
        raise SystemExit(1)


def _async_client() -> AsyncOpenAI:
    return AsyncOpenAI(api_key=Config.OPENAI_KEY, base_url=Config.OPENAI_URL, timeout=90, max_retries=0)


async def _collect(few_shot: bool, output_dir: Path, force: bool) -> bool:
    """Sinh SQL cho một chế độ prompt; trả về False nếu phải dừng vì lỗi không thể thử lại."""
    mode = MODES[few_shot]
    jobs = {}
    for db_id, queries in load_samples().items():
        for remove_accent in ACCENTS:
            path = output_dir / condition_name(few_shot, remove_accent) / f"{db_id}.json"
            if not force and path.exists():
                print(f"[{mode}] [{ACCENTS[remove_accent]}] db_id={db_id} | đã có {path.name}, bỏ qua", flush=True)
                continue
            jobs[path] = dict(db_id=db_id, remove_accent=remove_accent, queries=queries,
                              results=[None] * len(queries), left=len(queries))
    queue = asyncio.Queue()
    for path, job in jobs.items():
        for index in range(len(job["queries"])):
            queue.put_nowait((path, index))
    total, stop = queue.qsize(), asyncio.Event()
    print(f"[{mode}] bắt đầu: pid={os.getpid()}, {WORKERS} worker, {len(jobs)} file, {total} câu hỏi", flush=True)
    if not total:
        return True

    adapter = TypeAdapter(list[Prediction])
    done = 0

    async def worker() -> None:
        nonlocal done
        while not stop.is_set():
            try:
                path, index = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            job = jobs[path]
            item = job["queries"][index]
            user_input = normalize_text(item.question) if job["remove_accent"] else item.question
            label = f"[{mode}] [{ACCENTS[job['remove_accent']]}] db_id={job['db_id']} index={item.id}"
            started = time.perf_counter()
            predicted = await _predict(client, job["db_id"], user_input, few_shot, stop, label)
            if stop.is_set():
                return
            job["results"][index] = Prediction(id=item.id, question=item.question, user_input=user_input,
                                               query=item.query, predicted=predicted)
            job["left"] -= 1
            done += 1
            status = "OK" if predicted is not None else "LỖI (lưu None)"
            print(f"{label} | {status} {time.perf_counter() - started:.1f}s | {done}/{total}", flush=True)
            if job["left"] == 0:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(adapter.dump_json(job["results"], indent=2) + b"\n")
                print(f"[{mode}] [{ACCENTS[job['remove_accent']]}] db_id={job['db_id']} | đã lưu "
                      f"{path.relative_to(output_dir)}", flush=True)

    async with _async_client() as client:
        await asyncio.gather(*(worker() for _ in range(WORKERS)))
    if stop.is_set():
        print(f"[{mode}] dừng sớm sau {done}/{total} câu; file chưa xong không được lưu, chạy lại sẽ làm tiếp.",
              flush=True)
    else:
        print(f"[{mode}] xong {done}/{total} câu", flush=True)
    return not stop.is_set()


async def _predict(client: AsyncOpenAI, db_id: str, user_input: str, few_shot: bool,
                   stop: asyncio.Event, label: str) -> str | None:
    """Gọi API, thử lại khi gặp lỗi tạm thời; trả về None nếu vẫn lỗi."""
    for attempt in range(1, RETRIES + 1):
        try:
            # user_input đã được bỏ dấu (nếu cần) nên không truyền remove_accent nữa.
            return await generate_sql_async(client, db_id, user_input, few_shot)
        except ValueError as exc:  # Mô hình trả về nội dung không phải JSON {"sql": ...}
            detail = " ".join(str(exc).split())[:160]
            print(f"{label} | trả về sai định dạng: {detail}", flush=True)
            return None
        except OpenAIError as exc:
            status = getattr(exc, "status_code", None)
            if status in FATAL_STATUS or (status == 429 and "per-day" in str(exc).lower()):
                print(f"{label} | lỗi {status}, dừng process: {str(exc)[:200]}", flush=True)
                stop.set()
                return None
            if attempt == RETRIES:
                print(f"{label} | {type(exc).__name__} {status} sau {RETRIES} lần thử", flush=True)
                return None
            delay = (RATE_LIMIT_DELAY if status == 429 else 2 ** (attempt - 1)) + random.random()
            print(f"{label} | {type(exc).__name__} {status}, thử lại lần {attempt + 1} sau {delay:.0f}s", flush=True)
            await asyncio.sleep(delay)
            if stop.is_set():
                return None
    return None


def main() -> None:
    run_predictions()
    from src.evaluate import evaluate  # import trễ: evaluate.py import ngược từ main.py

    evaluate()


if __name__ == "__main__":
    main()
