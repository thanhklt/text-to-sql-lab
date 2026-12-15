import unicodedata
from difflib import SequenceMatcher

from functools import lru_cache
from openai import AsyncOpenAI, OpenAI
from pydantic import BaseModel, Field, TypeAdapter

from config import Config
from extract.extract_schemas import OUTPUT_PATH as SCHEMA_PATH, OutputSchema
from extract.extract_sql import OUTPUT_PATH as SQL_PATH, OutputQuery as QueryGroup, Query


class InputQuery(BaseModel):
    meta_prompt: str
    schema_sql: str = Field(alias="schema")
    user_query: str # Người dùng truy vấn bằng ngôn ngữ tự nhiên

class OutputQuery(BaseModel):
    sql: str # Câu sql

META_PROMPT = """
Viết một truy vấn SELECT trả lời câu hỏi của người dùng.
Chỉ dùng bảng và cột trong schema. Giữ nguyên tên bảng, tên cột và đặt
các tên này trong dấu nháy kép.

Quy tắc đặt bí danh (alias):
- Khi truy vấn nhiều bảng, dùng AS t1 cho bảng đầu tiên trong FROM,
  AS t2 cho bảng JOIN đầu tiên, AS t3 cho bảng JOIN tiếp theo và cứ thế
  theo thứ tự xuất hiện. Dùng chữ thường và không đặt alias trong dấu nháy.
- Khi một bảng xuất hiện nhiều lần (SELF JOIN), mỗi lần dùng một alias riêng.
- Khi đã đặt alias, dùng alias đó cho mọi tham chiếu cột của bảng trong
  tất cả các mệnh đề, ví dụ t1."id". Giữ nguyên COUNT(*).
- Với một bảng, bỏ qua alias nếu không cần phân biệt phạm vi. Trong truy vấn
  con tương quan, tránh dùng lại alias của bảng ngoài cần tham chiếu.

Chỉ trả về một đối tượng JSON có trường "sql" chứa câu SQL, không dùng Markdown.
""".strip()


def remove_accent(user_input: str) -> str:
    """Bỏ dấu tiếng Việt, giữ nguyên chữ hoa, chữ thường và dấu câu."""
    text = unicodedata.normalize("NFD", user_input.translate(str.maketrans("đĐ", "dD")))
    return "".join(c for c in text if not unicodedata.combining(c))


EXAMPLE_DB = "college_2"


@lru_cache
def _example_pool():
    groups = TypeAdapter(list[QueryGroup]).validate_json(SQL_PATH.read_bytes())
    return next(group.queries for group in groups if group.db_id == EXAMPLE_DB)


@lru_cache(maxsize=512)
def _examples(user_input: str) -> list[Query]:
    def normalize(text: str) -> str:
        return " ".join(remove_accent(text).casefold().split()).rstrip(" ?.!")

    target = normalize(user_input)
    ranked = sorted(
        _example_pool(),
        key=lambda q: SequenceMatcher(None, normalize(q.question), target).ratio(),
        reverse=True,
    )
    examples = {}
    for item in ranked:
        if normalize(item.question) != target:
            examples.setdefault(item.query, item)
        if len(examples) == 3:
            break
    return list(examples.values())


def _messages(db_id: str, user_input: str, few_shot: bool):
    """Generate SQL for a single database from sample/schema.json."""
    if not isinstance(db_id, str) or not db_id.strip():
        raise ValueError("db_id phải là một chuỗi không rỗng.")
    db_id = db_id.strip()
    if not user_input.strip():
        raise ValueError("Câu hỏi không được để trống.")

    schemas = TypeAdapter(list[OutputSchema]).validate_json(SCHEMA_PATH.read_bytes())
    schema = next((item.sql for item in schemas if item.db_id == db_id), None)
    if schema is None:
        raise ValueError(f"Không tìm thấy schema cho: {db_id}")

    request = InputQuery(
        meta_prompt=META_PROMPT,
        schema=schema,
        user_query=user_input.strip(),
    )
    system = f"{request.meta_prompt}\n\n{request.schema_sql}"
    examples = _examples(request.user_query) if few_shot else []
    if examples:
        system += (
            "\nCác ví dụ từ college_2 chỉ minh họa cách viết SQL. "
            "Với câu hỏi cuối, chỉ dùng bảng và cột trong schema đích bên trên."
        )
    messages = [{"role": "system", "content": system}]
    for example in examples:
        messages.extend([
            {"role": "user", "content": example.question},
            {"role": "assistant", "content": OutputQuery(sql=example.query).model_dump_json()},
        ])
    messages.append({"role": "user", "content": request.user_query})
    return messages


def _params(db_id, user_input, few_shot):
    return dict(model=Config.OPENAI_MODEL, messages=_messages(db_id, user_input, few_shot),
                response_format={"type": "json_object"})


def generate_sql(db_id: str, user_input: str, few_shot: bool = False) -> str:
    with OpenAI(api_key=Config.OPENAI_KEY, base_url=Config.OPENAI_URL, timeout=90) as client:
        return _parse(client.chat.completions.create(**_params(db_id, user_input, few_shot)))


async def generate_sql_async(client: AsyncOpenAI, db_id: str, user_input: str, few_shot=False) -> str:
    response = await client.chat.completions.create(**_params(db_id, user_input, few_shot))
    return _parse(response)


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
