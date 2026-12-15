import json

from pydantic import BaseModel, TypeAdapter

if __package__:
    from .db_id import DB_IDS
    from .paths import DATA_DIR, ROOT
else:
    from db_id import DB_IDS
    from paths import DATA_DIR, ROOT

OUTPUT_PATH = ROOT / "sample/sql.json"

class Query(BaseModel):
    index: int
    question: str
    query: str

class OutputQuery(BaseModel):
    db_id: str
    queries: list[Query]


def extract_sql() -> list[OutputQuery]:
    """Group question–SQL pairs by database, preserving order and duplicates."""
    grouped = {db_id: [] for db_id in DB_IDS}
    for split in ("train", "dev", "test"):
        path = DATA_DIR / f"{split}.json"
        for row in json.loads(path.read_text(encoding="utf-8")):
            db_id = row["db_id"]
            if db_id in grouped:
                queries = grouped[db_id]
                queries.append(Query(index=len(queries), question=row["question"], query=row["query"]))

    missing = [db_id for db_id, queries in grouped.items() if not queries]
    if missing:
        raise ValueError(f"No queries found for db_id: {', '.join(missing)}")
    return [
        OutputQuery(db_id=db_id, queries=queries)
        for db_id, queries in grouped.items()
    ]


if __name__ == "__main__":
    data = TypeAdapter(list[OutputQuery]).dump_json(extract_sql(), indent=2)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_bytes(data + b"\n")
