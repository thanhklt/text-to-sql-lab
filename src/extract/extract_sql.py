import json
from pathlib import Path

from pydantic import BaseModel, TypeAdapter

from src.config import Config

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "ViText2SQL/data/syllable-level"
OUTPUT_DIR = ROOT / "data/sample"
SPLITS = ("train", "dev", "test")


class Query(BaseModel):
    id: int
    question: str
    query: str


def extract_sql(db_id: str, n: int = -1) -> list[Query]:
    """Return the first n question–SQL pairs of db_id (all of them when n == -1)."""
    if n < -1:
        raise ValueError("n must be -1 (all) or a non-negative number")
    queries: list[Query] = []
    for split in SPLITS:
        rows = json.loads((DATA_DIR / f"{split}.json").read_text(encoding="utf-8"))
        for row in rows:
            if row["db_id"] != db_id:
                continue
            if len(queries) == n:
                return queries
            queries.append(Query(id=len(queries), question=row["question"], query=row["query"]))
    if not queries and n != 0:
        raise ValueError(f"No queries found for db_id: {db_id}")
    return queries


def output_path(db_id: str) -> Path:
    return OUTPUT_DIR / f"{db_id}.json"


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    adapter = TypeAdapter(list[Query])
    for db_id in Config.DB_IDS:
        queries = extract_sql(db_id)
        path = output_path(db_id)
        path.write_bytes(adapter.dump_json(queries, indent=2) + b"\n")
        print(f"Wrote {len(queries)} queries to {path}")


if __name__ == "__main__":
    main()
