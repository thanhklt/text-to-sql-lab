import json
from pathlib import Path

from pydantic import BaseModel, TypeAdapter

from src.config import Config

ROOT = Path(__file__).resolve().parents[2]
TABLES_PATH = ROOT / "ViText2SQL/data/syllable-level/tables.json"
OUTPUT_PATH = ROOT / "data/schemas.json"
SQL_TYPES = {"number": "NUMERIC", "text": "TEXT", "time": "DATETIME", "boolean": "BOOLEAN", "others": "BLOB"}


class OutputSchema(BaseModel):
    db_id: str
    sql: str


def quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def format_schema(db: dict) -> str:
    tables = [quote(name) for name in db["table_names_original"]]
    # Keep the wildcard at index 0 so key indices still match the JSON.
    columns = [(tid, quote(name)) for tid, name in db["column_names_original"]]
    statements = []
    for tid, table in enumerate(tables):
        lines = [
            f"{name} {SQL_TYPES[db['column_types'][i]]}"
            for i, (owner, name) in enumerate(columns)
            if owner == tid
        ]
        keys = [columns[i][1] for i in db["primary_keys"] if columns[i][0] == tid]
        if keys:
            lines.append(f"PRIMARY KEY ({', '.join(keys)})")
        for src, dst in db["foreign_keys"]:
            owner, name = columns[src]
            if owner == tid:
                target, ref = columns[dst]
                lines.append(f"FOREIGN KEY ({name}) REFERENCES {tables[target]} ({ref})")
        body = ",\n    ".join(lines)
        statements.append(f"CREATE TABLE {table} (\n    {body}\n);")
    return f"-- db_id: {db['db_id']}\n" + "\n\n".join(statements)


def extract_schemas(db_ids: list[str] = Config.DB_IDS) -> list[OutputSchema]:
    """Build one CREATE TABLE script per database, in the order of db_ids."""
    databases = json.loads(TABLES_PATH.read_text(encoding="utf-8"))
    by_id = {db["db_id"]: db for db in databases}
    missing = [key for key in db_ids if key not in by_id]
    if missing:
        raise ValueError(f"Unknown db_id: {', '.join(missing)}")
    return [OutputSchema(db_id=key, sql=format_schema(by_id[key])) for key in db_ids]


def main() -> None:
    data = TypeAdapter(list[OutputSchema]).dump_json(extract_schemas(), indent=2)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_bytes(data + b"\n")
    print(f"Wrote {len(Config.DB_IDS)} schemas to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
