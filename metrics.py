import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

from sqlglot import exp, parse_one, tokenize
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.scope import traverse_scope
from sqlglot.tokens import TokenType


@lru_cache
def _names(db_id):
    schemas = json.loads((Path(__file__).parent / "sample/schema.json").read_text(encoding="utf8"))
    schema = next(row["sql"] for row in schemas if row["db_id"] == db_id)
    names = {s.casefold() for s in re.findall(r'"([^"]+)"', schema)}
    alternatives = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
    pattern = re.compile(
        r"""'(?:''|[^'])*'|"(?:""|[^"])*"|(?<!\w)(?:%s)(?!\w)""" % alternatives, re.I
    )
    return names, pattern


def normalize_sql(sql: str) -> str:
    return sql.strip().lower()


def _normalize(sql, db_id):
    sql = normalize_sql(sql)
    # Gold uses syllable-level names and double-quoted strings.
    if not db_id:
        return sql
    names, pattern = _names(db_id)

    def replace(match):
        text = match.group()
        if text.startswith("'"):
            return text
        name = text.strip('"').casefold()
        if name in names:
            return '"' + name + '"'
        if sql[match.end():].lstrip().startswith(".") or re.search(r"\bas\s+$", sql[:match.start()]):
            return text
        if text.startswith('"'):
            return "'" + text[1:-1].replace("'", "''") + "'"
        return text

    return pattern.sub(replace, sql)


def _tokens(sql, mask):
    result = []
    tokens = tokenize(sql)
    for i, token in enumerate(tokens):
        kind = token.token_type
        if mask and kind == TokenType.NUMBER and i >= 2 and tokens[i-1].text in ("-", "+"):
            if tokens[i-2].text.lower() in {"=", ">", "<", ">=", "<=", "<>", "!=", "(", ",", "between", "and", "select"}:
                result.pop()
        if kind in (TokenType.STRING, TokenType.NUMBER, TokenType.TRUE, TokenType.FALSE, TokenType.NULL):
            result.append(("value",) if mask else (kind.name, token.text))
        else:
            result.append(("token", token.text.casefold()))
    if result and result[-1] == ("token", ";"):
        result.pop()
    return tuple(result)


def _canonical_tree(sql):
    """Bind aliases to their source positions, including correlated references."""
    tree = parse_one(sql)
    if not isinstance(tree, exp.Query):
        raise ValueError("Expected a query")
    scopes = list(traverse_scope(tree))
    bindings = {}
    for i, scope in enumerate(scopes):
        names = {}
        bindings[scope] = names
        for j, (name, source) in enumerate(scope.references):
            if name in names:
                raise ValueError("Duplicate table alias")
            alias = f"_s{i}_t{j}"
            names[name] = alias
            if isinstance(source.parent, exp.Subquery):
                source = source.parent
            old = source.args.get("alias")
            if old:
                old.set("this", exp.to_identifier(alias))
            else:
                source.set("alias", exp.TableAlias(this=exp.to_identifier(alias)))

    for scope in scopes:
        # A standalone single-table SELECT has no competing table qualifier.
        single = len(scopes) == 1 and len(bindings[scope]) == 1
        for column in scope.find_all(exp.Column):
            if not column.table:
                continue
            owner = scope
            while owner is not None and column.table not in bindings[owner]:
                owner = owner.parent if owner.can_be_correlated else None
            if owner is not None:
                alias = bindings[owner][column.table]
                column.set("table", None if single else exp.to_identifier(alias))
    return tree


def _components(tree):
    parts = {}
    for key, node in tree.args.items():
        if node is None or node is False:
            continue
        label = {"expressions": "select", "from_": "from"}.get(key, key)
        if isinstance(node, (exp.Where, exp.Having)) and isinstance(node.this, exp.And):
            items = list(node.this.flatten())
        elif isinstance(node, exp.Group) and set(node.args) == {"expressions"}:
            items = node.expressions
        else:
            items = node if isinstance(node, list) else [node]
        parts[label] = frozenset(
            _tokens(item.sql() if isinstance(item, exp.Expression) else str(item), False)
            for item in items
        )
    return parts


def evaluate_sql(ai_sql: str, gold_sql: str, db_id: str | None = None) -> dict:
    """Compare normalized tokens and sets of top-level SQL components."""
    pred, gold = (_normalize(sql, db_id) for sql in (ai_sql, gold_sql))
    scores = dict(em=False, em_novalue=False, component=False, clauses={})
    try:
        trees = [_canonical_tree(sql) for sql in (pred, gold)]
        pred, gold = (tree.sql() for tree in trees)
        scores["em"] = _tokens(pred, False) == _tokens(gold, False)
        scores["em_novalue"] = _tokens(pred, True) == _tokens(gold, True)
        left, right = map(_components, trees)
        scores["clauses"] = {k: left.get(k) == right.get(k) for k in left.keys() | right.keys()}
        scores["component"] = left == right
    except (SqlglotError, ValueError):
        scores["parse_error"] = True
    return scores


def report(groups, records, mode):
    print(f"few_shot={mode}")
    print(f"{'db_id':18} {'scored':10} {'EM':17} {'EM-novalue':17} {'Component':17} parse_errors")
    total = Counter()
    hits, attempts = Counter(), Counter()

    def show(name, counts):
        n = counts["scored"]
        cells = [f"{counts[k]}/{n} ({counts[k]/n:.1%})" if n else "N/A"
                 for k in ("em", "em_novalue", "component")]
        print(f"{name:18} {n:3}/{counts['total']:<6} " + " ".join(f"{v:17}" for v in cells),
              counts["parse_error"])

    for group in groups:
        counts = Counter(total=len(group.queries))
        for item in group.queries:
            sql = records.get((group.db_id, item.index))
            if sql is None:
                continue
            result = evaluate_sql(sql, item.query, group.db_id)
            attempts.update(result["clauses"].keys())
            hits.update(result["clauses"])
            counts["scored"] += 1
            counts.update({k: int(v) for k,v in result.items() if k != "clauses"})
        show(group.db_id, counts)
        total.update(counts)
    show("ALL", total)
    print("Clauses:", " ".join(f"{k}={hits[k]}/{attempts[k]}" for k in sorted(attempts)))
