"""So sánh câu hỏi có dấu với không dấu từ các dự đoán src.main đã lưu.

Chấm EM, EM-NV, component matching; in bảng, lưu summary.json và vẽ biểu đồ vào thư mục image/.
Không gọi API. Chạy riêng: python -m src.evaluate
"""
import json
import math
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pydantic import TypeAdapter
from sqlglot import exp, parse_one, tokenize
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.scope import traverse_scope
from sqlglot.tokens import TokenType

from src.config import Config
from src.extract.extract_schemas import OUTPUT_PATH as SCHEMA_PATH, OutputSchema
from src.main import ACCENTS, CONDITIONS, MODES, OUTPUT_DIR, Prediction, condition_name

ROOT = Path(__file__).resolve().parents[1]
CHART_DIR = ROOT / "image"

METRICS = {"em": "EM", "em_nv": "EM-NV", "component": "Component"}
CLAUSE_ORDER = ["select", "from", "joins", "where", "group", "having", "order", "limit", "distinct",
                "set_op", "set_left", "set_right"]
BOOTSTRAP = 1000
SEED = 0


# ---------------------------------------------------------------- chấm điểm

@lru_cache
def _name_pattern(db_id: str):
    """Tên bảng/cột của db_id và regex bắt chuỗi, tên trong nháy kép hoặc tên trần."""
    schemas = TypeAdapter(list[OutputSchema]).validate_json(SCHEMA_PATH.read_bytes())
    schema = next(item.sql for item in schemas if item.db_id == db_id)
    names = {name.casefold() for name in re.findall(r'"([^"]+)"', schema)}
    alternatives = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
    pattern = re.compile(r"""'(?:''|[^'])*'|"(?:""|[^"])*"|(?<!\w)(?:%s)(?!\w)""" % alternatives, re.I)
    return names, pattern


@lru_cache
def _table_columns(db_id: str) -> dict[str, frozenset[str]]:
    """{tên bảng: tập tên cột} của db_id, lấy từ các câu CREATE TABLE trong data/schemas.json."""
    schemas = TypeAdapter(list[OutputSchema]).validate_json(SCHEMA_PATH.read_bytes())
    schema = next(item.sql for item in schemas if item.db_id == db_id)
    tables = {}
    for table, body in re.findall(r'CREATE TABLE "([^"]+)" \((.*?)\n\);', schema, flags=re.S):
        tables[table.casefold()] = frozenset(
            column.casefold() for column in re.findall(r'^\s*"([^"]+)" \w+', body, flags=re.M)
        )
    return tables


def normalize_sql(sql: str, db_id: str) -> str:
    """Chữ thường, NFC; tên bảng/cột (có nháy hay không) thành "tên"; chuỗi trong nháy kép thành 'chuỗi'.

    SQL chuẩn của ViText2SQL viết tên nhiều âm tiết không có nháy (from tội phạm) và chuỗi
    trong nháy kép, nên cần đưa hai phía về cùng một dạng trước khi so khớp.
    """
    sql = unicodedata.normalize("NFC", sql).strip().rstrip(";").strip().lower()
    names, pattern = _name_pattern(db_id)

    def replace(match: re.Match) -> str:
        text = match.group()
        if text.startswith("'"):
            return text
        name = text.strip('"').casefold()
        if name in names:
            return f'"{name}"'
        # Giữ nguyên alias trong nháy kép (AS "x" hoặc "x".cột).
        if sql[match.end():].lstrip().startswith(".") or re.search(r"\bas\s+$", sql[:match.start()]):
            return text
        if text.startswith('"'):
            return "'" + text[1:-1].replace("'", "''") + "'"
        return text

    return pattern.sub(replace, sql)


def _tokens(sql: str, mask_values: bool) -> tuple:
    """Danh sách token; tên trong nháy đã bỏ nháy. mask_values=True thay mọi chuỗi/số bằng <v>.

    Bỏ từ khoá ASC vì đó là thứ tự mặc định: ORDER BY x và ORDER BY x ASC là một.
    """
    result = []
    tokens = tokenize(sql)
    for i, token in enumerate(tokens):
        kind = token.token_type
        if kind == TokenType.ASC:
            continue
        # Số âm: gộp dấu trừ vào giá trị khi che giá trị.
        if mask_values and kind == TokenType.NUMBER and i >= 2 and tokens[i - 1].text in ("-", "+"):
            if tokens[i - 2].text.lower() in {"=", ">", "<", ">=", "<=", "<>", "!=", "(", ",", "between", "and", "select"}:
                result.pop()
        if kind in (TokenType.STRING, TokenType.NUMBER):
            result.append("<v>" if mask_values else f"{kind.name}:{token.text}")
        else:
            result.append(token.text.casefold())
    return tuple(result)


def _qualify_columns(scopes: list, db_id: str) -> None:
    """Gắn tên bảng cho cột không ghi bảng, nếu đúng một bảng trong phạm vi đó có cột ấy.

    SQL chuẩn hay viết "select tên ... from giảng viên as t1 join giảng dạy as t2", còn mô hình
    viết t1."tên"; sau bước này hai cách viết thành một. Cột có ở nhiều bảng (như "id") giữ nguyên.
    """
    columns_of = _table_columns(db_id)
    for scope in scopes:
        tables = [(name, source) for name, source in scope.references if isinstance(source, exp.Table)]
        for column in scope.columns:
            if column.table:
                continue
            owners = [name for name, source in tables
                      if column.name.casefold() in columns_of.get(source.name.casefold(), frozenset())]
            if len(owners) == 1:
                column.set("table", exp.to_identifier(owners[0]))


def _canonical_tree(sql: str, db_id: str) -> exp.Query:
    """Gắn tên bảng cho cột rồi đổi alias bảng về tên theo vị trí để t1/t2 hay tên khác đều so được."""
    tree = parse_one(sql)
    if not isinstance(tree, exp.Query):
        raise ValueError("Không phải truy vấn SELECT")
    scopes = list(traverse_scope(tree))
    _qualify_columns(scopes, db_id)
    bindings = {}
    for i, scope in enumerate(scopes):
        names = bindings[scope] = {}
        for j, (name, source) in enumerate(scope.references):
            if name in names:
                raise ValueError("Alias bảng bị trùng")
            alias = names[name] = f"_s{i}_t{j}"
            if isinstance(source.parent, exp.Subquery):
                source = source.parent
            old = source.args.get("alias")
            if old:
                old.set("this", exp.to_identifier(alias))
            else:
                source.set("alias", exp.TableAlias(this=exp.to_identifier(alias)))
    for scope in scopes:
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


def _components(tree: exp.Query) -> dict[str, frozenset]:
    """Tách các mệnh đề cấp cao; mỗi mệnh đề là một tập phần tử nên không phụ thuộc thứ tự.

    Mọi chuỗi và số được thay bằng <v> như Exact Match của Spider (không chấm giá trị), vì giá trị
    trong SQL chuẩn của ViText2SQL vẫn là tiếng Anh trong khi câu hỏi là tiếng Việt.
    """
    parts = {}
    set_operation = isinstance(tree, exp.SetOperation)
    if set_operation:
        parts["set_op"] = frozenset({(type(tree).__name__.lower(), bool(tree.args.get("distinct")))})
    for key, node in tree.args.items():
        if node is None or node is False or (set_operation and key == "distinct"):
            continue
        label = {"expressions": "select", "from_": "from"}.get(key, key)
        if set_operation:
            label = {"this": "set_left", "expression": "set_right"}.get(label, label)
        if isinstance(node, (exp.Where, exp.Having)) and isinstance(node.this, exp.And):
            items = list(node.this.flatten())
        elif isinstance(node, exp.Group) and set(node.args) == {"expressions"}:
            items = node.expressions
        else:
            items = node if isinstance(node, list) else [node]
        parts[label] = frozenset(
            _tokens(item.sql() if isinstance(item, exp.Expression) else str(item), True) for item in items
        )
    return parts


def score_sql(predicted: str | None, gold: str, db_id: str) -> dict:
    """EM, EM-NV (so token sau chuẩn hoá) và component matching.

    Component so tập mệnh đề sau khi gắn tên bảng cho cột, đổi alias về tên chung và che giá trị.
    """
    gold_sql = normalize_sql(gold, db_id)
    gold_parts = _components(_canonical_tree(gold_sql, db_id))
    scores = dict(em=False, em_nv=False, component=False, parse_error=False, failed=predicted is None,
                  clauses={key: False for key in gold_parts})
    if predicted is None:
        return scores
    pred_sql = normalize_sql(predicted, db_id)
    scores["em"] = _tokens(pred_sql, False) == _tokens(gold_sql, False)
    scores["em_nv"] = _tokens(pred_sql, True) == _tokens(gold_sql, True)
    try:
        pred_parts = _components(_canonical_tree(pred_sql, db_id))
    except (SqlglotError, ValueError):
        scores["parse_error"] = True
        return scores
    scores["clauses"] = {key: pred_parts.get(key) == gold_parts.get(key) for key in pred_parts.keys() | gold_parts.keys()}
    scores["component"] = pred_parts == gold_parts
    return scores


# ---------------------------------------------------------------- thống kê

def bootstrap_ci(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """Khoảng tin cậy 95% của tỷ lệ đúng bằng bootstrap."""
    if len(values) == 0:
        return (math.nan, math.nan)
    means = rng.choice(values, size=(BOOTSTRAP, len(values)), replace=True).mean(axis=1)
    return tuple(float(x) for x in np.percentile(means, [2.5, 97.5]))


def mcnemar_exact(b: int, c: int) -> float:
    """p-value hai phía của kiểm định McNemar chính xác (b, c là số cặp bất đồng)."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def holm(p_values: list[float]) -> list[float]:
    order = sorted(range(len(p_values)), key=p_values.__getitem__)
    adjusted, running = [0.0] * len(p_values), 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def load_scores(output_dir: Path = OUTPUT_DIR) -> list[dict]:
    """Đọc dự đoán đã lưu và chấm từng câu."""
    adapter = TypeAdapter(list[Prediction])
    rows = []
    for few_shot, remove_accent in CONDITIONS:
        folder = output_dir / condition_name(few_shot, remove_accent)
        for path in sorted(folder.glob("*.json")):
            db_id = path.stem
            for item in adapter.validate_json(path.read_bytes()):
                rows.append(dict(db_id=db_id, id=item.id, few_shot=few_shot, remove_accent=remove_accent,
                                 **score_sql(item.predicted, item.query, db_id)))
    if not rows:
        raise FileNotFoundError(f"Không có dự đoán nào trong {output_dir}")
    return rows


def summarize(rows: list[dict]) -> dict:
    rng = np.random.default_rng(SEED)
    conditions, by_db, clauses, tests = [], [], [], []
    for few_shot, remove_accent in CONDITIONS:
        subset = [r for r in rows if r["few_shot"] == few_shot and r["remove_accent"] == remove_accent]
        if not subset:
            continue
        entry = dict(mode=MODES[few_shot], accent=ACCENTS[remove_accent], n=len(subset),
                     failed=sum(r["failed"] for r in subset), parse_error=sum(r["parse_error"] for r in subset))
        for key in METRICS:
            values = np.array([r[key] for r in subset], dtype=float)
            entry[key] = float(values.mean())
            entry[f"{key}_ci"] = bootstrap_ci(values, rng)
        conditions.append(entry)
        for db_id in dict.fromkeys(r["db_id"] for r in subset):
            part = [r for r in subset if r["db_id"] == db_id]
            by_db.append(dict(mode=MODES[few_shot], accent=ACCENTS[remove_accent], db_id=db_id, n=len(part),
                              **{key: float(np.mean([r[key] for r in part])) for key in METRICS}))
        hits, attempts = {}, {}
        for r in subset:
            for key, ok in r["clauses"].items():
                attempts[key] = attempts.get(key, 0) + 1
                hits[key] = hits.get(key, 0) + ok
        for key in sorted(attempts, key=lambda k: (CLAUSE_ORDER + [k]).index(k)):
            clauses.append(dict(mode=MODES[few_shot], accent=ACCENTS[remove_accent], clause=key,
                                n=attempts[key], accuracy=hits[key] / attempts[key]))

    # McNemar: cùng câu hỏi, có dấu so với không dấu, mỗi chế độ prompt; Holm trong từng chỉ số.
    for key in METRICS:
        group = []
        for few_shot in (False, True):
            pairs = {}
            for r in rows:
                if r["few_shot"] == few_shot:
                    pairs.setdefault((r["db_id"], r["id"]), {})[r["remove_accent"]] = r[key]
            paired = [(p[False], p[True]) for p in pairs.values() if len(p) == 2]
            if not paired:
                continue
            outcome = dict(both=sum(a and b for a, b in paired), only_accent=sum(a and not b for a, b in paired),
                           only_no_accent=sum(b and not a for a, b in paired),
                           neither=sum(not a and not b for a, b in paired))
            group.append(dict(metric=METRICS[key], mode=MODES[few_shot], n_pairs=len(paired), **outcome,
                              diff_pp=100 * (outcome["only_accent"] - outcome["only_no_accent"]) / len(paired),
                              p_value=mcnemar_exact(outcome["only_accent"], outcome["only_no_accent"])))
        for test, adjusted in zip(group, holm([t["p_value"] for t in group])):
            test["p_holm"] = adjusted
        tests.extend(group)
    return dict(model=Config.OPENAI_MODEL, conditions=conditions, by_db=by_db, clauses=clauses, mcnemar=tests)


def print_summary(summary: dict) -> None:
    print(f"\nMô hình: {summary['model']}")
    print(f"{'Chế độ':10} {'Câu hỏi':10} {'n':>4} {'lỗi':>4} " + " ".join(f"{m:>20}" for m in METRICS.values()))
    for c in summary["conditions"]:
        cells = [f"{c[k]:6.1%} [{c[k + '_ci'][0]:5.1%}–{c[k + '_ci'][1]:5.1%}]" for k in METRICS]
        print(f"{c['mode']:10} {c['accent']:10} {c['n']:4} {c['failed']:4} " + " ".join(f"{x:>20}" for x in cells))
    print("\nMcNemar (có dấu so với không dấu, hiệu chỉnh Holm trong từng chỉ số):")
    for t in summary["mcnemar"]:
        print(f"  {t['metric']:9} {t['mode']:9} cặp={t['n_pairs']:3} chỉ có dấu đúng={t['only_accent']:3} "
              f"chỉ không dấu đúng={t['only_no_accent']:3} chênh={t['diff_pp']:+5.1f} điểm % "
              f"p={t['p_value']:.4f} p_holm={t['p_holm']:.4f}")


# ---------------------------------------------------------------- biểu đồ

COLORS = {"Có dấu": "#257de0", "Không dấu": "#f47230"}
OUTCOME_COLORS = {"Cả hai đúng": "#00b894", "Chỉ có dấu đúng": "#257de0",
                  "Chỉ không dấu đúng": "#f47230", "Cả hai sai": "#d9d9d9"}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax, axis: str = "y") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, length=0)
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _percent_axis(axis) -> None:
    axis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))


def _grouped_bars(ax, groups: list[str], values: dict[str, list[float]], errors: dict | None = None) -> None:
    """Cột nhóm: mỗi nhóm một cặp Có dấu / Không dấu, nhãn số trên đầu cột."""
    x, width = np.arange(len(groups)), 0.36
    for k, accent in enumerate(COLORS):
        heights = values[accent]
        pos = x + (k - 0.5) * width
        bars = ax.bar(pos, heights, width, color=COLORS[accent], edgecolor="white", linewidth=2, label=accent)
        if errors:
            ax.errorbar(pos, heights, yerr=errors[accent], fmt="none", ecolor=TEXT_2, elinewidth=1, capsize=3)
        tops = np.add(heights, errors[accent][1]) if errors else heights
        for bar, top, h in zip(bars, tops, heights):
            ax.text(bar.get_x() + bar.get_width() / 2, top + 0.015, f"{h:.0%}", ha="center", va="bottom",
                    fontsize=8, color=TEXT)
    ax.set_xticks(x, groups)
    ax.set_ylim(0, 1.08)
    _percent_axis(ax.yaxis)
    _style(ax)


def plot_overall(summary: dict, path: Path) -> None:
    modes = [m for m in MODES.values() if any(c["mode"] == m for c in summary["conditions"])]
    fig, axes = plt.subplots(1, len(METRICS), figsize=(12, 4.2), sharey=True)
    for ax, (key, label) in zip(axes, METRICS.items()):
        values, errors = {}, {}
        for accent in COLORS:
            rows = [next(c for c in summary["conditions"] if c["mode"] == m and c["accent"] == accent) for m in modes]
            values[accent] = [r[key] for r in rows]
            errors[accent] = np.array([[r[key] - r[f"{key}_ci"][0] for r in rows],
                                       [r[f"{key}_ci"][1] - r[key] for r in rows]])
        _grouped_bars(ax, modes, values, errors)
        ax.set_title(label, color=TEXT, fontsize=11, loc="left")
    axes[0].legend(frameon=False, loc="upper left", labelcolor=TEXT)
    fig.suptitle("Độ chính xác theo dạng câu hỏi (thanh lỗi: khoảng tin cậy 95%, bootstrap)",
                 color=TEXT, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_by_db(summary: dict, path: Path, metric: str = "em_nv") -> None:
    """Dumbbell: mỗi CSDL một hàng, chấm Có dấu và Không dấu nối bằng đường xám."""
    modes = [m for m in MODES.values() if any(r["mode"] == m for r in summary["by_db"])]
    db_ids = list(dict.fromkeys(r["db_id"] for r in summary["by_db"]))
    fig, axes = plt.subplots(1, len(modes), figsize=(11, 1.2 + 0.7 * len(db_ids)), sharey=True, squeeze=False)
    for ax, mode in zip(axes[0], modes):
        for y, db_id in enumerate(db_ids):
            vals = {r["accent"]: r[metric] for r in summary["by_db"] if r["mode"] == mode and r["db_id"] == db_id}
            if len(vals) < 2:
                continue
            ax.plot([vals["Có dấu"], vals["Không dấu"]], [y, y], color="#c4c4c4", linewidth=2, zorder=1)
            hi, lo = sorted(vals, key=vals.get, reverse=True)
            for accent, value in vals.items():
                ax.scatter(value, y, s=70, color=COLORS[accent], edgecolor="white", linewidth=2, zorder=2,
                           label=accent if y == 0 else None)
                if vals[hi] == vals[lo] and accent == lo:
                    continue
                right = accent == hi
                ax.annotate(f"{value:.0%}", (value, y), xytext=(9 if right else -9, 0), textcoords="offset points",
                            ha="left" if right else "right", va="center", fontsize=8, color=TEXT)
        ax.set_title(mode, color=TEXT, fontsize=11, loc="left")
        ax.set_xlim(-0.08, 1.08)
        _percent_axis(ax.xaxis)
        _style(ax, axis="x")
    axes[0][0].set_yticks(range(len(db_ids)), db_ids)
    axes[0][0].invert_yaxis()
    axes[0][0].legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.08), ncol=2, labelcolor=TEXT)
    fig.suptitle(f"{METRICS[metric]} theo CSDL", color=TEXT, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_paired(summary: dict, path: Path, metric: str = "EM-NV") -> None:
    """Thanh chồng 100%: kết quả ghép cặp từng câu hỏi (bảng McNemar)."""
    tests = [t for t in summary["mcnemar"] if t["metric"] == metric]
    keys = dict(zip(OUTCOME_COLORS, ("both", "only_accent", "only_no_accent", "neither")))
    fig, ax = plt.subplots(figsize=(10, 1.6 + 0.6 * len(tests)))
    for y, t in enumerate(tests):
        left = 0.0
        for label, key in keys.items():
            share = t[key] / t["n_pairs"]
            ax.barh(y, share, left=left, height=0.55, color=OUTCOME_COLORS[label], edgecolor="white",
                    linewidth=2, label=label if y == 0 else None)
            if share >= 0.05:
                ax.text(left + share / 2, y, f"{share:.0%}", ha="center", va="center", fontsize=8, color=TEXT)
            left += share
        p_text = "< 0.001" if t["p_holm"] < 0.001 else f"= {t['p_holm']:.3f}"
        ax.text(1.01, y, f"p_holm {p_text}", va="center", fontsize=8, color=TEXT_2)
    ax.set_yticks(range(len(tests)), [f"{t['mode']} (n={t['n_pairs']})" for t in tests])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    _percent_axis(ax.xaxis)
    _style(ax, axis="x")
    ax.legend(frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.02), labelcolor=TEXT, fontsize=9)
    fig.suptitle(f"Kết quả ghép cặp từng câu hỏi theo {metric}", color=TEXT, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_clauses(summary: dict, path: Path) -> None:
    """Tỷ lệ đúng từng mệnh đề SQL: cho biết mất dấu làm sai phần nào của truy vấn."""
    modes = [m for m in MODES.values() if any(r["mode"] == m for r in summary["clauses"])]
    fig, axes = plt.subplots(len(modes), 1, figsize=(11, 3.4 * len(modes)), squeeze=False)
    for ax, mode in zip(axes[:, 0], modes):
        rows = [r for r in summary["clauses"] if r["mode"] == mode]
        names = list(dict.fromkeys(r["clause"] for r in rows))
        values = {accent: [next((r["accuracy"] for r in rows if r["clause"] == c and r["accent"] == accent), 0.0)
                           for c in names] for accent in COLORS}
        _grouped_bars(ax, names, values)
        ax.set_title(mode, color=TEXT, fontsize=11, loc="left")
    axes[0, 0].legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.1), ncol=2, labelcolor=TEXT)
    fig.suptitle("Tỷ lệ đúng theo mệnh đề SQL", color=TEXT, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- điểm vào

def evaluate(output_dir: Path = OUTPUT_DIR, chart_dir: Path = CHART_DIR) -> dict:
    """Chấm các dự đoán đã lưu, in bảng, lưu summary.json và 4 biểu đồ PNG."""
    summary = summarize(load_scores(output_dir))
    print_summary(summary)
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    chart_dir.mkdir(parents=True, exist_ok=True)
    charts = {
        "accent_overall.png": plot_overall,
        "accent_by_db.png": plot_by_db,
        "accent_paired.png": plot_paired,
        "accent_clauses.png": plot_clauses,
    }
    for name, plot in charts.items():
        plot(summary, chart_dir / name)
    print(f"\nĐã lưu {output_dir / 'summary.json'} và {len(charts)} biểu đồ trong {chart_dir}")
    return summary


if __name__ == "__main__":
    evaluate()
