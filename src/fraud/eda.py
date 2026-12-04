"""Run the SQL EDA (sql/eda.sql) with DuckDB and write reports/eda.md.

Usage: python -m fraud.eda
"""
import re
from pathlib import Path

import duckdb
import pandas as pd

from fraud.config import DATA_PATH, REPORT_DIR, SQL_PATH

_NAME = re.compile(r"^--\s*name:\s*(\w+)\s*$", re.MULTILINE)


def parse_queries(sql_text: str) -> list[tuple[str, str]]:
    """Split a file into (name, query) pairs on `-- name: <name>` lines."""
    parts = _NAME.split(sql_text)
    # parts = [preamble, name1, body1, name2, body2, ...]
    return [(parts[i], parts[i + 1].strip()) for i in range(1, len(parts), 2)]


def run_eda(csv_path: Path, sql_path: Path) -> list[tuple[str, pd.DataFrame]]:
    con = duckdb.connect()
    # Views cannot take prepared parameters, so quote the path literally.
    path = str(csv_path).replace("'", "''")
    con.execute(f"CREATE VIEW tx AS SELECT * FROM read_csv_auto('{path}')")
    queries = parse_queries(Path(sql_path).read_text(encoding="utf-8"))
    return [(name, con.execute(query).df()) for name, query in queries]


def write_report(results: list[tuple[str, pd.DataFrame]], out_path: Path) -> None:
    lines = ["# EDA (SQL / DuckDB)", "", "Queries: `sql/eda.sql`.", ""]
    for name, frame in results:
        lines += [f"## {name}", "", frame.to_markdown(index=False), ""]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    out = REPORT_DIR / "eda.md"
    write_report(run_eda(DATA_PATH, SQL_PATH), out)
    print(f"wrote {out}")
