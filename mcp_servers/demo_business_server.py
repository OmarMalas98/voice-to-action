"""Small fictional SYP ledger. Run with python -m mcp_servers.demo_business_server."""

from contextlib import closing
import os
from pathlib import Path
import sqlite3
from typing import Annotated
import unicodedata

from pydantic import Field

DB = Path(os.environ.get("DEMO_DB", "data/demo.sqlite3"))
ACCOUNTS = [(101, "ورشة الياسمين", "دمشق"), (102, "مكتبة القلعة", "حلب"),
            (103, "مخبز النور", "حمص")]
SEARCH_CHARS = str.maketrans("أإآىة٠١٢٣٤٥٦٧٨٩", "ااايه0123456789")


def search_words(value: str) -> list[str]:
    return "".join(
        char if char.isalnum() else " "
        for char in value.translate(SEARCH_CHARS).casefold()
        if not unicodedata.combining(char)
    ).split()


def matches(name: str, city: str, account_id: int, query: str) -> bool:
    words = [word for word in search_words(query) if word != "في"]
    text = " ".join(search_words(f"{name} {city}"))
    city_word = "".join(search_words(city))
    return bool(words) and all(
        word == str(account_id) if word.isdigit() else word in text or word == f"ب{city_word}"
        for word in words
    )


def connect(path: Path):
    connection = sqlite3.connect(path, timeout=5)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    return connection


def initialize(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(connect(path)) as connection, connection:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS accounts (
                id INTEGER PRIMARY KEY, name TEXT NOT NULL, city TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS entries (
                id INTEGER PRIMARY KEY, account_id INTEGER NOT NULL REFERENCES accounts(id),
                amount_syp INTEGER NOT NULL CHECK(amount_syp > 0), note TEXT NOT NULL,
                idempotency_key TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
        """)
        connection.executemany("INSERT OR IGNORE INTO accounts VALUES (?, ?, ?)", ACCOUNTS)


def search_records(query: Annotated[str, Field(min_length=1, max_length=100)],
                   limit: Annotated[int, Field(ge=1, le=10)] = 5) -> dict:
    """ابحث عن الحساب بالاسم، المدينة أو الرقم."""
    query = query.strip()
    if not query:
        return {"accounts": []}
    with closing(connect(DB)) as connection:
        connection.create_function("ledger_matches", 4, matches, deterministic=True)
        rows = connection.execute("""
            SELECT id, name, city FROM accounts
            WHERE ledger_matches(name, city, id, ?)
            ORDER BY id LIMIT ?
        """, (query, limit))
        return {"accounts": [dict(row) for row in rows]}


def get_account_summary(account_id: Annotated[int, Field(gt=0)]) -> dict:
    """اعرض ملخص حساب برقمه وإجمالي القيود بالليرة السورية."""
    with closing(connect(DB)) as connection:
        row = connection.execute("""
            SELECT a.id, a.name, a.city, COUNT(e.id) AS entry_count,
                   COALESCE(SUM(e.amount_syp), 0) AS total_syp
            FROM accounts a LEFT JOIN entries e ON e.account_id = a.id
            WHERE a.id = ? GROUP BY a.id
        """, (account_id,)).fetchone()
    return {"account": dict(row) if row else None}


def create_entry(account_id: Annotated[int, Field(gt=0)],
                 amount_syp: Annotated[int, Field(gt=0, le=1_000_000_000)],
                 note: Annotated[str, Field(min_length=1, max_length=200)],
                 idempotency_key: Annotated[str, Field(min_length=8, max_length=100)]) -> dict:
    """أضف قيداً مالياً لحساب بطلب صريح وبمبلغ موجب بالليرة السورية."""
    if not note.strip():
        raise ValueError("empty note")
    with closing(connect(DB)) as connection, connection:
        connection.execute("""
            INSERT INTO entries (account_id, amount_syp, note, idempotency_key)
            VALUES (?, ?, ?, ?) ON CONFLICT(idempotency_key) DO NOTHING
        """, (account_id, amount_syp, note, idempotency_key))
        row = connection.execute("""
            SELECT id, account_id, amount_syp, note FROM entries WHERE idempotency_key = ?
        """, (idempotency_key,)).fetchone()
        if (row["account_id"], row["amount_syp"], row["note"]) != (account_id, amount_syp, note):
            raise ValueError("idempotency key already identifies a different entry")
        return {"entry": dict(row)}


def main():
    from mcp.server.fastmcp import FastMCP

    initialize(DB)
    server = FastMCP("demo_business")
    for function in (search_records, get_account_summary, create_entry):
        server.add_tool(function)
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
