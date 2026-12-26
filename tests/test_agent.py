import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Models.schema import AgentSchema, DataAgentSchema, JudgeSchema, RouterSchema
from agents.sql_analyst import _clean_sql, execution_retry_edge, is_safe_sql_edge
from utils.database import DatabaseUtil, is_read_only_sql
from utils.etl_tools import ETLTools


@pytest.mark.parametrize(
    "query,expected",
    [
        ("SELECT * FROM users LIMIT 10;", True),
        ("WITH top_rides AS (SELECT * FROM rides) SELECT * FROM top_rides;", True),
        ("DROP TABLE users;", False),
        ("DELETE FROM payments WHERE payment_id = 1;", False),
        ("INSERT INTO users VALUES (999, 'a', 'b', 'c@d.com', '', '', '', 'rider', '2026-01-01', 1);", False),
        ("UPDATE rides SET fare = 0;", False),
        ("ALTER TABLE users ADD COLUMN x TEXT;", False),
        ("SELECT * FROM users; DROP TABLE users;", False),
        ("", False),
    ],
)
def test_read_only_sql_guard(query, expected):
    is_safe, _ = is_read_only_sql(query)
    assert is_safe is expected


def test_clean_sql_strips_markdown_fences():
    raw = "```sql\nSELECT * FROM users LIMIT 5;\n```"
    assert _clean_sql(raw) == "SELECT * FROM users LIMIT 5;"


def test_sqlite_fallback_auto_seeds_and_queries(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_BACKEND", "sqlite")
    db_path = str(tmp_path / "test_agent.db")
    db = DatabaseUtil(sqlite_path=db_path)
    try:
        assert db.dialect == "SQLite"
        schema = db.schema_details()
        assert "Table: users" in schema
        assert "Table: rides" in schema

        ok, res = db.execute_sql_structured("SELECT COUNT(*) AS cnt FROM users;")
        assert ok is True
        assert "cnt" in res

        ok_bad, err = db.execute_sql_structured("SELECT non_existent_col FROM users;")
        assert ok_bad is False
        assert "no such column" in err.lower()

        ok_blocked, block_msg = db.execute_sql_structured("DROP TABLE users;")
        assert ok_blocked is False
        assert "blocked" in block_msg.lower()
    finally:
        db.close()


def test_sql_retry_edge_logic():
    state_retry = AgentSchema(user_question="q", execution_error="syntax error", retry_count=1, max_retries=2)
    assert execution_retry_edge(state_retry) == "generate_sql"

    state_exhausted = AgentSchema(user_question="q", execution_error="syntax error", retry_count=3, max_retries=2)
    assert execution_retry_edge(state_exhausted) == "represent_final_answer"

    state_ok = AgentSchema(user_question="q", execution_error="", retry_count=0, max_retries=2)
    assert execution_retry_edge(state_ok) == "represent_final_answer"


def test_is_safe_sql_edge():
    assert is_safe_sql_edge(AgentSchema(user_question="q", is_safe="Yes")) == "execute_sql"
    assert is_safe_sql_edge(AgentSchema(user_question="q", is_safe="No")) == "canceled_sql"


def test_etl_execute_code_captures_stdout():
    etl = ETLTools()
    out = etl.execute_code("print(2 + 3)")
    assert "Code executed successfully" in out
    assert "5" in out


def test_schemas_import_cleanly():
    assert RouterSchema(answer="sql", comments="ok").answer == "sql"
    assert JudgeSchema(answer="Yes", comments="safe").answer == "Yes"
    assert DataAgentSchema(route_response="etl").route_response == "etl"
