import os
import re
import sqlite3
from typing import Tuple

import pandas as pd
import psycopg2


DANGEROUS_SQL_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|REPLACE|GRANT|REVOKE|ATTACH|DETACH|PRAGMA)\b",
    re.IGNORECASE,
)


def is_read_only_sql(query: str) -> Tuple[bool, str]:
    """Deterministic defense-in-depth check ensuring a SQL query is read-only."""
    if not query or not query.strip():
        return False, "Empty SQL query."
    stripped = query.strip().rstrip(";").strip()
    if ";" in stripped:
        return False, "Multiple SQL statements are not allowed."
    match = DANGEROUS_SQL_PATTERN.search(stripped)
    if match:
        return False, f"Disallowed SQL keyword detected: {match.group(1).upper()}"
    if not re.match(r"^(SELECT|WITH|EXPLAIN)\b", stripped, re.IGNORECASE):
        return False, "Only SELECT / WITH / EXPLAIN read-only queries are permitted."
    return True, "Query passed deterministic read-only check."


def ensure_sqlite_seeded(sqlite_path: str) -> None:
    """Create and seed a local SQLite database from sample CSVs if tables are missing."""
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    data_dir = os.path.join(project_root, "data")
    csv_tables = ["users", "vehicles", "rides", "payments", "ratings"]

    os.makedirs(os.path.dirname(sqlite_path), exist_ok=True)
    conn = sqlite3.connect(sqlite_path)
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        existing = {row[0] for row in cursor.fetchall()}
        for table in csv_tables:
            if table not in existing:
                csv_path = os.path.join(data_dir, f"{table}.csv")
                if os.path.exists(csv_path):
                    df = pd.read_csv(csv_path)
                    df.to_sql(table, conn, if_exists="replace", index=False)
        conn.commit()
    finally:
        conn.close()


class DatabaseUtil:
    """Unified database utility supporting PostgreSQL with automatic SQLite fallback."""

    def __init__(self, db_config: dict | None = None, sqlite_path: str | None = None):
        self.db_config = db_config or {}
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        self.sqlite_path = sqlite_path or os.path.join(project_root, "data", "data_agent.db")
        self.backend = "postgres"
        self.connection = None

        prefer_sqlite = os.getenv("DB_BACKEND", "").lower() == "sqlite"
        if not prefer_sqlite and self.db_config:
            try:
                self.connection = psycopg2.connect(**self.db_config)
            except Exception as e:
                print(f"PostgreSQL unavailable ({e}); falling back to local SQLite at {self.sqlite_path}.")
                self.connection = None

        if self.connection is None:
            self.backend = "sqlite"
            ensure_sqlite_seeded(self.sqlite_path)
            self.connection = sqlite3.connect(self.sqlite_path)

    @property
    def dialect(self) -> str:
        return "PostgreSQL" if self.backend == "postgres" else "SQLite"

    def schema_details(self, schema_name: str = "public") -> str:
        if self.backend == "sqlite":
            return self._sqlite_schema_details()
        return self._postgres_schema_details(schema_name)

    def _postgres_schema_details(self, schema_name: str) -> str:
        schema_info_context = f"Database Schema: {schema_name} (PostgreSQL)\n"
        cursor = None
        try:
            cursor = self.connection.cursor()
            cursor.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = %s;",
                (schema_name,),
            )
            for (table_name,) in cursor.fetchall():
                schema_info_context += f"\nTable: {table_name}\n"
                cursor.execute(
                    "SELECT column_name, data_type FROM information_schema.columns WHERE table_name = %s;",
                    (table_name,),
                )
                for column_name, data_type in cursor.fetchall():
                    schema_info_context += f"  Column: {column_name}, Data Type: {data_type}\n"
                cursor.execute(f"SELECT * FROM {schema_name}.{table_name} LIMIT 5;")
                schema_info_context += "  Sample Data:\n"
                for row in cursor.fetchall():
                    schema_info_context += f"    {row}\n"
        except Exception as e:
            schema_info_context = f"Error fetching schema details: {e}"
        finally:
            if cursor:
                cursor.close()
        return schema_info_context

    def _sqlite_schema_details(self) -> str:
        schema_info_context = "Database Schema: main (SQLite)\n"
        cursor = None
        try:
            cursor = self.connection.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';")
            for (table_name,) in cursor.fetchall():
                schema_info_context += f"\nTable: {table_name}\n"
                cursor.execute(f"PRAGMA table_info({table_name});")
                for col in cursor.fetchall():
                    schema_info_context += f"  Column: {col[1]}, Data Type: {col[2]}\n"
                cursor.execute(f"SELECT * FROM {table_name} LIMIT 5;")
                schema_info_context += "  Sample Data:\n"
                for row in cursor.fetchall():
                    schema_info_context += f"    {row}\n"
        except Exception as e:
            schema_info_context = f"Error fetching schema details: {e}"
        finally:
            if cursor:
                cursor.close()
        return schema_info_context

    def execute_sql_structured(self, query: str) -> Tuple[bool, str]:
        """Execute a read-only SQL query and return (success, result_or_error)."""
        is_safe, reason = is_read_only_sql(query)
        if not is_safe:
            return False, f"Blocked by read-only guard: {reason}"

        cursor = None
        try:
            cursor = self.connection.cursor()
            cursor.execute(query)
            rows = cursor.fetchall()
            columns = [desc[0] for desc in cursor.description] if cursor.description else []
            if columns:
                df = pd.DataFrame(rows, columns=columns)
                return True, df.to_string(index=False)
            return True, str(rows)
        except Exception as e:
            if self.backend == "postgres":
                self.connection.rollback()
            return False, str(e)
        finally:
            if cursor:
                cursor.close()

    def execute_sql(self, query: str) -> str | None:
        success, output = self.execute_sql_structured(query)
        if not success:
            print(f"Error executing query: {output}")
            return None
        return output

    def close(self) -> None:
        if self.connection:
            self.connection.close()
            self.connection = None
