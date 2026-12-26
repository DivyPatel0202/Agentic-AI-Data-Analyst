# Multi-Agent Data & ETL System

A LangGraph-based multi-agent system that routes natural-language data requests to either a **SQL Analyst** (PostgreSQL / SQLite) or an **ETL Analyst** (REST API extraction and Pandas transformations).

## Architecture

```
User Query
    │
    ▼
Data Agent (Router)
    ├── "sql" ──► SQL Analyst Agent
    │               ├── Question curation (fast model)
    │               ├── Live schema & sample-row context
    │               ├── SQL generation (reasoning model)
    │               ├── Read-only guard + LLM-as-a-Judge safety check
    │               ├── Query execution with self-correction retry loop (max 2)
    │               └── Natural-language summary
    │
    └── "etl" ──► ETL Analyst Agent (ReAct tool loop)
                    ├── extract_load_tool (REST API -> CSV / JSON / Parquet)
                    └── transform_load_tool (Pandas code generation & execution)
```

## Key Engineering Features

- **Two-Tier Groq LLM Routing (`utils/llm_pick.py`)**: Uses `openai/gpt-oss-20b` for lightweight steps (question curation, answer formatting) and `openai/gpt-oss-120b` for routing, SQL generation, safety judging, and Pandas code generation via Groq's API.
- **Defense-in-Depth SQL Safety (`utils/database.py`, `agents/sql_analyst.py`)**: Combines a deterministic read-only SQL validator (`SELECT` / `WITH` / `EXPLAIN` only; blocks `DROP`, `DELETE`, `UPDATE`, `INSERT`, multi-statement queries) with an LLM-as-a-Judge check before execution.
- **SQL Self-Correction Loop**: When a generated query fails at execution time, the database error is fed back to the SQL generator to repair the query automatically.
- **PostgreSQL + SQLite Fallback**: Connects to PostgreSQL by default and falls back to an auto-seeded local SQLite database (`data/data_agent.db`) when Postgres is unavailable.
- **Interactive UI (`app.py`)**: Streamlit chat interface showing the active database backend, live schema, and per-query agent execution trace.

## Project Structure

```
.
├── agents/
│   ├── data_agent.py      # Top-level router graph
│   ├── sql_analyst.py     # Text-to-SQL graph with safety judge and retry loop
│   └── etl_analyst.py     # Tool-calling ETL agent
├── Models/
│   └── schema.py          # Pydantic state and structured-output schemas
├── utils/
│   ├── database.py        # PostgreSQL / SQLite connection, schema introspection, SQL guard
│   ├── etl_tools.py       # API extraction and Pandas execution helpers
│   └── llm_pick.py        # Multi-provider LLM selection
├── tests/
│   └── test_agent.py      # Guardrail, fallback, and graph-routing tests
├── data/                  # Sample ride-sharing CSVs (users, vehicles, rides, payments, ratings)
├── app.py                 # Streamlit web UI
├── main.py                # CLI entrypoint
└── feed_db.py             # PostgreSQL table creation and CSV loader
```

## Setup

### 1. Install dependencies

```bash
uv sync
```

### 2. Configure environment

Copy `.env.example` to `.env` and add your `GROQ_API_KEY`, along with your PostgreSQL settings:

```bash
cp .env.example .env
```

### 3. Seed PostgreSQL (optional — SQLite fallback works automatically)

```bash
uv run python feed_db.py
```

## Usage

**Streamlit UI:**

```bash
uv run streamlit run app.py
```

**CLI:**

```bash
uv run python main.py "What are the top 5 drivers by average rating?"
```

## Tests

```bash
uv run pytest -v
```
