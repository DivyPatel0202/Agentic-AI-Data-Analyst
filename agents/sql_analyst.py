import os
import re
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph

from Models.schema import AgentSchema, JudgeSchema
from utils.database import DatabaseUtil, is_read_only_sql
from utils.llm_pick import pick_llm


def _get_db_config() -> dict:
    return {
        "host": os.environ.get("host", "localhost"),
        "port": os.environ.get("port", "5432"),
        "user": os.environ.get("user", "postgres"),
        "password": os.environ.get("password", "postgres"),
        "dbname": os.environ.get("database", "postgres"),
    }


def _clean_sql(raw_sql: str) -> str:
    cleaned = raw_sql.strip()
    cleaned = re.sub(r"^```(?:sql)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def curate_ques(state: AgentSchema) -> AgentSchema:
    user_question = state.user_question
    llm = pick_llm("low")
    response = llm.invoke(f"Curate the following question into a clear analytical request: {user_question}").content
    state.curated_ques = response
    state.messages = state.messages + [HumanMessage(content=f"{response}")]
    return state


def prompt_query_context(state: AgentSchema) -> AgentSchema:
    curated_question = state.curated_ques
    db = DatabaseUtil(_get_db_config())
    try:
        dialect = db.dialect
        schema_info = db.schema_details("public")
    finally:
        db.close()

    prompt = f"""You are an SQL analyst agent. Convert the user's natural language query into a {dialect} SQL query.
You are provided with the database schema details (table names, column names, data types, and sample rows).
Unless the user explicitly asks for a specific number of rows, always limit the output to 10 rows.
Note - Output ONLY the executable {dialect} SQL query with no markdown fences, explanations, or extra text.

User's Original Query: {curated_question}

Database Schema Details:
{schema_info}
"""
    state.prompt_query_context = prompt
    return state


def generate_sql(state: AgentSchema) -> AgentSchema:
    llm = pick_llm("medium")
    if state.execution_error:
        prompt = f"""{state.prompt_query_context}

The previous SQL query failed with an error. Fix the query and return ONLY the corrected SQL.
Previous SQL:
{state.generated_sql_query}

Database Error:
{state.execution_error}
"""
    else:
        prompt = state.prompt_query_context

    raw_sql = llm.invoke(prompt).content
    state.generated_sql_query = _clean_sql(raw_sql)
    return state


def is_safe_sql(state: AgentSchema) -> AgentSchema:
    sql_query = state.generated_sql_query

    # Deterministic read-only check first (defense-in-depth)
    det_safe, det_reason = is_read_only_sql(sql_query)
    if not det_safe:
        state.is_safe = "No"
        state.comments = det_reason
        return state

    llm = pick_llm("medium")
    llm_judge = llm.with_structured_output(JudgeSchema)
    prompt = f"""You are an SQL Judge for data security. Determine whether the SQL query is safe to execute.
The SQL query must only be used for data retrieval (SELECT / WITH / EXPLAIN) and must not modify the database
(no INSERT, UPDATE, DELETE, DROP, ALTER, TRUNCATE, CREATE, etc.).
Respond with 'Yes' if safe, otherwise 'No', and explain your decision.

SQL query:
{sql_query}"""

    response = llm_judge.invoke(prompt).model_dump()
    state.is_safe = response["answer"]
    state.comments = response["comments"]
    return state


def canceled_sql(state: AgentSchema) -> AgentSchema:
    state.final_answer = (
        f"The generated SQL query was deemed unsafe to execute. Reason: {state.comments}. "
        "Therefore, the SQL query will not be executed."
    )
    state.messages = state.messages + [AIMessage(content=state.final_answer)]
    return state


def execute_sql(state: AgentSchema) -> AgentSchema:
    db = DatabaseUtil(_get_db_config())
    try:
        success, output = db.execute_sql_structured(state.generated_sql_query)
    finally:
        db.close()

    if success:
        state.sql_query_execution_result = output
        state.execution_error = ""
    else:
        state.execution_error = output
        state.retry_count = state.retry_count + 1
    return state


def represent_final_answer(state: AgentSchema) -> AgentSchema:
    if state.execution_error:
        state.final_answer = (
            f"Unable to execute a valid SQL query after {state.retry_count} attempt(s). "
            f"Last error: {state.execution_error}"
        )
        state.messages = state.messages + [AIMessage(content=state.final_answer)]
        return state

    llm = pick_llm("low")
    prompt = f"""You are an SQL analyst agent. Provide a concise, clear, user-friendly final answer
based on the SQL execution result and the user's question. Avoid raw SQL code in the final answer.
If the result is empty, explain that clearly.

Execution result:
{state.sql_query_execution_result}

User's question:
{state.curated_ques}
"""
    llm_response = llm.invoke(prompt).content
    state.final_answer = llm_response
    state.messages = state.messages + [AIMessage(content=llm_response)]
    return state


def is_safe_sql_edge(state: AgentSchema) -> str:
    return "execute_sql" if state.is_safe.lower() == "yes" else "canceled_sql"


def execution_retry_edge(state: AgentSchema) -> str:
    if state.execution_error and state.retry_count <= state.max_retries:
        return "generate_sql"
    return "represent_final_answer"


sql_agent_graph = StateGraph(AgentSchema)
sql_agent_graph.add_node("curate_ques", curate_ques)
sql_agent_graph.add_node("prompt_query_context", prompt_query_context)
sql_agent_graph.add_node("generate_sql", generate_sql)
sql_agent_graph.add_node("is_safe_sql", is_safe_sql)
sql_agent_graph.add_node("canceled_sql", canceled_sql)
sql_agent_graph.add_node("execute_sql", execute_sql)
sql_agent_graph.add_node("represent_final_answer", represent_final_answer)

sql_agent_graph.add_edge(START, "curate_ques")
sql_agent_graph.add_edge("curate_ques", "prompt_query_context")
sql_agent_graph.add_edge("prompt_query_context", "generate_sql")
sql_agent_graph.add_edge("generate_sql", "is_safe_sql")
sql_agent_graph.add_conditional_edges(
    "is_safe_sql",
    is_safe_sql_edge,
    {"execute_sql": "execute_sql", "canceled_sql": "canceled_sql"},
)
sql_agent_graph.add_conditional_edges(
    "execute_sql",
    execution_retry_edge,
    {"generate_sql": "generate_sql", "represent_final_answer": "represent_final_answer"},
)
sql_agent_graph.add_edge("canceled_sql", END)
sql_agent_graph.add_edge("represent_final_answer", END)

sql_analyst = sql_agent_graph.compile()

if __name__ == "__main__":
    input_schema = {
        "messages": [],
        "user_question": "What are the different types of Payment Methods we have in our database",
    }
    sql_analyst_response = sql_analyst.invoke(input_schema)
    print("SQL:", sql_analyst_response["generated_sql_query"])
    print("Result:", sql_analyst_response["sql_query_execution_result"])
    print("Answer:", sql_analyst_response["final_answer"])
