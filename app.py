import os
import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

from agents.data_agent import data_agent
from utils.database import DatabaseUtil

load_dotenv()

st.set_page_config(page_title="AI Data & ETL Agent", layout="wide")
st.title("Multi-Agent Data & ETL System")
st.caption("LangGraph Router -> SQL Analyst (Safety Judge + Self-Correction) & ETL Analyst")

with st.sidebar:
    st.header("System Status")
    db = DatabaseUtil(
        {
            "host": os.getenv("host", "localhost"),
            "port": os.getenv("port", "5432"),
            "user": os.getenv("user", "postgres"),
            "password": os.getenv("password", "postgres"),
            "dbname": os.getenv("database", "postgres"),
        }
    )
    st.success(f"Database Backend: **{db.dialect}**")
    with st.expander("View Database Schema"):
        st.code(db.schema_details("public"), language="text")
    db.close()

    st.divider()
    st.subheader("Example Prompts")
    st.markdown(
        "- *Show me the top 5 drivers by average rating*\n"
        "- *What payment methods are used most frequently?*\n"
        "- *Extract data from https://pokeapi.co/api/v2/pokemon and save to data/extract as csv*\n"
        "- *Transform data/rides.csv to filter completed rides with fare > 50 and save to data/transform as csv*"
    )

if "history" not in st.session_state:
    st.session_state.history = []

for item in st.session_state.history:
    with st.chat_message(item["role"]):
        st.markdown(item["content"])
        if "trace" in item and item["trace"]:
            with st.expander("Agent Execution Trace"):
                st.json(item["trace"])

prompt = st.chat_input("Ask a data question or request an ETL pipeline...")

if prompt:
    st.session_state.history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Routing and executing multi-agent workflow..."):
            try:
                result = data_agent.invoke({"messages": [HumanMessage(content=prompt)], "route_response": ""})
                route = result.get("route_response", "unknown")
                sub_result = result["messages"][-1]

                if route == "sql" and isinstance(sub_result, dict):
                    answer = sub_result.get("final_answer", "No answer generated.")
                    trace = {
                        "route": "sql_analyst",
                        "curated_question": sub_result.get("curated_ques", ""),
                        "generated_sql": sub_result.get("generated_sql_query", ""),
                        "safety_verdict": sub_result.get("is_safe", ""),
                        "safety_comments": sub_result.get("comments", ""),
                        "retries": sub_result.get("retry_count", 0),
                        "execution_result": sub_result.get("sql_query_execution_result", ""),
                    }
                elif route == "etl" and isinstance(sub_result, dict):
                    etl_msgs = sub_result.get("messages", [])
                    answer = etl_msgs[-1].content if etl_msgs else "ETL completed."
                    trace = {"route": "etl_analyst", "steps": [str(m.content) for m in etl_msgs]}
                else:
                    answer = str(sub_result)
                    trace = {"route": route}

                st.markdown(answer)
                with st.expander("Agent Execution Trace"):
                    st.json(trace)

                st.session_state.history.append({"role": "assistant", "content": answer, "trace": trace})
            except Exception as e:
                err_msg = f"Execution failed: {e}"
                st.error(err_msg)
                st.session_state.history.append({"role": "assistant", "content": err_msg})
