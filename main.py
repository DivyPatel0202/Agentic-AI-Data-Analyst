import sys
from langchain_core.messages import HumanMessage
from agents.data_agent import data_agent


def run_query(query: str) -> None:
    result = data_agent.invoke({"messages": [HumanMessage(content=query)], "route_response": ""})
    route = result.get("route_response", "unknown")
    sub = result["messages"][-1]
    print(f"\n[Route: {route}]")
    if route == "sql" and isinstance(sub, dict):
        print(f"SQL:\n{sub.get('generated_sql_query', '')}\n")
        print(f"Answer:\n{sub.get('final_answer', '')}")
    elif route == "etl" and isinstance(sub, dict):
        msgs = sub.get("messages", [])
        print(msgs[-1].content if msgs else "ETL completed.")
    else:
        print(sub)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_query(" ".join(sys.argv[1:]))
    else:
        print("AI Data & ETL Agent CLI (type 'exit' to quit)")
        while True:
            user_input = input("\nQuery> ").strip()
            if user_input.lower() in {"exit", "quit", "q"}:
                break
            if user_input:
                run_query(user_input)
