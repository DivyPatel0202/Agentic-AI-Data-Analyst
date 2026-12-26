import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from langchain.tools import tool
from langchain_core.messages import ToolMessage
from langgraph.graph import END, START, StateGraph

from Models.schema import ETLAgentSchema
from utils.etl_tools import ETLTools
from utils.llm_pick import pick_llm


@tool
def extract_load_tool(url: str, output_folder: str, format: str) -> str:
    """Extract JSON data from an API endpoint and save it as csv, json, or parquet."""
    return ETLTools().extract_load(url, output_folder, format)


@tool
def transform_load_tool(input_file_path: str, output_folder: str, output_format: str, user_question: str) -> str:
    """Generate and run Pandas transformation code on an input dataset and save the output."""
    etl_tools = ETLTools()
    top_3_rows = etl_tools.transform_load_context(input_file_path)

    llm = pick_llm("high")
    prompt = (
        f"You are a Python data engineer using Pandas. Write only executable Python/Pandas code "
        f"(no markdown fences or explanations) to load '{input_file_path}', perform the requested "
        f"transformation, and save the result to '{output_folder}' in '{output_format}' format.\n\n"
        f"Task: {user_question}\n"
        f"Sample rows:\n{top_3_rows}\n"
    )

    response = llm.invoke(prompt).content
    pandas_code = response.strip().strip("```").strip().lstrip("python").strip()
    results = etl_tools.execute_code(pandas_code)
    return (
        f"Data transformed and saved to {output_folder} ({output_format}).\n\n"
        f"Code:\n{pandas_code}\n\nResult:\n{results}"
    )


tools = [extract_load_tool, transform_load_tool]


def llm_node(state: ETLAgentSchema):
    llm = pick_llm("high").bind_tools(tools)
    prompt = (
        "You are a data engineering assistant with tools to extract data from APIs and "
        "transform local datasets with Pandas. Use the appropriate tool for the user's request, "
        "then summarize the result.\n\n"
        f"History: {state.messages}\n"
    )
    reply = llm.invoke(prompt)
    state.messages = state.messages + [reply]
    return state


def tool_node(state: ETLAgentSchema):
    tools_by_name = {t.name: t for t in tools}
    tool_results = []
    for tool_call in state.messages[-1].tool_calls:
        observation = tools_by_name[tool_call["name"]].invoke(tool_call["args"])
        tool_results.append(ToolMessage(content=observation, tool_call_id=tool_call["id"]))
    state.messages = state.messages + tool_results
    return state


def is_tool_call(state: ETLAgentSchema) -> str:
    return "tool_node" if state.messages[-1].tool_calls else "end"


etl_analyst_graph = StateGraph(ETLAgentSchema)
etl_analyst_graph.add_node("llm_node", llm_node)
etl_analyst_graph.add_node("tool_node", tool_node)
etl_analyst_graph.add_edge(START, "llm_node")
etl_analyst_graph.add_conditional_edges(
    "llm_node",
    is_tool_call,
    {"tool_node": "tool_node", "end": END},
)
etl_analyst_graph.add_edge("tool_node", "llm_node")

etl_analyst = etl_analyst_graph.compile()
