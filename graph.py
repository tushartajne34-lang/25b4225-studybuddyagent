"""LangGraph orchestration: connect to the MCP server and build the graph.

The graph is a StateGraph with a router that sends each message to one of two
agent nodes. Retrieval happens through the MCP `search_course_material` tool,
served by mcp_server.py as a subprocess.
"""
import sys

from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import StateGraph, MessagesState, START, END

import config
from agents import make_nodes, route


async def build_graph():
    """Connect to the MCP server, wire up the graph, return the compiled graph."""
    client = MultiServerMCPClient(
        {
            "course_materials": {
                # Use the same Python interpreter that's running this process.
                "command": sys.executable,
                "args": ["mcp_server.py"],
                "transport": "stdio",
            }
        }
    )

    tools = await client.get_tools()
    search_tool = next(t for t in tools if t.name == "search_course_material")

    study_advisor, question_generator = make_nodes(search_tool)

    builder = StateGraph(MessagesState)
    builder.add_node("study_advisor", study_advisor)
    builder.add_node("question_generator", question_generator)
    builder.add_conditional_edges(START, route)
    builder.add_edge("study_advisor", END)
    builder.add_edge("question_generator", END)

    return builder.compile()
