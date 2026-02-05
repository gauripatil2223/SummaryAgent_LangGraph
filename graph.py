from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from state import SummaryState
from nodes import generate_summary, check_summary_quality, accept_summary


def build_graph():
    builder = StateGraph(SummaryState)

    builder.add_node("generate", generate_summary)
    builder.add_node("accept", accept_summary)

    builder.set_entry_point("generate")

    builder.add_conditional_edges(
        "generate",
        check_summary_quality,
        {
            "regenerate": "generate",
            "accept": "accept",
            "end": END,
        },
    )

    builder.add_edge("accept", END)

    checkpointer = MemorySaver()

    return builder.compile(checkpointer=checkpointer)
