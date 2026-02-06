from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from state import SummaryState, AgentState
from nodes import planner_node,summarizer_node, retrieval_node,human_confirmation_node,followup_action_node
from retriever import retrieve_past_meetings

def route_after_planner(state: AgentState) -> str:
    return state.get("next_step", "summarize")
def route_after_summary(state: AgentState) -> str:
    return "human_confirmation" if state.get("needs_followup") else "end"

def route_after_human(state: AgentState) -> str:
    return state.get("followup_action", "none")

def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("planner", planner_node)
    graph.add_node("retrieve", retrieval_node)
    graph.add_node("summarize", summarizer_node)
    graph.add_node("human_confirmation", human_confirmation_node)
    graph.add_node("followup_action", followup_action_node)

    graph.set_entry_point("planner")

    graph.add_conditional_edges(
        "planner",
        route_after_planner,
        {
            "retrieve": "retrieve",
            "summarize": "summarize",
        },
    )
    graph.add_edge("retrieve", "summarize")
    graph.add_conditional_edges(
        "summarize",
        route_after_summary,
        {
            "human_confirmation": "human_confirmation",
            "end": END,
        },
    )

    graph.add_conditional_edges(
        "human_confirmation",
        route_after_human,
        {
            "schedule": "followup_action",
            "remind": "followup_action",
            "none": END,
        },
    )

    graph.add_edge("followup_action", END)

    checkpointer = MemorySaver()

    return graph.compile(checkpointer=checkpointer)
