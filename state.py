from typing import TypedDict, Optional


class SummaryState(TypedDict):
    raw_notes: str
    summary: Optional[str]
    attempt: int


class AgentState(TypedDict):
    raw_notes: str
    needs_retrieval: bool
    planner_reason: str
    retrieved_context: Optional[str]
    summary: Optional[str]
    needs_followup: bool
    
    followup_action: Optional[str]
