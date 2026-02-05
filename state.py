from typing import TypedDict, Optional


class SummaryState(TypedDict):
    raw_notes: str
    summary: Optional[str]
    attempt: int
