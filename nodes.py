from langchain_community.chat_models import ChatOllama
from state import SummaryState

llm = ChatOllama(
    model="llama3",
    temperature=0.3,
)

MIN_LEN = 50
MAX_LEN = 200
MAX_ATTEMPTS = 3


def generate_summary(state: SummaryState) -> SummaryState:
    prompt = f"""
Summarize the following notes clearly and concisely:

NOTES:
{state['raw_notes']}
"""

    response = llm.invoke(prompt)

    return {
        **state,
        "summary": response.content.strip(),
        "attempt": state["attempt"] + 1,
    }


def check_summary_quality(state: SummaryState) -> str:
    summary = state.get("summary", "")
    length = len(summary)

    # Hard stop to avoid infinite loops
    if state["attempt"] >= MAX_ATTEMPTS:
        return "end"

    if length < MIN_LEN or length > MAX_LEN:
        return "regenerate"

    return "accept"


def accept_summary(state: SummaryState) -> SummaryState:
    return state
