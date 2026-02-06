from langchain_community.chat_models import ChatOllama
from state import SummaryState, AgentState
import json
from retriever import retrieve_past_meetings
from langgraph.types import interrupt
from langchain_core.messages import HumanMessage
from typing import Dict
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

def planner_node(state: AgentState) -> AgentState:
    notes = state["raw_notes"]

    prompt = f"""
You are a planner agent.

If the meeting references:
- earlier discussions
- follow-ups
- unresolved issues
- same projects or timelines

Output: RETRIEVE
Otherwise output: SUMMARIZE

Meeting notes:
{notes}

Answer with one word.
"""

    decision = llm.invoke([HumanMessage(content=prompt)]).content.strip().upper()
    state["next_step"] = "retrieve" if decision == "RETRIEVE" else "summarize"

    print("\n--- Planner Decision ---")
    print(state["next_step"])

    return state

def summarizer_node(state: AgentState) -> AgentState:
    notes = state["raw_notes"]
    context = state.get("retrieved_context", "")

    prompt = f"""
You are a meeting summarization agent.

First, summarize the meeting clearly.

Then answer:
Does this meeting require a follow-up action such as:
- scheduling a meeting
- setting a reminder
- tracking a deadline

Answer FOLLOWUP or NO_FOLLOWUP at the end.

Context:
{context}

Meeting notes:
{notes}
"""

    response = llm.invoke([HumanMessage(content=prompt)]).content.strip()

    if response.endswith("FOLLOWUP"):
        state["needs_followup"] = True
        state["summary"] = response.replace("FOLLOWUP", "").strip()
    else:
        state["needs_followup"] = False
        state["summary"] = response.replace("NO_FOLLOWUP", "").strip()

    print("\n===== FINAL SUMMARY =====\n")
    print(state["summary"])

    return state



def retrieval_node(state: AgentState) -> AgentState:
    state["retrieved_context"] = """
Previous Meeting:
- API migration delayed due to dependency issues
- Engineering to reassess timelines
"""
    return state


def human_confirmation_node(state: AgentState) -> AgentState:
    print("\n--- Follow-up Check ---")
    print("Do you want to take any follow-up action?")
    print("1. Schedule a meeting")
    print("2. Set a reminder")
    print("3. No action")

    choice = input("Enter 1 / 2 / 3: ").strip()

    if choice == "1":
        state["followup_action"] = "schedule"
    elif choice == "2":
        state["followup_action"] = "remind"
    else:
        state["followup_action"] = "none"

    return state


def followup_action_node(state: AgentState) -> AgentState:
    action = state.get("followup_action")

    action_payload: Dict | None = None

    if action == "schedule":
        action_payload = {
            "type": "SCHEDULE_MEETING",
            "source": "meeting_summary_agent",
            "confidence": "user_confirmed",
            "notes": state["summary"]
        }
        print("\n📅 Meeting scheduling request prepared (not executed).")

    elif action == "remind":
        action_payload = {
            "type": "ADD_REMINDER",
            "source": "meeting_summary_agent",
            "confidence": "user_confirmed",
            "notes": state["summary"]
        }
        print("\n⏰ Reminder request prepared (not executed).")

    else:
        print("\nℹ️ No follow-up action requested.")

    return {
        **state,
        "followup_action_payload": action_payload
    }
