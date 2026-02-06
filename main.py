from graph import build_graph
from state import SummaryState


def main():
    print("Enter your raw notes (press Enter twice to finish):\n")

    lines = []
    while True:
        line = input()
        if line.strip() == "":
            break
        lines.append(line)

    raw_notes = "\n".join(lines)

    if not raw_notes.strip():
        print("❌ No notes provided. Exiting.")
        return

    graph = build_graph()

    initial_state = {
        "raw_notes": raw_notes,
        "needs_retrieval": False,
        "planner_reason": "",
        "retrieved_context": None,
        "summary": None
    }

    graph = build_graph()

    result = graph.invoke(
        initial_state,
        config={
            "configurable": {
                "thread_id": "meeting-summary-1"
            }
        }
    )

    print("\n--- Planner Decision ---")
    print(result["planner_reason"])

    print("\n===== FINAL SUMMARY =====\n")
    print(result["summary"])


if __name__ == "__main__":
    main()
