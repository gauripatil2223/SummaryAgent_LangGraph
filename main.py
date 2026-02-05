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

    initial_state: SummaryState = {
        "raw_notes": raw_notes,
        "summary": None,
        "attempt": 0,
    }

    result = graph.invoke(
        initial_state,
        config={
            "configurable": {
                "thread_id": "summary-session-1"
            }
        }
    )

    print("\n===== FINAL SUMMARY =====\n")
    print(result["summary"])


if __name__ == "__main__":
    main()
