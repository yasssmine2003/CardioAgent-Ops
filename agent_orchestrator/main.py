
from graph.workflow import build_graph


def main():
    graph = build_graph()

    initial_state = {
        "audio_path": "patient.wav",
        "user_question": "Is my heart recording normal?",
        "prediction": "",
        "probability": 0.0,
        "medical_context": "",
        "sources": [],
        "final_response": ""
    }

    result = graph.invoke(initial_state)

    print("\n========== FINAL RESULT ==========")
    print(result["final_response"])
    print("\nSources:", *result["sources"], sep="\n  - ")


if __name__ == "__main__":
    main()
