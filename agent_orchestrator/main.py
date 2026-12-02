
import sys

from graph.workflow import build_graph


def main():
    # usage: python main.py [recording.wav] ["question"]
    audio_path = sys.argv[1] if len(sys.argv) > 1 else "patient.wav"
    question = sys.argv[2] if len(sys.argv) > 2 else "Is my heart recording normal?"

    graph = build_graph()

    initial_state = {
        "audio_path": audio_path,
        "user_question": question,
        "prediction": "",
        "probability": 0.0,
        "audio_error": "",
        "medical_context": "",
        "sources": [],
        "final_response": ""
    }

    result = graph.invoke(initial_state)

    print("\n========== FINAL RESULT ==========")
    print(f"Audio: {result['prediction']} ({result['probability']:.2f})"
          + (f"  [{result['audio_error']}]" if result["audio_error"] else ""))
    print(result["final_response"])
    print("\nSources:", *result["sources"], sep="\n  - ")


if __name__ == "__main__":
    main()
