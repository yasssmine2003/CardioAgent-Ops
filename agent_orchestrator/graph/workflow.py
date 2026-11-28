
from langgraph.graph import StateGraph, START, END

from graph.state import CardioState
from agents.audio_agent import audio_agent
from agents.knowledge_rag_agent import knowledge_rag_agent
from agents.reasoning_llm_agent import reasoning_llm_agent


def build_graph():
    builder = StateGraph(CardioState)

    # Register the three agents
    builder.add_node("audio_agent", audio_agent)
    builder.add_node("knowledge_rag_agent", knowledge_rag_agent)
    builder.add_node("reasoning_llm_agent", reasoning_llm_agent)

    # Define the execution order
    builder.add_edge(START, "audio_agent")
    builder.add_edge("audio_agent", "knowledge_rag_agent")
    builder.add_edge("knowledge_rag_agent", "reasoning_llm_agent")
    builder.add_edge("reasoning_llm_agent", END)

    return builder.compile()
