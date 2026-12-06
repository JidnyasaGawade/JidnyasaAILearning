"""Assembles the LangGraph StateGraph from app.agent.nodes.

    START -> route --(no retrieval needed)--------------------------> generate
               \\--(retrieval needed)--> rewrite -> retrieve -> grade
                                           ^                     |
                                           |-- insufficient, ----|
                                               attempts < cap    |
                                                                 |-- sufficient --> generate --> END
                                                                 |-- cap reached --> refuse  --> END
    generate --(answer not grounded)--> refuse

Two independent loop guards:
  * settings.max_retrieval_attempts — the business rule, checked in
    after_grade (a capped loop ends in refuse, not an error);
  * settings.langgraph_recursion_limit — LangGraph's own step limit, the
    backstop if a bug ever makes the graph loop anyway.
"""

from functools import lru_cache

from langchain_core.runnables import RunnableConfig
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph

from app.agent import nodes
from app.agent.state import AgentState
from app.core.config import get_settings


@lru_cache
def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("route", nodes.route)
    graph.add_node("rewrite", nodes.rewrite)
    graph.add_node("retrieve", nodes.retrieve)
    graph.add_node("grade", nodes.grade)
    graph.add_node("generate", nodes.generate)
    graph.add_node("refuse", nodes.refuse)

    graph.add_edge(START, "route")
    graph.add_conditional_edges("route", nodes.after_route, {"rewrite": "rewrite", "generate": "generate"})
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges(
        "grade", nodes.after_grade, {"generate": "generate", "rewrite": "rewrite", "refuse": "refuse"}
    )
    graph.add_conditional_edges("generate", nodes.after_generate, {"refuse": "refuse", "end": END})
    graph.add_edge("refuse", END)
    return graph.compile()


def run_agent(
    question: str,
    history: list[dict] | None = None,
    retrieval_mode: str | None = None,
    config: RunnableConfig | None = None,
) -> AgentState:
    settings = get_settings()
    run_config: RunnableConfig = {
        **(config or {}),
        "recursion_limit": settings.langgraph_recursion_limit,
        "run_name": "agentic-rag",
    }
    initial: AgentState = {
        "question": question,
        "history": history or [],
        "retrieval_mode": retrieval_mode or settings.retrieval_mode,
        "attempts": 0,
        "rewrites": [],
        "retrieved_docs": [],
        "trace": [],
    }
    try:
        return build_graph().invoke(initial, config=run_config)
    except GraphRecursionError:
        reason = f"The agent hit its step limit ({settings.langgraph_recursion_limit}) and was stopped."
        return {
            **initial,
            "answer": f"I couldn't find a reliable answer to that in the company documents. {reason}",
            "citations": [],
            "refused": True,
            "refusal_reason": reason,
            "trace": [{"node": "refuse", "summary": reason, "data": {}}],
        }
