"""
LangGraph RAG agent for Lumina Analytics knowledge base.

Graph: retrieve -> generate (linear, no branching needed for this scope)
"""
from __future__ import annotations

import os
from typing import TypedDict

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_community.vectorstores import FAISS
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph

from knowledge_base import build_vector_store

load_dotenv()

SYSTEM_PROMPT = """You are a helpful support assistant for Lumina Analytics.
Answer the user's question using ONLY the context provided below.
If the context does not contain enough information to answer, say so clearly.
Be concise and factual."""


class AgentState(TypedDict):
    question: str
    context: list[str]
    answer: str


def build_agent(vector_store: FAISS, k: int = 3):
    llm = ChatAnthropic(
        model="claude-sonnet-4-6",
        api_key=os.environ["ANTHROPIC_API_KEY"],
        max_tokens=1024,
    )

    def retrieve(state: AgentState) -> AgentState:
        docs = vector_store.similarity_search(state["question"], k=k)
        return {**state, "context": [d.page_content for d in docs]}

    def generate(state: AgentState) -> AgentState:
        context_block = "\n\n".join(state["context"])
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(
                content=f"Context:\n{context_block}\n\nQuestion: {state['question']}"
            ),
        ]
        response = llm.invoke(messages)
        return {**state, "answer": response.content}

    graph = StateGraph(AgentState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)

    return graph.compile()


def ask(question: str, agent=None, vector_store: FAISS = None) -> dict:
    if agent is None:
        if vector_store is None:
            vector_store = build_vector_store()
        agent = build_agent(vector_store)
    result = agent.invoke({"question": question, "context": [], "answer": ""})
    return result


if __name__ == "__main__":
    vs = build_vector_store()
    compiled = build_agent(vs)

    questions = [
        "What is Lumina Analytics?",
        "How much does the Pro plan cost?",
        "Is Lumina GDPR compliant?",
        "How do I connect Snowflake?",
    ]
    for q in questions:
        result = ask(q, agent=compiled)
        print(f"\nQ: {q}\nA: {result['answer']}\n{'-'*60}")
