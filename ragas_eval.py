"""
RAGAS evaluation suite for the Lumina Analytics knowledge agent.

Metrics used:
  - AnswerRelevancy:   does the answer address the question?
  - Faithfulness:      is the answer grounded in the retrieved context?
  - ContextPrecision:  are the retrieved chunks relevant given the reference?
  - ContextRecall:     does the retrieved context cover what the reference requires?
"""
from __future__ import annotations

import os

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_huggingface import HuggingFaceEmbeddings
from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

from agent import ask, build_agent
from knowledge_base import build_vector_store

load_dotenv()

THRESHOLD = 0.7

TEST_CASES_SPEC = [
    {
        "question": "What are the pricing plans for Lumina Analytics?",
        "reference": (
            "Lumina Analytics has three plans: Free (up to 3 users, 5 dashboards, 1 GB storage), "
            "Pro ($49/user/month annually or $59 month-to-month, unlimited dashboards, 100 GB), "
            "and Enterprise (custom pricing, unlimited storage, dedicated infrastructure)."
        ),
    },
    {
        "question": "Is Lumina Analytics GDPR compliant?",
        "reference": (
            "Yes, Lumina Analytics is GDPR compliant. It is also SOC 2 Type II certified "
            "and compliant with CCPA and HIPAA (for Enterprise customers). Data is encrypted "
            "at rest with AES-256 and in transit with TLS 1.3."
        ),
    },
    {
        "question": "How do I connect Snowflake to Lumina Analytics?",
        "reference": (
            "In the Connections tab, select Snowflake and enter your account identifier, "
            "warehouse name, database, schema, and service account credentials. Lumina "
            "recommends a dedicated LUMINA_READER role with SELECT privileges. Supports "
            "username/password and key-pair authentication."
        ),
    },
    {
        "question": "What AI features does Lumina Analytics offer?",
        "reference": (
            "Lumina offers Anomaly Detection, Predictive Forecasting (up to 90 days), "
            "Natural Language Query, and Smart Summaries. These features are available "
            "on Pro and Enterprise plans."
        ),
    },
    {
        "question": "What data sources does Lumina Analytics integrate with?",
        "reference": (
            "Lumina integrates with over 150 sources including Snowflake, BigQuery, "
            "Redshift, PostgreSQL, Salesforce, HubSpot, Google Analytics, Shopify, "
            "and file sources like Google Sheets and CSV."
        ),
    },
]

METRIC_KEYS = ["answer_relevancy", "faithfulness", "context_precision", "context_recall"]


def build_eval_dataset(vector_store, agent) -> EvaluationDataset:
    samples = []
    for spec in TEST_CASES_SPEC:
        result = ask(spec["question"], agent=agent, vector_store=vector_store)
        samples.append(
            SingleTurnSample(
                user_input=spec["question"],
                response=result["answer"],
                retrieved_contexts=result["context"],
                reference=spec["reference"],
            )
        )
    return EvaluationDataset(samples=samples)


def run_ragas_evaluation():
    print("Building vector store and agent...")
    vs = build_vector_store()
    agent = build_agent(vs)

    print("Running agent on all test cases...")
    eval_dataset = build_eval_dataset(vs, agent)

    llm = LangchainLLMWrapper(
        ChatAnthropic(
            model="claude-sonnet-4-6",
            api_key=os.environ["ANTHROPIC_API_KEY"],
            max_tokens=2048,
        )
    )
    embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    )

    metrics = [
        AnswerRelevancy(llm=llm, embeddings=embeddings),
        Faithfulness(llm=llm),
        ContextPrecision(llm=llm),
        ContextRecall(llm=llm),
    ]

    print("\nRunning RAGAS evaluation...\n")
    results = evaluate(dataset=eval_dataset, metrics=metrics)

    df = results.to_pandas()

    passed = 0
    total = 0
    for i, row in df.iterrows():
        print(f"[{i + 1}/{len(df)}] Q: {row['user_input']}")
        for key in METRIC_KEYS:
            score = row.get(key)
            if score is None:
                continue
            status = "PASS" if score >= THRESHOLD else "FAIL"
            print(f"  {key:25s} score={score:.2f}  {status}")
            if score >= THRESHOLD:
                passed += 1
            total += 1
        print()

    print("Aggregate scores:")
    for key in METRIC_KEYS:
        agg = results[key]
        if agg is not None:
            print(f"  {key:25s} mean={agg:.2f}")

    print(f"\nResults: {passed}/{total} metric checks passed")


if __name__ == "__main__":
    run_ragas_evaluation()
