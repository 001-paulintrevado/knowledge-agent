"""
DeepEval evaluation suite for the Lumina Analytics knowledge agent.

Metrics used:
  - AnswerRelevancyMetric: does the answer address the question?
  - FaithfulnessMetric:    is the answer grounded in retrieved context?
"""
from __future__ import annotations

import os

from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic

from agent import ask, build_agent
from knowledge_base import build_vector_store

load_dotenv()


class AnthropicEvalLLM(DeepEvalBaseLLM):
    """Thin wrapper so DeepEval uses Claude instead of OpenAI for scoring."""

    def __init__(self, model: str = "claude-sonnet-4-6"):
        self._client = ChatAnthropic(
            model=model,
            api_key=os.environ["ANTHROPIC_API_KEY"],
            max_tokens=2048,
        )
        self._model_name = model

    def get_model_name(self) -> str:
        return self._model_name

    def load_model(self):
        return self._client

    def generate(self, prompt: str) -> str:
        return self._client.invoke(prompt).content

    async def a_generate(self, prompt: str) -> str:
        response = await self._client.ainvoke(prompt)
        return response.content


TEST_CASES_SPEC = [
    {
        "input": "What are the pricing plans for Lumina Analytics?",
        "expected_output": (
            "Lumina Analytics has three plans: Free (up to 3 users, 5 dashboards, 1 GB storage), "
            "Pro ($49/user/month annually or $59 month-to-month, unlimited dashboards, 100 GB), "
            "and Enterprise (custom pricing, unlimited storage, dedicated infrastructure)."
        ),
    },
    {
        "input": "Is Lumina Analytics GDPR compliant?",
        "expected_output": (
            "Yes, Lumina Analytics is GDPR compliant. It is also SOC 2 Type II certified "
            "and compliant with CCPA and HIPAA (for Enterprise customers). Data is encrypted "
            "at rest with AES-256 and in transit with TLS 1.3."
        ),
    },
    {
        "input": "How do I connect Snowflake to Lumina Analytics?",
        "expected_output": (
            "In the Connections tab, select Snowflake and enter your account identifier, "
            "warehouse name, database, schema, and service account credentials. Lumina "
            "recommends a dedicated LUMINA_READER role with SELECT privileges. Supports "
            "username/password and key-pair authentication."
        ),
    },
    {
        "input": "What AI features does Lumina Analytics offer?",
        "expected_output": (
            "Lumina offers Anomaly Detection, Predictive Forecasting (up to 90 days), "
            "Natural Language Query, and Smart Summaries. These features are available "
            "on Pro and Enterprise plans."
        ),
    },
    {
        "input": "What data sources does Lumina Analytics integrate with?",
        "expected_output": (
            "Lumina integrates with over 150 sources including Snowflake, BigQuery, "
            "Redshift, PostgreSQL, Salesforce, HubSpot, Google Analytics, Shopify, "
            "and file sources like Google Sheets and CSV."
        ),
    },
]


def build_test_cases(vector_store, agent) -> list[LLMTestCase]:
    test_cases = []
    for spec in TEST_CASES_SPEC:
        result = ask(spec["input"], agent=agent, vector_store=vector_store)
        test_cases.append(
            LLMTestCase(
                input=spec["input"],
                actual_output=result["answer"],
                expected_output=spec["expected_output"],
                retrieval_context=result["context"],
            )
        )
    return test_cases


def run_evaluation():
    print("Building vector store and agent...")
    vs = build_vector_store()
    agent = build_agent(vs)

    print("Running agent on all test cases...")
    test_cases = build_test_cases(vs, agent)

    eval_llm = AnthropicEvalLLM()
    metrics = [
        AnswerRelevancyMetric(threshold=0.7, model=eval_llm, async_mode=False),
        FaithfulnessMetric(threshold=0.7, model=eval_llm, async_mode=False),
    ]

    passed = 0
    total = len(test_cases) * len(metrics)

    print("\nRunning DeepEval evaluation (sequential)...\n")
    for i, tc in enumerate(test_cases):
        print(f"[{i + 1}/{len(test_cases)}] Q: {tc.input}")
        for metric in metrics:
            metric.measure(tc)
            status = "PASS" if metric.is_successful() else "FAIL"
            print(f"  {metric.__class__.__name__:30s} score={metric.score:.2f}  {status}")
            if metric.reason:
                print(f"    reason: {metric.reason}")
            if metric.is_successful():
                passed += 1
        print()

    print(f"Results: {passed}/{total} metric checks passed")


if __name__ == "__main__":
    run_evaluation()
