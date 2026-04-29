"""
Braintrust autoevals evaluation suite for the Lumina Analytics knowledge agent.

autoevals expects an OpenAI-compatible client. We use LiteLLM as a translation
layer so calls are transparently routed to Anthropic (Claude Sonnet) without
needing an OpenAI key. LiteLLM converts OpenAI-style tool_choice/tools params
to Anthropic's tool-use format automatically.

Scorers used:
  - Factuality: is the answer factually consistent with the expected answer?
  - ClosedQA:   does the answer correctly address the question given criteria?
"""
from __future__ import annotations

import os

import litellm
from autoevals import ClosedQA, Factuality, init
from autoevals.oai import LLMClient
from dotenv import load_dotenv

from agent import ask, build_agent
from knowledge_base import build_vector_store

load_dotenv()

litellm.suppress_debug_info = True

MODEL = "claude-sonnet-4-6"


class _Completions:
    """Forwards chat completion calls to LiteLLM -> Anthropic."""

    def create(self, model: str = MODEL, **kwargs):
        return litellm.completion(model=f"anthropic/{model}", **kwargs)


class _Chat:
    def __init__(self):
        self.completions = _Completions()


class _Stubs:
    """Placeholder for embeddings / moderations / responses (unused by scorers)."""

    def create(self, **kwargs):
        raise NotImplementedError("Not used by autoevals LLM scorers")


class LiteLLMAnthropicClient:
    """Minimal OpenAI-protocol object backed by LiteLLM -> Anthropic."""

    def __init__(self):
        self.chat = _Chat()
        self.embeddings = _Stubs()
        self.moderations = _Stubs()
        self.responses = _Stubs()

    @property
    def api_key(self) -> str:
        return os.environ.get("ANTHROPIC_API_KEY", "")

    @property
    def organization(self) -> None:
        return None

    @property
    def base_url(self) -> None:
        return None


TEST_CASES = [
    {
        "input": "What are the pricing plans for Lumina Analytics?",
        "expected_output": (
            "Lumina Analytics has three plans: Free (up to 3 users, 5 dashboards, 1 GB storage), "
            "Pro ($49/user/month annually or $59 month-to-month, unlimited dashboards, 100 GB), "
            "and Enterprise (custom pricing, unlimited storage, dedicated infrastructure)."
        ),
        "criteria": "Must correctly name all three plans and their key pricing details.",
    },
    {
        "input": "Is Lumina Analytics GDPR compliant?",
        "expected_output": (
            "Yes, Lumina Analytics is GDPR compliant. It is also SOC 2 Type II certified "
            "and HIPAA compliant for Enterprise customers. Data is encrypted with AES-256 "
            "at rest and TLS 1.3 in transit."
        ),
        "criteria": "Must confirm GDPR compliance and mention at least one supporting security detail.",
    },
    {
        "input": "How do I connect Snowflake to Lumina Analytics?",
        "expected_output": (
            "Go to the Connections tab, select Snowflake, and enter your account identifier, "
            "warehouse, database, schema, and credentials. Create a LUMINA_READER role with "
            "SELECT privileges. Supports username/password and key-pair auth."
        ),
        "criteria": "Must describe the connection steps and mention role or authentication requirements.",
    },
    {
        "input": "What AI features does Lumina Analytics offer?",
        "expected_output": (
            "Lumina offers Anomaly Detection, Predictive Forecasting (up to 90 days), "
            "Natural Language Query, and Smart Summaries. Available on Pro and Enterprise plans."
        ),
        "criteria": "Must name at least three AI features and state which plans include them.",
    },
    {
        "input": "What data sources does Lumina Analytics integrate with?",
        "expected_output": (
            "Lumina integrates with 150+ sources including Snowflake, BigQuery, Redshift, "
            "PostgreSQL, Salesforce, HubSpot, Google Analytics, Shopify, and file formats "
            "like Google Sheets and CSV."
        ),
        "criteria": "Must mention the total count and at least three specific integration examples.",
    },
]


def run_autoevals_evaluation():
    print("Initialising autoevals with LiteLLM -> Anthropic client...")
    init(client=LiteLLMAnthropicClient(), default_model=MODEL)

    factuality = Factuality()
    closed_qa = ClosedQA()

    print("Building vector store and agent...")
    vs = build_vector_store()
    agent = build_agent(vs)

    passed = 0
    total = len(TEST_CASES) * 2  # two scorers per case

    print("\nRunning autoevals evaluation...\n")
    for i, spec in enumerate(TEST_CASES):
        result = ask(spec["input"], agent=agent)
        actual = result["answer"]

        print(f"[{i + 1}/{len(TEST_CASES)}] Q: {spec['input']}")

        f_score = factuality.eval(output=actual, expected=spec["expected_output"])
        f_pass = f_score.score is not None and f_score.score >= 0.5
        print(
            f"  Factuality   score={f_score.score:.2f}  {'PASS' if f_pass else 'FAIL'}"
        )
        if f_score.metadata and f_score.metadata.get("rationale"):
            print(f"    rationale: {f_score.metadata['rationale'][:200]}")
        if f_pass:
            passed += 1

        qa_score = closed_qa.eval(
            input=spec["input"],
            output=actual,
            criteria=spec["criteria"],
        )
        qa_pass = qa_score.score is not None and qa_score.score >= 0.5
        print(
            f"  ClosedQA     score={qa_score.score:.2f}  {'PASS' if qa_pass else 'FAIL'}"
        )
        if qa_score.metadata and qa_score.metadata.get("rationale"):
            print(f"    rationale: {qa_score.metadata['rationale'][:200]}")
        if qa_pass:
            passed += 1

        print()

    print(f"Results: {passed}/{total} metric checks passed")


if __name__ == "__main__":
    run_autoevals_evaluation()
