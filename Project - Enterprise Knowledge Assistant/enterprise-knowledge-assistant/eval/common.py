"""Shared plumbing for the eval scripts.

The eval scripts are HTTP clients of the running API — they measure the
system exactly as users get it (same retrieval, same guardrails, same
timeouts), and they never open the Chroma index from a second process.

Run them inside the api container (it already has the env and the deps):
    docker compose exec api python -m eval.run_ragas
    docker compose exec api python -m eval.run_comparison
"""

import asyncio
import json
import math
import os
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

import requests

from app.core.config import get_settings
from app.core.providers import chat_model_name, embedding_model_name

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")  # no usage telemetry from eval runs

EVAL_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EVAL_DIR / "results"
API_URL = os.environ.get("EVAL_API_URL", "http://localhost:8000")
RAGAS_METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")


# ------------------------------------------------------------- dataset ----
def load_dataset(limit: int | None = None, categories: list[str] | None = None) -> list[dict]:
    items = json.loads((EVAL_DIR / "golden_dataset.json").read_text(encoding="utf-8"))["items"]
    if categories:
        items = [i for i in items if i["category"] in categories]
    return items[:limit] if limit else items


# ----------------------------------------------------------------- API ----
class ApiClient:
    def __init__(self, base_url: str = API_URL):
        s = get_settings()
        self.base_url = base_url
        r = requests.post(
            f"{base_url}/api/v1/auth/token",
            data={"username": s.demo_username, "password": s.demo_password},
            timeout=10,
        )
        r.raise_for_status()
        self.headers = {"Authorization": f"Bearer {r.json()['access_token']}"}

    def chat(self, question: str, pipeline: str, retrieval_mode: str) -> dict:
        r = requests.post(
            f"{self.base_url}/api/v1/chat",
            json={
                "question": question,
                "pipeline": pipeline,
                "retrieval_mode": retrieval_mode,
                "include_contexts": True,
            },
            headers=self.headers,
            timeout=(5, 600),
        )
        r.raise_for_status()
        return r.json()


def run_pipeline(client: ApiClient, items: list[dict], pipeline: str, retrieval_mode: str) -> list[dict]:
    records = []
    for n, item in enumerate(items, start=1):
        started = time.perf_counter()
        response = client.chat(item["question"], pipeline, retrieval_mode)
        records.append(
            {
                **item,
                "pipeline": pipeline,
                "answer": response["answer"],
                "refused": response["refused"],
                "contexts": response.get("contexts") or [],
                "latency_ms": response["latency_ms"],
                "wall_ms": int((time.perf_counter() - started) * 1000),
                "cost_usd": response["usage"]["cost_usd"],
                "tokens": response["usage"]["input_tokens"] + response["usage"]["output_tokens"],
                "attempts": response["attempts"],
                "key_fact_hit": key_fact_hit(item, response),
            }
        )
        flag = "REFUSED" if response["refused"] else "answered"
        print(
            f"  [{pipeline}] {n:>2}/{len(items)} {item['id']} {flag} in {response['latency_ms'] / 1000:.1f}s"
        )
    return records


def key_fact_hit(item: dict, response: dict) -> float | None:
    """Deterministic accuracy: share of the item's key facts present in the
    answer. For unanswerable items, 1.0 if the system refused, else 0.0.
    """
    if item["category"] == "unanswerable":
        return 1.0 if response["refused"] else 0.0
    facts = item.get("key_facts") or []
    if not facts:
        return None
    if response["refused"]:
        return 0.0
    answer = response["answer"].lower()
    return sum(1 for f in facts if f.lower() in answer) / len(facts)


# --------------------------------------------------------------- ragas ----
def _ragas_llm_and_embeddings():
    from openai import AsyncOpenAI
    from ragas.embeddings import embedding_factory
    from ragas.llms import llm_factory

    s = get_settings()
    if s.llm_provider == "ollama":
        # Ollama speaks the OpenAI API under /v1, so the same client works.
        client = AsyncOpenAI(base_url=f"{s.ollama_base_url.rstrip('/')}/v1", api_key="ollama")
    else:
        client = AsyncOpenAI(api_key=s.openai_api_key)
    # A judge should be at least as strong as the model it judges. A small
    # local model makes a noisy judge (e.g. faithfulness 0.5 on an answer that
    # is word-for-word from the context) — validate the judge before trusting it.
    llm = llm_factory(s.eval_judge_model or chat_model_name(s.llm_provider), client=client)

    if s.embedding_provider == "openai":
        embeddings = embedding_factory(
            "openai", embedding_model_name(), client=AsyncOpenAI(api_key=s.openai_api_key)
        )
    else:
        embeddings = embedding_factory("huggingface", embedding_model_name())
    return llm, embeddings


def score_with_ragas(records: list[dict], concurrency: int = 4) -> None:
    """Adds the four Ragas metrics to every answerable record, in place.

    faithfulness       — are the answer's claims supported by the retrieved context?
    answer_relevancy   — does the answer address the question?
    context_precision  — are the relevant chunks ranked at the top?
    context_recall     — does the context contain everything the reference answer needs?
    """
    from ragas.metrics.collections import (
        AnswerRelevancy,
        ContextPrecisionWithReference,
        ContextRecall,
        Faithfulness,
    )

    llm, embeddings = _ragas_llm_and_embeddings()
    metrics = {
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings),
        "context_precision": ContextPrecisionWithReference(llm=llm),
        "context_recall": ContextRecall(llm=llm),
    }
    semaphore = asyncio.Semaphore(concurrency)  # parallelism fights rate limits: cap in-flight calls

    async def one(name: str, record: dict) -> None:
        contexts = record["contexts"] or [""]
        kwargs = {
            "faithfulness": {
                "user_input": record["question"],
                "response": record["answer"],
                "retrieved_contexts": contexts,
            },
            "answer_relevancy": {"user_input": record["question"], "response": record["answer"]},
            "context_precision": {
                "user_input": record["question"],
                "reference": record["ground_truth"],
                "retrieved_contexts": contexts,
            },
            "context_recall": {
                "user_input": record["question"],
                "retrieved_contexts": contexts,
                "reference": record["ground_truth"],
            },
        }[name]
        async with semaphore:
            try:
                result = await metrics[name].ascore(**kwargs)
                value = float(result.value)
                record[name] = None if math.isnan(value) else round(value, 4)
            except Exception as exc:  # noqa: BLE001 - one bad judge call must not sink the run
                record[name] = None
                record.setdefault("ragas_errors", []).append(f"{name}: {exc}")

    async def run_all() -> None:
        await asyncio.gather(
            *(one(name, r) for r in records if r["category"] != "unanswerable" for name in metrics)
        )

    asyncio.run(run_all())


# ------------------------------------------------------------- summary ----
def _mean(values: list) -> float | None:
    values = [v for v in values if v is not None]
    return round(statistics.mean(values), 4) if values else None


def summarize(records: list[dict]) -> dict:
    answerable = [r for r in records if r["category"] != "unanswerable"]
    unanswerable = [r for r in records if r["category"] == "unanswerable"]
    latencies = sorted(r["latency_ms"] for r in records)
    summary = {
        "questions": len(records),
        "key_fact_accuracy": _mean([r["key_fact_hit"] for r in answerable]),
        "correct_refusals": _mean([r["key_fact_hit"] for r in unanswerable]),
        "false_refusals": _mean([1.0 if r["refused"] else 0.0 for r in answerable]),
        "mean_latency_s": round(statistics.mean(latencies) / 1000, 2) if latencies else None,
        # nearest-rank percentile: the smallest value >= 95% of the samples
        "p95_latency_s": round(latencies[math.ceil(0.95 * len(latencies)) - 1] / 1000, 2)
        if latencies
        else None,
        "mean_cost_usd": round(statistics.mean(r["cost_usd"] for r in records), 6) if records else None,
        "mean_tokens": round(statistics.mean(r["tokens"] for r in records)) if records else None,
        "mean_attempts": _mean([r["attempts"] for r in records]),
    }
    for name in RAGAS_METRICS:
        summary[name] = _mean([r.get(name) for r in answerable])
    summary["by_category"] = {
        cat: {
            "n": len(rs),
            "key_fact_accuracy": _mean([r["key_fact_hit"] for r in rs]),
            "mean_latency_s": round(statistics.mean(r["latency_ms"] for r in rs) / 1000, 2),
            **{name: _mean([r.get(name) for r in rs]) for name in RAGAS_METRICS},
        }
        for cat in sorted({r["category"] for r in records})
        for rs in [[r for r in records if r["category"] == cat]]
    }
    return summary


def fmt(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


# ----------------------------------------------------------------- save ---
def save_results(kind: str, payload: dict) -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    path = RESULTS_DIR / f"{kind}_{stamp}.json"
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path


def record_eval_run(kind: str, pipeline: str, retrieval_mode: str, num_questions: int, metrics: dict) -> None:
    """Best effort: store the run in Postgres (eval_runs). Skipped if the DB
    isn't reachable (e.g. running the script from the host).
    """
    try:
        from app.db.models import EvalRun
        from app.db.session import get_session_factory, init_db

        init_db()
        with get_session_factory()() as session:
            session.add(
                EvalRun(
                    kind=kind,
                    pipeline=pipeline,
                    retrieval_mode=retrieval_mode,
                    num_questions=num_questions,
                    metrics=metrics,
                )
            )
            session.commit()
    except Exception as exc:  # noqa: BLE001
        print(f"(eval run not stored in Postgres: {exc.__class__.__name__})")
