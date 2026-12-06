"""Runs the four Ragas metrics against eval/golden_dataset.json for ONE
pipeline + retrieval mode, plus deterministic key-fact accuracy, refusal
correctness, latency and cost.

    docker compose exec api python -m eval.run_ragas                      # agent, hybrid+rerank
    docker compose exec api python -m eval.run_ragas --pipeline naive --mode vector
    docker compose exec api python -m eval.run_ragas --limit 5            # quick smoke run

Measuring the retrieval before/after (check point 5): run it once with
--mode vector and once with --mode hybrid+rerank and compare
context_precision / context_recall.
"""

import argparse

from eval.common import (
    RAGAS_METRICS,
    ApiClient,
    fmt,
    load_dataset,
    record_eval_run,
    run_pipeline,
    save_results,
    score_with_ragas,
    summarize,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--pipeline", choices=["agent", "naive"], default="agent")
    parser.add_argument("--mode", choices=["vector", "hybrid", "hybrid+rerank"], default="hybrid+rerank")
    parser.add_argument("--limit", type=int, default=None, help="Only the first N questions.")
    parser.add_argument("--no-ragas", action="store_true", help="Skip the LLM-judged metrics (fast, free).")
    args = parser.parse_args()

    items = load_dataset(limit=args.limit)
    print(f"Running {len(items)} questions through '{args.pipeline}' ({args.mode})…")
    records = run_pipeline(ApiClient(), items, args.pipeline, args.mode)

    if not args.no_ragas:
        print("Scoring with Ragas (LLM-as-judge)…")
        score_with_ragas(records)

    summary = summarize(records)
    print(f"\n=== {args.pipeline} · {args.mode} · {len(records)} questions ===")
    for name in (*RAGAS_METRICS, "key_fact_accuracy", "correct_refusals", "false_refusals"):
        print(f"  {name:<20} {fmt(summary[name])}")
    print(
        f"  {'mean latency':<20} {fmt(summary['mean_latency_s'])} s   (p95 {fmt(summary['p95_latency_s'])} s)"
    )
    print(f"  {'mean cost':<20} ${summary['mean_cost_usd']:.5f} per question")

    path = save_results(
        f"ragas_{args.pipeline}_{args.mode.replace('+', '-')}",
        {"pipeline": args.pipeline, "retrieval_mode": args.mode, "summary": summary, "records": records},
    )
    record_eval_run("ragas", args.pipeline, args.mode, len(records), summary)
    print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()
