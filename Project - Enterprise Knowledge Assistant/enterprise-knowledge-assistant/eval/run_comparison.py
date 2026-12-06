"""Runs the golden dataset through BOTH the naive pipeline (app/naive) and
the agentic graph (app/agent), with the same retrieval mode, and reports
Ragas metrics plus accuracy, refusals, mean latency and cost per question
for each — overall and per question category.

This is the number that answers "was agentic worth it?" with evidence
instead of assumption. Expect agentic to win on jargon / multi-document /
unanswerable questions and to lose on latency and cost for simple ones.

    docker compose exec api python -m eval.run_comparison
    docker compose exec api python -m eval.run_comparison --no-ragas   # fast, no judge cost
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

ROWS = (
    *RAGAS_METRICS,
    "key_fact_accuracy",
    "correct_refusals",
    "false_refusals",
    "mean_latency_s",
    "p95_latency_s",
    "mean_cost_usd",
    "mean_tokens",
    "mean_attempts",
)


def markdown_report(mode: str, naive: dict, agent: dict) -> str:
    lines = [
        f"# Naive vs agentic — retrieval mode `{mode}`",
        "",
        "| Metric | Naive (v1) | Agentic (v2) |",
        "|---|---|---|",
        *[f"| {row} | {fmt(naive[row])} | {fmt(agent[row])} |" for row in ROWS],
        "",
        "## By category (key-fact accuracy · mean latency s)",
        "",
        "| Category | n | Naive | Agentic |",
        "|---|---|---|---|",
    ]
    for cat, n_stats in naive["by_category"].items():
        a_stats = agent["by_category"][cat]
        lines.append(
            f"| {cat} | {n_stats['n']} | {fmt(n_stats['key_fact_accuracy'])} · {n_stats['mean_latency_s']}s "
            f"| {fmt(a_stats['key_fact_accuracy'])} · {a_stats['mean_latency_s']}s |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--mode", choices=["vector", "hybrid", "hybrid+rerank"], default="hybrid+rerank")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-ragas", action="store_true", help="Skip the LLM-judged metrics (fast, free).")
    args = parser.parse_args()

    items = load_dataset(limit=args.limit)
    client = ApiClient()
    print(f"Comparing on {len(items)} questions, retrieval mode '{args.mode}'")
    naive_records = run_pipeline(client, items, "naive", args.mode)
    agent_records = run_pipeline(client, items, "agent", args.mode)

    if not args.no_ragas:
        print("Scoring both with Ragas (LLM-as-judge)…")
        score_with_ragas(naive_records)
        score_with_ragas(agent_records)

    naive, agent = summarize(naive_records), summarize(agent_records)
    report = markdown_report(args.mode, naive, agent)
    print("\n" + report)

    path = save_results(
        f"comparison_{args.mode.replace('+', '-')}",
        {
            "retrieval_mode": args.mode,
            "naive": naive,
            "agent": agent,
            "records": naive_records + agent_records,
        },
    )
    path.with_suffix(".md").write_text(report, encoding="utf-8")
    record_eval_run("comparison", "both", args.mode, len(items), {"naive": naive, "agent": agent})
    print(f"Saved: {path} (+ .md report)")


if __name__ == "__main__":
    main()
