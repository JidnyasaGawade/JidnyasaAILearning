"""Token usage and cost per request — latency and cost are evaluation
metrics too, and the naive-vs-agentic comparison is meaningless without them.
"""

from langchain_core.callbacks import UsageMetadataCallbackHandler

from app.core.config import get_settings


def new_usage_handler() -> UsageMetadataCallbackHandler:
    """Pass in `config={"callbacks": [handler]}`; it records the token usage
    of every chat-model call made inside that run, keyed by model name.
    """
    return UsageMetadataCallbackHandler()


def _price_for(model: str) -> list[float] | None:
    prices = get_settings().llm_prices_per_1m
    if model in prices:
        return prices[model]
    # Providers report dated names, e.g. "gpt-4o-mini-2024-07-18".
    for name, price in sorted(prices.items(), key=lambda kv: -len(kv[0])):
        if model.startswith(name):
            return price
    return None


def summarize_usage(handler: UsageMetadataCallbackHandler) -> dict:
    input_tokens = output_tokens = 0
    cost = 0.0
    unpriced: list[str] = []
    for model, usage in handler.usage_metadata.items():
        i, o = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
        input_tokens += i
        output_tokens += o
        price = _price_for(model)
        if price is None:
            unpriced.append(model)  # local (Ollama) models, or a model missing from LLM_PRICES_PER_1M
            continue
        cost += i / 1_000_000 * price[0] + o / 1_000_000 * price[1]
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": round(cost, 6),
        "models": sorted(handler.usage_metadata),
        "unpriced_models": unpriced,
    }
