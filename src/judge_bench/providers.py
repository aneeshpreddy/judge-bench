"""Async LLM provider wrappers (Phase 2).

TODO: implement
- Async clients for Gemini (`google-genai` SDK), Anthropic and OpenAI behind one
  interface that takes a prompt plus a Pydantic output model and returns the parsed
  result, the raw text, and usage.
- Structured output using the judge models' JSON schemas (`schemas.HolisticGrade`, ...).
- Hand-rolled retry with exponential backoff and jitter on rate limits and 5xx errors.
- An asyncio.Semaphore capped by JUDGE_BENCH_MAX_CONCURRENCY.
- Token counts as reported by the API, priced with `config/pricing.yaml` via
  `schemas.PricingTable.cost_usd` (CONTRACT.md [A7]), plus latency in ms.
- An on-disk response cache under JUDGE_BENCH_CACHE_DIR, keyed by a hash of the request.
"""
