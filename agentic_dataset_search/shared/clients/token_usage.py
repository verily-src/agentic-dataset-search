"""Model requests and their token counts, priced at list prices.

Records store tokens, and dollars are derived here.

  Usage                    the requests behind a query, a verdict or a run
  +-- Request (many)       the unit a provider prices
      +-- model
      +-- Tokens           counts alone, with no model and so no price

Prices:
- LLMs: their developer's first-party API price, from litellm.
- Index models: DeepInfra's rate for the same checkpoint, since they have no
  first-party API.
- Cache writes: each provider's default lifetime, five minutes for Anthropic
  and thirty for OpenAI, so there is one write rate.
"""

from collections.abc import Iterable
from collections.abc import Mapping
import dataclasses
from typing import TYPE_CHECKING
from typing import Self

import litellm
import litellm.types.utils

if TYPE_CHECKING:
    import claude_agent_sdk


@dataclasses.dataclass(frozen=True)
class Tokens:
    """One request's token counts."""

    input_tokens: int
    output_tokens: int
    cache_read_input_tokens: int
    cache_creation_input_tokens: int

    @classmethod
    def zero(cls) -> Self:
        """Returns a count of no tokens."""
        return cls(0, 0, 0, 0)

    @classmethod
    def from_dict(cls, d: dict) -> Self:
        """Reads a stored record, which holds every field."""
        return cls(**{f.name: d[f.name] for f in dataclasses.fields(cls)})

    @classmethod
    def from_anthropic(cls, usage: dict) -> Self:
        """Reads an Anthropic API usage.

        The cache fields are absent or null when nothing was cached. Raises
        on a one-hour cache write, which nothing here requests.
        """
        cache_creation = usage.get("cache_creation")
        if cache_creation and cache_creation["ephemeral_1h_input_tokens"]:
            raise ValueError(f"Unexpected one-hour cache write in {usage}")
        return cls(
            input_tokens=usage["input_tokens"],
            output_tokens=usage["output_tokens"],
            cache_read_input_tokens=usage.get("cache_read_input_tokens") or 0,
            cache_creation_input_tokens=usage.get("cache_creation_input_tokens")
            or 0,
        )

    @classmethod
    def from_claude_code(cls, entry: claude_agent_sdk.ModelUsage) -> Self:
        """Reads a per-model usage entry of Claude Code's result message."""
        return cls(
            input_tokens=entry["inputTokens"],
            output_tokens=entry["outputTokens"],
            cache_read_input_tokens=entry["cacheReadInputTokens"],
            cache_creation_input_tokens=entry["cacheCreationInputTokens"],
        )

    @classmethod
    def from_gemini(cls, usage: dict) -> Self:
        """Reads a Gemini usageMetadata.

        Gemini's prompt count includes its cached part, and it counts the
        answer and the thinking apart. Output here is both.
        """
        cached = usage.get("cachedContentTokenCount", 0)
        return cls(
            input_tokens=usage["promptTokenCount"] - cached,
            output_tokens=usage.get("candidatesTokenCount", 0)
            + usage.get("thoughtsTokenCount", 0),
            cache_read_input_tokens=cached,
            cache_creation_input_tokens=0,
        )

    @classmethod
    def from_codex(cls, usage: dict) -> Self:
        """Reads a Codex usage, whose input count includes its cached parts.

        cache_write_input_tokens is absent or null when nothing was written.
        """
        cached = usage["cached_input_tokens"]
        written = usage.get("cache_write_input_tokens") or 0
        return cls(
            usage["input_tokens"] - cached - written,
            usage["output_tokens"],
            cached,
            written,
        )

    def __str__(self) -> str:
        return (
            f"{self.input_tokens:,} input, "
            f"{self.cache_read_input_tokens:,} cache read, "
            f"{self.cache_creation_input_tokens:,} cache write, "
            f"{self.output_tokens:,} output tokens"
        )


def model_name(model: str) -> str:
    """Returns the model id without Vertex's @version suffix.

    Names from different sources then match, and litellm can price them.
    """
    return model.split("@", maxsplit=1)[0]


# DeepInfra's price per input token. litellm doesn't list these models.
_DEEPINFRA_INPUT_PRICES = {
    "nvidia/Nemotron-3.5-Embed-8B-BF16": 0.035e-6,
    "nvidia/Nemotron-3.5-Rerank-8B-BF16": 0.050e-6,
}
litellm.register_model(
    {
        f"deepinfra/{model}": {
            "litellm_provider": "deepinfra",
            "input_cost_per_token": price,
            "output_cost_per_token": 0.0,
            "cache_read_input_token_cost": 0.0,
            "cache_creation_input_token_cost": 0.0,
        }
        for model, price in _DEEPINFRA_INPUT_PRICES.items()
    }
)


def _price(model: str, tokens: Tokens) -> float:
    model = model_name(model)
    if model in _DEEPINFRA_INPUT_PRICES:
        model = f"deepinfra/{model}"
    elif model.startswith("gemini"):
        model = f"vertex_ai/{model}"
    # litellm takes the prompt as every input token, then splits out the
    # cached and cache-write parts.
    prompt = (
        tokens.input_tokens
        + tokens.cache_read_input_tokens
        + tokens.cache_creation_input_tokens
    )
    usage = litellm.Usage(
        prompt_tokens=prompt,
        completion_tokens=tokens.output_tokens,
        total_tokens=prompt + tokens.output_tokens,
        prompt_tokens_details=litellm.types.utils.PromptTokensDetailsWrapper(
            text_tokens=tokens.input_tokens,
            cached_tokens=tokens.cache_read_input_tokens,
            cache_creation_tokens=tokens.cache_creation_input_tokens,
        ),
        cache_read_input_tokens=tokens.cache_read_input_tokens,
        cache_creation_input_tokens=tokens.cache_creation_input_tokens,
    )
    return sum(litellm.cost_per_token(model=model, usage_object=usage))


@dataclasses.dataclass(frozen=True)
class Request:
    """One model request."""

    model: str
    tokens: Tokens

    def cost_usd(self) -> float:
        """Returns the list price in dollars."""
        return _price(self.model, self.tokens)

    def to_dict(self) -> dict:
        """Returns the record to store."""
        return {"model": self.model, **dataclasses.asdict(self.tokens)}

    @classmethod
    def from_dict(cls, d: dict) -> Self:
        """Reads a record that to_dict wrote."""
        return cls(d["model"], Tokens.from_dict(d))


def _sum_tokens(tokens: list[Tokens]) -> Tokens:
    return Tokens(
        input_tokens=sum(t.input_tokens for t in tokens),
        output_tokens=sum(t.output_tokens for t in tokens),
        cache_read_input_tokens=sum(t.cache_read_input_tokens for t in tokens),
        cache_creation_input_tokens=sum(
            t.cache_creation_input_tokens for t in tokens
        ),
    )


def _subtract_tokens(a: Tokens, b: Tokens) -> Tokens:
    return Tokens(
        input_tokens=a.input_tokens - b.input_tokens,
        output_tokens=a.output_tokens - b.output_tokens,
        cache_read_input_tokens=(
            a.cache_read_input_tokens - b.cache_read_input_tokens
        ),
        cache_creation_input_tokens=(
            a.cache_creation_input_tokens - b.cache_creation_input_tokens
        ),
    )


@dataclasses.dataclass(frozen=True)
class Usage:
    """The model requests behind some work."""

    requests: tuple[Request, ...]

    @classmethod
    def empty(cls) -> Self:
        """Returns a usage of no requests."""
        return cls(())

    @classmethod
    def of(cls, model: str, tokens: Tokens) -> Self:
        """Returns a usage of one request."""
        return cls((Request(model, tokens),))

    @classmethod
    def sum(cls, usages: Iterable[Usage]) -> Usage:
        """Returns one usage holding every request of the usages."""
        return Usage(tuple(r for usage in usages for r in usage.requests))

    @classmethod
    def from_dict(cls, d: list[dict]) -> Self:
        """Reads a record that to_dict wrote."""
        return cls(tuple(Request.from_dict(r) for r in d))

    def to_dict(self) -> list[dict]:
        """Returns the record to store, one entry per request."""
        return [r.to_dict() for r in self.requests]

    def __add__(self, other: Usage) -> Usage:
        return Usage(self.requests + other.requests)

    def cost_usd(self) -> float:
        """Returns the list price in dollars, each request priced on its own."""
        # Providers charge long-context rates past a per-request threshold, so
        # the summed tokens priced as one huge request would cost more.
        return sum(r.cost_usd() for r in self.requests)

    def tokens_by_model(self) -> dict[str, Tokens]:
        """Returns each model's summed counts, for display only.

        Sums can't be priced, since prices apply per request.
        """
        by_model: dict[str, list[Tokens]] = {}
        for r in self.requests:
            by_model.setdefault(r.model, []).append(r.tokens)
        return {
            model: _sum_tokens(tokens)
            for model, tokens in sorted(by_model.items())
        }

    def __str__(self) -> str:
        by_model = self.tokens_by_model()
        if not by_model:
            return "no tokens"
        return "; ".join(f"{model}: {t}" for model, t in by_model.items())


class LoggedUsageExceedsSessionError(ValueError):
    """A session's logged requests add up to more than its own token count."""


def remainder(session_tokens: Mapping[str, Tokens], logged: Usage) -> Usage:
    """Returns a session's per-model tokens minus its logged requests.

    Each model's remainder is one request, since a harness reports only a
    session total for the requests its log misses.

    Raises:
        LoggedUsageExceedsSessionError: The logged requests exceed the
            session's tokens.
    """
    logged_by_model = logged.tokens_by_model()
    requests = []
    for model in sorted(set(session_tokens) | set(logged_by_model)):
        diff = _subtract_tokens(
            session_tokens.get(model, Tokens.zero()),
            logged_by_model.get(model, Tokens.zero()),
        )
        counts = dataclasses.astuple(diff)
        if any(c < 0 for c in counts):
            raise LoggedUsageExceedsSessionError(
                f"{model}: the logged requests exceed the session's tokens"
            )
        if any(counts):
            requests.append(Request(model, diff))
    return Usage(tuple(requests))
