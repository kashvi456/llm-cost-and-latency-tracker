"""Per-model pricing loaded from pricing.json.

Rates are in USD per one million tokens. A model with no entry has unknown
pricing: its cost is reported as None (never silently as zero).
"""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Rate:
    input_per_mtok: float
    output_per_mtok: float
    cached_input_per_mtok: float | None = None


class PricingTable:
    def __init__(self, rates: dict[tuple[str, str], Rate], source: str = "") -> None:
        self._rates = rates
        self.source = source

    @classmethod
    def load(cls, path: str | Path) -> "PricingTable":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        rates: dict[tuple[str, str], Rate] = {}
        for provider, models in data.get("providers", {}).items():
            for model, entry in models.items():
                rates[(provider, model)] = Rate(
                    input_per_mtok=float(entry["input_per_mtok"]),
                    output_per_mtok=float(entry["output_per_mtok"]),
                    cached_input_per_mtok=(
                        float(entry["cached_input_per_mtok"])
                        if entry.get("cached_input_per_mtok") is not None
                        else None
                    ),
                )
        return cls(rates, source=str(path))

    def get(self, provider: str, model: str) -> Rate | None:
        return self._rates.get((provider, model))

    def cost(
        self,
        provider: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cached_tokens: int = 0,
    ) -> float | None:
        """Cost in USD, or None if the model has no pricing entry."""
        rate = self.get(provider, model)
        if rate is None:
            return None
        cached = min(max(cached_tokens, 0), prompt_tokens)
        uncached = prompt_tokens - cached
        cached_rate = (
            rate.cached_input_per_mtok
            if rate.cached_input_per_mtok is not None
            else rate.input_per_mtok
        )
        total = (
            uncached * rate.input_per_mtok
            + cached * cached_rate
            + completion_tokens * rate.output_per_mtok
        )
        return total / 1_000_000
