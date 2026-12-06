"""Decision policy: turns calibrated head probabilities into an action, under the caller's risk budget.

Settings come from constructor arguments or a TOML file (`Policy.from_toml("cuewise.toml")`):

    [cuewise]
    end_of_turn_threshold = 0.5   # higher = fewer cut-offs, slower replies
    hold_threshold = 0.5          # will_continue probability that holds the reply
    max_hold_ms = 1500            # never hold longer than this after a pause
    barge_in_threshold = 0.7      # floor-taking probability that interrupts the agent
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class Policy:
    end_of_turn_threshold: float = 0.5
    hold_threshold: float = 0.5
    max_hold_ms: int = 1500
    barge_in_threshold: float = 0.7

    def __post_init__(self) -> None:
        for name in ("end_of_turn_threshold", "hold_threshold", "barge_in_threshold"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1, got {value}")
        if not 0 <= self.max_hold_ms <= 10_000:
            raise ValueError(f"max_hold_ms must be between 0 and 10000, got {self.max_hold_ms}")

    @classmethod
    def from_toml(cls, path: str | Path) -> "Policy":
        with open(path, "rb") as handle:
            table = tomllib.load(handle).get("cuewise", {})
        known = {f.name for f in fields(cls)}
        unknown = set(table) - known
        if unknown:
            raise ValueError(f"Unknown cuewise settings: {', '.join(sorted(unknown))}")
        return cls(**table)
