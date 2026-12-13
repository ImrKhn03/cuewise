"""Decision policy: turns calibrated head probabilities into an action, under the caller's risk budget.

Settings come from constructor arguments or a TOML file (`Policy.from_toml("cuewise.toml")`):

    [cuewise]
    end_of_turn_threshold = 0.65  # higher = fewer cut-offs, slower replies
    silence_slope = 0.29          # how much each second of the caller's silence counts towards replying
    hold_threshold = 0.5          # will_continue probability that holds the reply
    max_hold_ms = 1500            # never hold longer than this after a pause
    barge_in_threshold = 0.7      # floor-taking probability that interrupts the agent
    echo_threshold = 0.5          # echo probability above which a "barge-in" is taken for the agent's own voice

The reply rule: the agent replies once log-odds(end_of_turn) + silence_slope x seconds of silence reaches
log-odds(end_of_turn_threshold). A sure score replies at once; an unsure one replies after a longer silence. The
silence is what the host passes as `silence_ms`. Without it, or with a slope of 0, only the score counts. Left
out, `end_of_turn_threshold` and `silence_slope` are the pair measured for the model and stored in its file: the pair
that replies fastest on recorded calls while cutting in no more often than Smart Turn does (0.5 and 0 when the file
has none). Set either one and the other still comes from the file, so move them together.
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, fields
from pathlib import Path


DEFAULT_END_OF_TURN_THRESHOLD = 0.5  # for a model file that names none


@dataclass(frozen=True)
class Policy:
    end_of_turn_threshold: float | None = None
    silence_slope: float | None = None
    hold_threshold: float = 0.5
    max_hold_ms: int = 1500
    barge_in_threshold: float = 0.7
    echo_threshold: float = 0.5

    def __post_init__(self) -> None:
        for name in ("end_of_turn_threshold", "hold_threshold", "barge_in_threshold", "echo_threshold"):
            value = getattr(self, name)
            if value is None and name == "end_of_turn_threshold":
                continue  # the model's own
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1, got {value}")
        if self.silence_slope is not None and not 0.0 <= self.silence_slope <= 100.0:
            raise ValueError(f"silence_slope must be between 0 and 100, got {self.silence_slope}")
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

    @property
    def threshold(self) -> float:
        """The end-of-turn threshold in force: the one set, else the default for a model that names none."""
        return DEFAULT_END_OF_TURN_THRESHOLD if self.end_of_turn_threshold is None else self.end_of_turn_threshold
