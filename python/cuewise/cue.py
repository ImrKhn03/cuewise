"""The result of one decision: calibrated probabilities per head, and the action the policy chose."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

from .policy import Policy

Action = Literal["end_turn", "hold", "wait", "interrupt", "ignore"]


@dataclass(frozen=True)
class Cue:
    end_of_turn: float | None = None
    """The caller has finished their turn."""
    will_continue: float | None = None
    """The caller will resume within 1 s (hold the reply)."""
    barge_in: float | None = None
    """While the agent speaks: the caller is taking the floor."""
    backchannel: float | None = None
    """While the agent speaks: a short acknowledgement ("uh-huh") that should not interrupt."""
    echo: float | None = None
    """While the agent speaks: the agent's own voice picked up by the caller's microphone."""
    request_stable: float | None = None
    """Reserved (later versions): the request will not change, so a draft reply can start."""
    action: Action = "wait"
    inference_ms: float = 0.0
    model: str = ""

    def as_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v is not None}


def decide(probabilities: dict[str, float], policy: Policy, agent_speaking: bool) -> Action:
    """Choose an action. Heads a model does not have are simply absent from `probabilities`."""
    if agent_speaking:
        barge_in = probabilities.get("barge_in")
        if barge_in is None:
            return "ignore"  # no floor-taking head: leave interruption handling to the host
        return "interrupt" if barge_in >= policy.barge_in_threshold else "ignore"
    will_continue = probabilities.get("will_continue")
    if will_continue is not None and will_continue >= policy.hold_threshold:
        return "hold"
    end_of_turn = probabilities.get("end_of_turn")
    if end_of_turn is not None and end_of_turn >= policy.end_of_turn_threshold:
        return "end_turn"
    return "wait"
