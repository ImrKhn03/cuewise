"""The result of one decision: calibrated probabilities per head, and the action the policy chose."""
from __future__ import annotations

import math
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
    """Optional score for speculative drafting. A draft still needs a confirmed turn end."""
    language: str | None = None
    """The language the caller is speaking (ISO 639-3 code such as "eng" or "hin")."""
    language_probability: float | None = None
    """How sure the model is of `language`."""
    phone_line: float | None = None
    """The caller's audio came over a narrowband telephone line."""
    noise: float | None = None
    """There is loud noise around the caller."""
    speaking_rate: float | None = None
    """How fast the caller speaks, in syllables a second."""
    sentence_complete: float | None = None
    """The caller's last sentence is grammatically complete (not cut off mid-sentence, not ending on "um"). A fact
    about the words; whether the caller has finished their turn is `end_of_turn`."""
    reply_after_ms: float | None = None
    """With a policy that counts silence: how long the caller's silence must last, from the end of their speech, before
    the agent replies, if the caller says nothing more. 0: reply now."""
    action: Action = "wait"
    inference_ms: float = 0.0
    model: str = ""
    voice_activity: float | None = None
    """Recent speech on the microphone. This can include speech from a loudspeaker."""
    language_probability_in_list: float | None = None
    """The selected language's share of the requested languages' combined score."""
    language_list_mass: float | None = None
    """How much of the original probability distribution the list covers."""
    unrestricted_language: str | None = None
    unrestricted_language_probability: float | None = None
    outside_language_list: bool | None = None
    """True when the unrestricted winner is absent from the supplied list."""

    def as_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v is not None}


def log_odds(probability: float) -> float:
    p = min(max(probability, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def needed_silence_ms(end_of_turn: float, policy: Policy) -> float:
    """How long the caller's silence must be for this end-of-turn score to be enough: 0 when the score is enough as it
    stands, infinite when it is not and the policy does not count silence."""
    if end_of_turn >= policy.threshold:
        return 0.0
    if not policy.silence_slope:
        return math.inf
    return (log_odds(policy.threshold) - log_odds(end_of_turn)) / policy.silence_slope * 1000.0


def holds(probabilities: dict[str, float], policy: Policy) -> bool:
    will_continue = probabilities.get("will_continue")
    return will_continue is not None and will_continue >= policy.hold_threshold


def reply_after_ms(probabilities: dict[str, float], policy: Policy) -> float | None:
    """The length of silence at which `decide` says "end_turn" for these scores; None when the policy has neither a timeout
    nor a silence slope or the model has no end-of-turn head."""
    end_of_turn = probabilities.get("end_of_turn")
    if end_of_turn is None or not (policy.silence_slope or policy.timeout_ms):
        return None
    held = policy.max_hold_ms if holds(probabilities, policy) else 0
    deadline = max(needed_silence_ms(end_of_turn, policy), held)
    if policy.timeout_ms:
        deadline = min(deadline, policy.timeout_ms)
    return float(math.ceil(deadline))


def decide(probabilities: dict[str, float], policy: Policy, agent_speaking: bool, silence_ms: float = 0.0) -> Action:
    """Choose an action. Heads a model does not have are simply absent from `probabilities`. `silence_ms` is how long
    the caller has been silent, when the host knows it (0: not known)."""
    if agent_speaking:
        barge_in = probabilities.get("barge_in")
        if barge_in is None:
            return "ignore"  # no floor-taking head: leave interruption handling to the host
        echo = probabilities.get("echo")
        if echo is not None and echo >= policy.echo_threshold:
            return "ignore"  # the agent's own voice coming back through the caller's microphone
        return "interrupt" if barge_in >= policy.barge_threshold else "ignore"
    if probabilities.get("end_of_turn") is not None and policy.timeout_ms and silence_ms >= policy.timeout_ms:
        return "end_turn"
    held_long_enough = silence_ms > 0 and silence_ms >= policy.max_hold_ms
    if holds(probabilities, policy) and not held_long_enough:
        return "hold"
    end_of_turn = probabilities.get("end_of_turn")
    if end_of_turn is not None and silence_ms >= needed_silence_ms(end_of_turn, policy):
        return "end_turn"
    return "wait"
