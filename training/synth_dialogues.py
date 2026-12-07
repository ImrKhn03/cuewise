"""Synthetic task-oriented call generator for Cuewise (stub: no paid API calls).

Pipeline, one dialogue at a time:

1. **Script** - an LLM writes a caller/agent phone call as JSON (``SCRIPT_SCHEMA``):
   turns split into chunks with the pause the speaker leaves after each chunk, natural
   fillers in the text, an optional listener backchannel and an optional caller
   barge-in. ``TemplateScriptWriter`` is an offline stand-in so the rest of the
   pipeline runs and is tested today; ``ClaudeScriptWriter`` documents the intended
   Batch API call and is not implemented (no paid calls from this repo yet).
2. **Timeline** - ``plan_timeline`` places every chunk on a two-channel clock with
   *controlled* timing: hold pauses inside turns, sampled gaps between turns,
   overlapping backchannels, caller barge-ins that cut the agent off, and echo of the
   agent's voice leaking into the caller channel (delayed and attenuated).
3. **Labels** - the caller channel is labelled with the same rules as AMI/ICSI
   (``labels.py``) plus an ``echo`` overlap class that only synthetic data can give.
4. **Audio** - a ``TTSBackend`` renders each chunk; the planner is re-run with real
   clip durations. Only the interface exists here.

``estimate_cost`` prices the LLM and TTS work for a target number of hours.

Usage:
    .venv/bin/python synth_dialogues.py --estimate --hours 50
    .venv/bin/python synth_dialogues.py --dry-run --n 20   # scripts, timelines, labels; no audio
"""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

import labels as L

OUT_DIR = Path(__file__).resolve().parent / "data" / "synth"
CALLER, AGENT = "caller", "agent"

SCRIPT_SCHEMA = {
    "type": "object",
    "required": ["scenario", "turns"],
    "properties": {
        "scenario": {"type": "string"},
        "turns": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["speaker", "chunks"],
                "properties": {
                    "speaker": {"enum": [CALLER, AGENT]},
                    "chunks": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["text", "pause_ms"],
                            "properties": {"text": {"type": "string"}, "pause_ms": {"type": "integer"}},
                        },
                    },
                    "listener_backchannel": {"type": ["string", "null"]},
                    "caller_barges_in": {"type": "boolean"},
                },
            },
        },
    },
}

SYSTEM_PROMPT = """You write realistic transcripts of customer phone calls to a voice agent.
Return JSON matching the schema. Split each turn into chunks at the places a real
caller would pause, and give each chunk the pause in milliseconds that follows it
(0 for the last chunk of a turn). Callers hesitate: use fillers ("uh", "um", "so"),
restarts, and mid-sentence pauses while they look up numbers or think, including
pauses after words that do not end a sentence. About one turn in five, the listener
gives a backchannel ("mm-hmm", "okay", "right"); about one agent turn in eight, the
caller barges in before the agent finishes. Never use real names, numbers or
addresses of real people or companies."""

SCENARIOS = (
    "refill a prescription at a pharmacy",
    "report a lost debit card and block it",
    "book a table for a group at a restaurant",
    "troubleshoot a home internet outage",
    "reschedule a dental appointment",
    "track a delayed parcel",
    "check the status of an insurance claim",
    "change the dates of a hotel booking",
)


@dataclass
class Chunk:
    text: str
    pause_ms: int = 0


@dataclass
class Turn:
    speaker: str
    chunks: list[Chunk]
    listener_backchannel: str | None = None
    caller_barges_in: bool = False


@dataclass
class Script:
    scenario: str
    turns: list[Turn]


class ScriptWriter(Protocol):
    def write(self, scenario: str, rng: random.Random) -> Script: ...


class TemplateScriptWriter:
    """Offline, deterministic script writer used for tests and dry runs."""

    CALLER_LINES = (
        ["Hi, I'm calling about", "uh, my order", "it hasn't arrived yet"],
        ["So the number is", "let me see", "four seven two nine"],
        ["Yeah, I think", "it was last Tuesday"],
        ["Okay great, and", "um, can you also check", "the delivery address"],
        ["No, that's everything, thanks"],
    )
    AGENT_LINES = (
        ["Thanks for calling.", "Can I have your reference number please?"],
        ["Got it.", "I can see the order here,", "it left the depot on Monday."],
        ["It should arrive within two working days.", "Is there anything else I can help with?"],
    )

    def write(self, scenario: str, rng: random.Random) -> Script:
        turns = [Turn(AGENT, [Chunk(t) for t in self.AGENT_LINES[0]])]
        for i, lines in enumerate(self.CALLER_LINES):
            chunks = [Chunk(t, rng.choice([150, 300, 600, 900]) if j < len(lines) - 1 else 0)
                      for j, t in enumerate(lines)]
            turns.append(Turn(CALLER, chunks, listener_backchannel="mm-hmm" if rng.random() < 0.3 else None))
            agent = self.AGENT_LINES[1 + i % 2]
            bc = rng.choice(["mm-hmm", "okay", "right"]) if rng.random() < 0.4 else None
            turns.append(Turn(AGENT, [Chunk(t) for t in agent], listener_backchannel=bc,
                              caller_barges_in=rng.random() < 0.15))
        return Script(scenario, turns)


class ClaudeScriptWriter:
    """Intended LLM writer (not implemented: this repo makes no paid calls yet).

    Plan: one Message Batches request per dialogue (50% cheaper, latency irrelevant),
    model ``claude-opus-5-5`` with structured output ``SCRIPT_SCHEMA``, ``SYSTEM_PROMPT``
    cached, user message = scenario + caller persona + target length. See ``estimate_cost``.
    """

    def write(self, scenario: str, rng: random.Random) -> Script:
        raise NotImplementedError("LLM script generation is disabled; use TemplateScriptWriter")


class TTSBackend(Protocol):
    """Render one chunk; return (16 kHz mono PCM16 bytes, duration_s)."""

    def synthesize(self, text: str, voice: str) -> tuple[bytes, float]: ...


@dataclass
class TimingConfig:
    words_per_s: tuple[float, float] = (2.2, 3.2)  # per-speaker speaking rate range
    pause_jitter: float = 0.2  # relative jitter on scripted pauses
    gap_median_s: float = 0.45  # turn-switch gap (lognormal)
    gap_sigma: float = 0.6
    overlap_switch_p: float = 0.1  # turn switches that start in overlap
    echo_p: float = 0.3  # agent chunks that leak into the caller channel
    echo_delay_s: tuple[float, float] = (0.03, 0.25)
    echo_atten_db: tuple[float, float] = (-30.0, -10.0)


@dataclass
class Timeline:
    words: dict[str, list[L.Word]] = field(default_factory=lambda: {CALLER: [], AGENT: []})
    echo: list[dict] = field(default_factory=list)  # {"start", "end", "delay_s", "atten_db"}
    render: list[dict] = field(default_factory=list)  # TTS jobs: channel, text, start, end

    @property
    def end(self) -> float:
        return max((w.end for ws in self.words.values() for w in ws), default=0.0)


def _place_chunk(tl: Timeline, speaker: str, text: str, start: float, rate: float, cut_at: float | None = None) -> float:
    toks = text.split()
    dur = len(toks) / rate
    step = dur / max(len(toks), 1)
    end = start
    for i, tok in enumerate(toks):
        ws, we = start + i * step, start + (i + 1) * step
        if cut_at is not None and ws >= cut_at:
            break
        we = min(we, cut_at) if cut_at is not None else we
        tl.words[speaker].append(L.Word(ws, we, tok))
        end = we
    tl.render.append({"channel": speaker, "text": text, "start": round(start, 3), "end": round(end, 3)})
    return end


def plan_timeline(script: Script, rng: random.Random, cfg: TimingConfig = TimingConfig()) -> Timeline:
    """Place a script on a two-channel clock with controlled pauses, overlaps and echo."""
    tl = Timeline()
    rate = {s: rng.uniform(*cfg.words_per_s) for s in (CALLER, AGENT)}
    t = 0.5
    for k, turn in enumerate(script.turns):
        nxt = script.turns[k + 1] if k + 1 < len(script.turns) else None
        barge = turn.speaker == AGENT and turn.caller_barges_in and nxt is not None and nxt.speaker == CALLER
        cut_at = None
        for j, ch in enumerate(turn.chunks):
            start = t
            if barge and j == len(turn.chunks) - 1:
                # Caller starts mid-chunk; the agent stops 0.3-0.6 s later.
                dur = len(ch.text.split()) / rate[AGENT]
                caller_onset = start + dur * rng.uniform(0.3, 0.6)
                cut_at = caller_onset + rng.uniform(0.3, 0.6)
            end = _place_chunk(tl, turn.speaker, ch.text, start, rate[turn.speaker], cut_at)
            if turn.speaker == AGENT and rng.random() < cfg.echo_p:
                d = rng.uniform(*cfg.echo_delay_s)
                tl.echo.append({"start": round(start + d, 3), "end": round(end + d, 3), "delay_s": round(d, 3),
                                "atten_db": round(rng.uniform(*cfg.echo_atten_db), 1)})
            if turn.listener_backchannel and j == 0 and len(turn.chunks) > 1:
                listener = AGENT if turn.speaker == CALLER else CALLER
                bc_start = start + (end - start) * rng.uniform(0.5, 0.8)
                _place_chunk(tl, listener, turn.listener_backchannel, bc_start, 2.5)
            pause = ch.pause_ms / 1000 * (1 + rng.uniform(-cfg.pause_jitter, cfg.pause_jitter))
            t = end + (pause if j < len(turn.chunks) - 1 else 0.0)
        if barge:
            t = caller_onset
        elif nxt is not None and nxt.speaker != turn.speaker and rng.random() < cfg.overlap_switch_p:
            t -= rng.uniform(0.05, 0.3)
        elif nxt is not None:
            t += max(0.1, rng.lognormvariate(0, cfg.gap_sigma) * cfg.gap_median_s)
    for ws in tl.words.values():
        ws.sort(key=lambda w: w.start)
    return tl


def label_timeline(tl: Timeline, dialogue_id: str) -> list[dict]:
    """Caller-side examples, using the corpus label rules plus synthetic echo events."""
    spurts = {s: L.build_spurts(s, ws) for s, ws in tl.words.items()}
    pauses, _ = L.label_pauses(spurts, tl.end + 2.0)
    overlaps, _ = L.label_overlaps(spurts)
    rows = []
    for e in pauses:
        if e.speaker == CALLER:
            rows.append({"id": f"synth/{dialogue_id}/pause/{e.t0:.3f}", "event": "pause", "decision_time": round(e.t0, 3),
                         "end_of_turn": e.end_of_turn, "will_continue": e.will_continue, "overlap_class": None,
                         "pause_s": None if e.pause_s is None else round(e.pause_s, 3)})
    for e in overlaps:
        if e.speaker == CALLER:
            rows.append({"id": f"synth/{dialogue_id}/overlap/{e.onset:.3f}", "event": "overlap",
                         "decision_time": round(e.decision_time, 3), "end_of_turn": None, "will_continue": None,
                         "overlap_class": e.overlap_class})
    caller = spurts[CALLER]
    for ev in tl.echo:
        if not any(s.start < ev["start"] + L.OVERLAP_DECISION_S and s.end > ev["start"] for s in caller):
            rows.append({"id": f"synth/{dialogue_id}/echo/{ev['start']:.3f}", "event": "overlap",
                         "decision_time": round(ev["start"] + L.OVERLAP_DECISION_S, 3), "end_of_turn": None,
                         "will_continue": None, "overlap_class": "echo", "echo": ev})
    for r in rows:
        a, b = L.context_window(r["decision_time"])
        r.update(corpus="synth", session=dialogue_id, speaker=CALLER, audio_start=round(a, 3), audio_end=round(b, 3))
    return sorted(rows, key=lambda r: r["decision_time"])


# --- cost estimate -------------------------------------------------------------------

# Claude prices (USD per 1M tokens, input/output) from the Claude API reference cached
# 2026-11-03; the Message Batches API halves both.
LLM_PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}
BATCH_DISCOUNT = 0.5
# TTS list prices (USD per 1M characters). ASSUMPTIONS from public price pages as last
# known; verify before buying, and check each provider's terms on training models with
# its output. Local open-weights TTS has no per-character fee.
TTS_PRICES = {
    "local open-weights (e.g. Kokoro-82M Apache-2.0, Piper MIT)": 0.0,
    "OpenAI tts-1": 15.0,
    "Google Cloud TTS Chirp 3 HD": 30.0,
    "OpenAI tts-1-hd": 30.0,
    "ElevenLabs API (mid tier, ~$0.18 per 1k chars)": 180.0,
}


@dataclass
class CostAssumptions:
    minutes_per_dialogue: float = 3.0
    speech_words_per_minute: float = 150.0  # while someone is talking
    speech_fraction: float = 0.8  # the rest is pauses and gaps
    chars_per_word: float = 5.7  # incl. space and punctuation
    script_tokens_per_word: float = 2.6  # transcript tokens plus JSON and pause markup
    thinking_tokens_per_dialogue: int = 800  # thinking cannot be disabled on Opus 5.5
    prompt_tokens_per_dialogue: int = 1800  # system prompt + schema + scenario
    retry_overhead: float = 1.15  # rejected or regenerated scripts


def estimate_cost(hours: float, a: CostAssumptions = CostAssumptions()) -> dict:
    dialogues = hours * 60 / a.minutes_per_dialogue
    words = hours * 60 * a.speech_words_per_minute * a.speech_fraction
    chars = words * a.chars_per_word
    tok_in = dialogues * a.prompt_tokens_per_dialogue * a.retry_overhead
    tok_out = (words * a.script_tokens_per_word + dialogues * a.thinking_tokens_per_dialogue) * a.retry_overhead
    llm = {
        m: {"standard": round((tok_in * pi + tok_out * po) / 1e6, 2),
            "batch": round((tok_in * pi + tok_out * po) / 1e6 * BATCH_DISCOUNT, 2)}
        for m, (pi, po) in LLM_PRICES.items()
    }
    tts = {k: round(chars * a.retry_overhead * p / 1e6, 2) for k, p in TTS_PRICES.items()}
    return {
        "hours": hours,
        "dialogues": round(dialogues),
        "spoken_words": round(words),
        "tts_characters": round(chars * a.retry_overhead),
        "llm_input_tokens": round(tok_in),
        "llm_output_tokens": round(tok_out),
        "llm_usd": llm,
        "tts_usd": tts,
        "assumptions": asdict(a),
    }


def dry_run(n: int, seed: int, out_dir: Path = OUT_DIR) -> dict:
    rng = random.Random(seed)
    writer = TemplateScriptWriter()
    out_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    with open(out_dir / "dry_run.jsonl", "w") as f:
        for i in range(n):
            script = writer.write(SCENARIOS[i % len(SCENARIOS)], rng)
            tl = plan_timeline(script, rng)
            rows = label_timeline(tl, f"d{i:05d}")
            for r in rows:
                key = r["overlap_class"] or ("eot" if r["end_of_turn"] else "hold")
                counts[key] = counts.get(key, 0) + 1
            f.write(json.dumps({"id": f"d{i:05d}", "script": asdict(script), "render": tl.render,
                                "echo": tl.echo, "labels": rows}) + "\n")
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--estimate", action="store_true", help="print the cost estimate")
    ap.add_argument("--hours", type=float, default=50.0)
    ap.add_argument("--dry-run", action="store_true", help="offline scripts + timelines + labels, no audio")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.estimate or not args.dry_run:
        print(json.dumps(estimate_cost(args.hours), indent=2))
    if args.dry_run:
        print(json.dumps(dry_run(args.n, args.seed), indent=2))


if __name__ == "__main__":
    main()
