# Cuewise

A small local model that tells a voice agent **when to speak, wait, hold or yield**. Attach it to any
speech-to-text, language model and text-to-speech stack; it runs on the CPU next to your agent.

> Status: **pre-release (v0.0.1)**. The runtime, decision policy and integrations work today with Pipecat's
> Smart Turn v3.2 as a stand-in model. Cuewise's own weights (`cuewise-en-v0`, English) are in training.

## What it decides

At each pause in the caller's speech, Cuewise returns calibrated probabilities and an action:

| Head | Question | Action it drives |
|---|---|---|
| `end_of_turn` | Has the caller finished? | `end_turn` (reply now) or `wait` |
| `will_continue` | Will the caller resume within a second? | `hold` (don't start the reply yet) |
| `barge_in` / `backchannel` / `echo` | While the agent speaks: is this an interruption, an "uh-huh", or the agent's own voice? | `interrupt` or `ignore` |

Heads a model does not have are left out, and the host keeps its own behaviour for them.

## Quick start

```bash
pip install cuewise            # not yet on PyPI; for now: pip install -e .
```

```python
from cuewise import Cuewise

cw = Cuewise.load("smart-turn-v3.2")       # downloads and verifies the model once, then works offline
session = cw.session(sample_rate=16000)    # 8 kHz telephone audio is resampled for you

session.push_audio(pcm_chunk)              # caller audio, PCM16 bytes or numpy
session.agent_speaking(False)
cue = session.at_pause()                   # call when your VAD sees a pause
if cue.action == "end_turn":
    start_reply()
```

## Plug into a framework

**Pipecat** (replaces Smart Turn in the user aggregator):

```python
from cuewise.integrations.pipecat import CuewiseTurnAnalyzer
turn_analyzer = CuewiseTurnAnalyzer()
```

**LiveKit Agents** (a streaming turn detector):

```python
from cuewise.integrations.livekit import CuewiseTurnDetector
session = AgentSession(..., turn_handling={"turn_detection": CuewiseTurnDetector()})
```

## Settings

Pass a `Policy` or a TOML file to `Cuewise.load(policy=...)`:

```toml
[cuewise]
end_of_turn_threshold = 0.5   # higher = fewer cut-offs, slower replies
hold_threshold = 0.5          # will_continue probability that holds the reply
max_hold_ms = 1500            # never hold longer than this after a pause
barge_in_threshold = 0.7      # floor-taking probability that interrupts the agent
```

`suggested_settings(words, next_answer=...)` returns provider hints: a speaking-rate multiplier kept within
0.85-1.15, a longer end-of-turn silence when the caller is about to read out digits or an address, and STT
keyword hints.

## Licence

Apache-2.0 for code and Cuewise weights. Third-party components and their licences are listed in `NOTICE`.
