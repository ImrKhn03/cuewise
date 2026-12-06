"""Line-oriented worker for hosts that are not written in Python (e.g. a Node.js voice engine).

    python -m cuewise.worker [MODEL]          # MODEL: a registered name or an .onnx path; default from CUEWISE_MODEL

Protocol (one JSON object per line):
    <- {"ready": true, "model": "...", "heads": [...]}                      once, after loading
    -> {"audio": "<base64 PCM16 mono 16 kHz, at most 8 s>", "agent_speaking": false}
    <- {"probability": 0.91, "action": "end_turn", "cue": {...}, "inference_ms": 48.1}
    <- {"error": true}                                                      for an invalid request
No audio is logged or written anywhere.
"""
from __future__ import annotations

import base64
import binascii
import json
import os
import sys

from .runtime import WINDOW, Cuewise

MAX_BYTES = WINDOW * 2


def serve(model: str, lines=sys.stdin, out=sys.stdout) -> None:
    cw = Cuewise.load(model, policy=os.environ.get("CUEWISE_POLICY") or None)
    print(json.dumps({"ready": True, "model": cw.name, "heads": list(cw.heads)}), file=out, flush=True)
    for line in lines:
        try:
            request = json.loads(line)
            raw = base64.b64decode(request["audio"], validate=True)
            if not raw or len(raw) > MAX_BYTES or len(raw) % 2:
                raise ValueError("invalid PCM window")
            cue = cw.predict(raw, 16_000, agent_speaking=bool(request.get("agent_speaking", False)))
            print(json.dumps({"probability": cue.end_of_turn, "action": cue.action, "cue": cue.as_dict(),
                              "inference_ms": cue.inference_ms}), file=out, flush=True)
        except (ValueError, KeyError, TypeError, binascii.Error, json.JSONDecodeError):
            print('{"error":true}', file=out, flush=True)


if __name__ == "__main__":
    serve(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("CUEWISE_MODEL", "smart-turn-v3.2"))
