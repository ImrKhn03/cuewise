"""Seal the integrated candidate, runtime, source manifests and evaluation rules."""
from datetime import datetime, timezone
import json
from pathlib import Path

import onnx
import onnxruntime as ort

from live_sources import DATA, WORK
from model.full_live import MODEL, OUT, build
from model.integrity import sha
from model.regional_build import STAGE, R, FREEZE

PARENT = R.BASE
SMART = Path.home()/".cache/cuewise/smart-turn-v3.2.onnx"
EXPECTED = {MODEL: "678e3c6172ce425062851a45242202985ee360fed836ad918b6d58e4ee561f76",
            PARENT: "9d638033d47839c51ea318e2ccb97153647579f096af7d4b1746043ed9abd8bb",
            STAGE: "d056b7271b961a7c631f7a9ff82c9f9a33153bfc28d8e89a1907cb1c1d02f2f8",
            SMART: "2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f"}
DEST = WORK/"confirmation"
LOCK = DEST/"locked.json"
LEDGER = WORK.parent/"test-ledger.jsonl"
NAME = "full-v097-integrated"
RULES = {
    "selection": "All frozen. No fitting from any new confirmation. Retain checkout default if any required measure regresses.",
    "language": "Run the registered regional_check once. Verify integrated language vectors separately.",
    "engine": "Both models use 16k PCM16 512-sample packets, reads 500 then 800, barge_in>=.5, echo veto>=.5. "
              "Parent v096 legacy detector vs v097 adaptive. No onset labels or transcripts to streams. "
              "Also compare at known onset to isolate detection. First stop only.",
    "success": "A correct interruption has a scheduled onset in [-150,350] ms relative to the labeled onset "
               "and output packet in [0,1000] ms. All take episodes in denominator. Count all stops on acks, "
               "plus mistimed stops on take episodes separately. Break out 500/800 and actual delay.",
    "cases": "Hash sample <=40 overlaps per conversation, exclude truncated episodes, DataHive multilingual "
             "primary and additional English separately. Synthetic, partner and device mixtures on identical cases. "
             "IHBench scripted English filler = acknowledgment, pushback/impatient/topic_switch/correction = take, "
             "normal excluded. Use 10 ms frame energy > max(-54 dBFS, -30 dB relative to peak) for speech onset.",
    "echo": "Primary AEC shard 4, supplemental 5/6/7 excluding repeated IDs. Compare matched playback-only "
            "and added FLEURS callers at 800ms. Also report starts and stops on full real shard 4 recordings. "
            "Goal false echo <=1% on paired callers, no worse detection or mistaken stops than parent.",
    "turn": "Report .5 endpoint and policy behavior separately, known Indic phone profile opt-in. "
            "Calls use registered repeated reads, <=40 pauses per conversation, Smart Turn .5 then 1500 ms, "
            "plain 800 ms and matched mean timer controls, no training on these outcomes.",
    "timing": "Report both paired 128-window 4-thread raw CPU trials in opposite orders. Require better p50 "
              "and p95 in both with all heads. Report optional silent-reference shortcut separately. "
              "Include real-time paced replay and concurrent queue cost.",
    "confidence": "Resample paired entire calls or recording IDs with replacement 10000 times. "
                  "These are descriptive, labels and voice independence are not guaranteed."}


def paths():
    sources = {Path(__file__).resolve().relative_to(Path.cwd()), OUT/"build.json", OUT/"numeric.json",
               *WORK.glob("*plan.json"), *DATA.glob("*.json"),
               *Path("python/cuewise").glob("*.py"), Path("js/cuewise.mjs"), Path("js/voice.mjs"),
               Path("js/live-pair.mjs"), Path("eval/node_windows.py")}
    for name in ("live_cases", "live_sources", "late_cases", "regional_check", "room_pairs", "room_extended",
                 "intent_screen", "voice_check", "spoken_sources", "live_trials", "live_replay"):
        sources.add(Path("eval")/(name+".py"))
    for name in ("data", "full_records", "overlap_cache", "record_reads", "repeated", "echo_data"):
        sources.add(Path("training/model")/(name+".py"))
    return {str(p):sha(p) for p in sorted(sources)}


def verify():
    mark = json.loads(LOCK.read_text())
    if mark["rules"] != RULES or mark["files"] != paths():
        raise ValueError("changed confirmation code or data")
    for p,d in EXPECTED.items():
        if mark["graphs"][str(p) if p!=SMART else "smart-turn"] != d or sha(p)!=d:
            raise ValueError(f"changed model {p}")
    return sha(LOCK)


def freeze():
    if LOCK.exists() or (FREEZE/"check.started").exists():
        raise FileExistsError("already frozen or language test started")
    info = json.loads((OUT/"build.json").read_text())
    if any(sha(f)!=d for f,d in info["inputs"].items()) or any(sha(p)!=d for p,d in EXPECTED.items()):
        raise ValueError("unexpected build or baseline")
    if info["model"] != sha(MODEL) or json.loads((OUT/"numeric.json").read_text())["graph"] != sha(MODEL):
        raise ValueError("unverified graph")
    rebuilt = build()
    onnx.checker.check_model(rebuilt, full_check=True)
    if rebuilt.SerializeToString() != MODEL.read_bytes():
        raise ValueError("cannot reproduce build")
    record = dict(id=NAME, status="frozen", at=datetime.now(timezone.utc).isoformat(), rules=RULES,
                  graphs={str(p) if p!=SMART else "smart-turn":d for p,d in EXPECTED.items()}, files=paths(),
                  onnx=onnx.__version__, ort=ort.__version__)
    if len(record["graphs"]) != len(EXPECTED):
        raise ValueError("ambiguous paths")
    DEST.mkdir(exist_ok=True)
    with LOCK.open("x") as f:
        json.dump(record, f, indent=2)
    checksum=verify()
    with LEDGER.open("a") as f:
        f.write(json.dumps(dict(id=NAME,status="frozen",at=record["at"],graph=sha(MODEL),lock=checksum))+"\n")
    print("Sealed",checksum,flush=True)


if __name__ == "__main__":
    freeze()
