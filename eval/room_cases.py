"""Fixed validation mixtures for the playback regression. Excludes test data."""
import json
from pathlib import Path
from model.full_records import ROOT, records, sample, guard
from model.integrity import sha, dataset_key
from model.overlap_cache import eligible
from prepare_derived import echo_rows
from prepare_duplex import Silero

WORK = Path("runs/full-v094")
BASE = Path("runs/full-v093/fused/cuewise-full.onnx")


def main():
    rows = records("otospeech_280h")
    guard(rows)
    if not all(r["split"]=="val" for r in rows):
        raise ValueError("wrong split")
    cases, vad = [], Silero()
    sessions = sorted({r["session"] for r in rows})
    for k,session in enumerate(sessions):
        group = [r for r in rows if r["session"]==session]
        held = [{**r,"reaction_s":.5} for r in sample(eligible(group),20)]
        cases.extend(echo_rows(group,held,ROOT,vad,dict(agent_alone=20,double_talk=20,caller_alone=5)))
    if len(sessions)!=43 or len({r["id"] for r in cases})!=len(cases):
        raise ValueError("check paired sample")
    with (WORK/"rooms.json").open("x") as f:
        json.dump(cases,f)
    print(len(cases), dataset_key(cases,ROOT), sha(__file__))


if __name__ == "__main__":
    main()
