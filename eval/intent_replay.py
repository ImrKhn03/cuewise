"""Compare the two frozen ONNX files, including the actual echo veto on each decision."""
import json
from pathlib import Path
import numpy as np
from cuewise import Cuewise, runtime
from model.intent_build import TRIAL
from model.intent_copy import plan, PARENT, WORK, sha
from model.full_records import ROOT, sample, guard, records
from model.integrity import dataset_key
from model.overlap_cache import eligible
from model.full_skills import clips
from intent_screen import mixes


def measure(left,right,cases,room=False):
    sides = [dict(caught=0,stops=0),dict(caught=0,stops=0)]
    counts = dict(positive=0,negative=0,echo_flags=0,missed_by_veto=0,gained=0,lost=0,
                  new_stops=0,avoided_stops=0)
    for i,(mic,ref,y) in enumerate(cases):
        if room and not y:
            continue
        y = bool(y and not room)
        a,b = [m.predict(mic,agent_audio=ref,agent_speaking=True,overlap_ms=500) for m in (left,right)]
        for k in left._outputs+["language_probability"]:
            if k not in ("barge_in","backchannel") and getattr(a,k)!=getattr(b,k):
                raise ValueError(f"drift on {k} {i}")
        before,after = a.action=="interrupt",b.action=="interrupt"
        counts["positive" if y else "negative"]+=1
        counts["echo_flags"]+=int(a.echo>=.5)
        counts["missed_by_veto"]+=int(y and a.echo>=.5 and np.any(ref))
        for d,sent in zip(sides,[before,after]):
            d["caught" if y else "stops"]+=int(sent)
        if before!=after:
            if y:
                counts["gained" if after else "lost"]+=1
            else:
                counts["new_stops" if after else "avoided_stops"]+=1
        if (i+1)%500==0:
            print(i+1,flush=True)
    return dict(**counts,parent=sides[0],candidate=sides[1])


def main():
    plan()
    trial = json.loads((WORK/"trial.json").read_text())
    if (trial["model"]!=sha(TRIAL) or trial["selection"]!=sha(WORK/"selection.json") or
        trial["code"]!=sha("training/model/intent_build.py")):
        raise ValueError("changed candidate")
    prior = json.loads(Path("docs/full-v094.json").read_text())
    rooms = Path("runs/full-v094/rooms.json")
    rows = sample(eligible(records("otospeech_280h")),1505)
    if sha(rooms)!=prior["selection"]["rooms"] or dataset_key(rows,ROOT,paired=True)!=prior["package"]["inputs"]:
        raise ValueError("different calls")
    cases = json.loads(rooms.read_text())
    guard(rows+cases)
    a,b = [Cuewise.load(path,threads=4) for path in (PARENT,TRIAL)]
    if a.policy!=b.policy or a._outputs!=b._outputs or not b._intent_pcm:
        raise ValueError("interface mismatch")
    report = dict(code=sha(__file__),runtime=sha(runtime.__file__),trial=sha(WORK/"trial.json"),
                  model=sha(TRIAL),inputs=prior["package"]["inputs"],sessions=len({r["session"] for r in rows}))
    for k in ("partner","tts","shift","room"):
        room = k=="room"
        result = measure(a,b,clips("echo",cases) if room else mixes(rows,k),room)
        if k in ("partner","tts"):
            prev = prior["package"]["results"][k]
            if any(v!=prev[key] for key,v in result["parent"].items()) or result["echo_flags"]!=prev["false_echo"]:
                raise ValueError(f"baseline mismatch {k} {result}")
        if room and result["negative"]!=656:
            raise ValueError("unexpected playback control")
        report[k] = result
        print(k,result,flush=True)
        with (WORK/(k+".json")).open("x") as f:
            json.dump(result,f,indent=2)
    report["passed"] = all(report[k]["candidate"]["stops"]<=report[k]["parent"]["stops"] and
            (k=="room" or report[k]["candidate"]["caught"]>report[k]["parent"]["caught"]) for k in ("partner","tts","shift","room"))
    with (WORK/"replay.json").open("x") as f:
        json.dump(report,f,indent=2)


if __name__=="__main__":
    main()
