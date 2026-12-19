"""Replay the second fixed donor mix once. Compare to the paired baseline in the report."""
import json
from pathlib import Path
import numpy as np
from cuewise import Cuewise
from model.intent_copy import WORK, plan, sha, PARENT
from model.intent_conservative import CAUTIOUS
from model.full_records import records, guard, sample, ROOT
from model.integrity import dataset_key
from model.full_skills import clips
from model.overlap_cache import eligible
from intent_screen import mixes


def main():
    plan()
    sel=json.loads((WORK/"conservative.json").read_text())
    if (sel["model"]!=sha(CAUTIOUS) or sel["parent"]!=sha(PARENT) or
        sel["plan"]!=sha(WORK/"followup-plan.json") or sel["code"]!=sha("training/model/intent_conservative.py")):
        raise ValueError("changed followup")
    prev=json.loads(Path("docs/full-v094.json").read_text())
    rooms=Path("runs/full-v094/rooms.json")
    rows=sample(eligible(records("otospeech_280h")),1505)
    if sha(rooms)!=prev["selection"]["rooms"] or dataset_key(rows,ROOT,paired=True)!=prev["package"]["inputs"]:
        raise ValueError("changed mixtures")
    cases=json.loads(rooms.read_text())
    guard(rows+cases)
    net=Cuewise.load(CAUTIOUS,threads=3)
    output=dict(code=sha(__file__),selection=sha(WORK/"conservative.json"),model=sha(CAUTIOUS))
    for name in ("partner","tts","shift","room"):
        room=name=="room"
        values=dict(caught=0,stops=0,echo_flags=0,n=0)
        for i,(x,r,y) in enumerate(clips("echo",cases) if room else mixes(rows,name)):
            if room and not y:
                continue
            a=net.predict(x,agent_speaking=True,agent_audio=r,overlap_ms=500)
            values["caught" if y and not room else "stops"]+=int(a.action=="interrupt")
            values["echo_flags"]+=int(a.echo>=.5)
            values["n"]+=1
            if (i+1)%500==0:
                print(name,i+1,flush=True)
        output[name]=values
        print(name,values,flush=True)
        with (WORK/("conservative-"+name+".json")).open("x") as f:
            json.dump(values,f,indent=2)
    with (WORK/"followup.json").open("x") as f:
        json.dump(output,f,indent=2)


if __name__=="__main__":
    main()
