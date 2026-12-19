"""Pipe label-blind PCM16 tracks to the Node live API and audit the returned decisions."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from live_lock import verify, MODEL
from live_replay import identity, load
from live_summary import judgment, stats
from live_trials import trials
from model.integrity import sha

STRATA={"hi":"calls-synthetic","en":"additional-synthetic"}


def selected(n):
    lock=verify()
    rows={}
    for lang,name in STRATA.items():
        source=load("live-"+name,lock)
        for label in ("ack","take"):
            # Sample on identifiers only, no condition on starts, score, or successful decisions.
            eligible=[r for r in source if r["lang"]==lang and r["target"]==label]
            sample=sorted(eligible,key=lambda r:hashlib.sha256(("paced/"+r["key"]).encode()).digest())[:n]
            if len(sample)!=n:
                raise ValueError("insufficient episodes")
            for r in sample:
                rows[r["key"]]=r
    if len(rows)!=n*4:
        raise ValueError("repeated episode")
    return rows


def emit(n):
    if sys.stdout.isatty():
        raise ValueError("pipe to node js/live-paced.mjs")
    rows=selected(n)
    found={}
    for name in STRATA.values():
        for trial in trials(name):
            if trial.key not in rows:
                continue
            item=identity(trial)
            if any(rows[trial.key][k]!=v for k,v in item.items()):
                raise ValueError("unexpected audio or timing")
            found[trial.key]=dict(key=trial.key,warm=trial.warm,
                mic=base64.b64encode(trial.mic).decode(),ref=base64.b64encode(trial.ref).decode())
    if set(found)!=set(rows):
        raise ValueError("missing audio")
    for k in sorted(found):
        print(json.dumps(found[k],separators=(",",":")))


def check(path,n,model):
    rows=selected(n)
    record=json.loads(path.read_text())
    if (record["model"]!=sha(model) or record["source"]!=sha("js/live-paced.mjs")
            or record["n"]!=len(rows) or not record["paced"]):
        raise ValueError("incompatible protocol")
    seen=set()
    gaps=[]
    measures=[]
    checked=0
    same=sha(model)==sha(MODEL)
    reference=None
    if not same:
        from cuewise import Cuewise
        from live_replay import playback
        engine=Cuewise.load(model,threads=record["threads"])
        reference={ex.key:playback(engine,"adaptive",ex.mic,ex.ref,ex.warm)
                   for name in STRATA.values() for ex in trials(name) if ex.key in rows}
    for episode in record["episodes"]:
        k=episode["key"]
        row=rows[k]
        if k in seen or episode["hash"]!=row["audio"]:
            raise ValueError("inconsistent input")
        seen.add(k)
        expected=row["live"]["full"] if same else reference[k]
        if episode["starts"]!=expected["starts"]:
            raise ValueError("changed detector starts")
        for a,b in zip(episode["decisions"],expected["decisions"],strict=True):
            checked+=1
            if any(a[m]!=b[m] for m in ("start","at","ms","stop")):
                raise ValueError("changed timing or action")
            gaps.extend(abs(a[j]-b[j]) for j in ("p","echo"))
        copy={**row,"live":{"full":episode}}
        result=judgment(copy,"full","live")
        stop=next((e for e in episode["decisions"] if e["stop"]),None)
        result.update(lang=row["lang"],take=row["target"]=="take",
                      realtime=stop["wall"]-row["onset_ms"] if result["hit"] else None)
        measures.append(result)
    if set(rows)!=seen or not np.isfinite(gaps).all() or max(gaps,default=0)>.0001:
        raise ValueError("incomplete replay or inconsistent probability")
    def summarize(measured):
        correct=[r for r in measured if r["hit"]]
        counts={k:sum(r[k] for r in measured) for k in ("take","hit","false","wrong_time","early","late","pre")}
        return dict(n=len(measured),**counts,observed_stop_ms=stats([r["realtime"] for r in correct]),
                    audio_stop_ms=stats([r["delay"] for r in correct]))
    summary={lang:summarize([r for r in measures if r["lang"]==lang]) for lang in STRATA}
    return dict(source=sha(__file__),results=sha(path),lock=verify(),model=sha(model),
                checked=checked,max_score_error=max(gaps,default=0),timing=record["timing"],
                groups=summary,total=summarize(measures))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--n",type=int,default=8)
    p.add_argument("--check",type=Path)
    p.add_argument("--model",type=Path,default=MODEL)
    args=p.parse_args()
    if args.check:
        print(json.dumps(check(args.check,args.n,args.model),indent=2,allow_nan=False))
    else:
        emit(args.n)
