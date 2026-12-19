"""Repeat both policies and fixed timers on held conversations. No new thresholds."""
import argparse
import json
import numpy as np
import onnxruntime as ort

from cuewise import Cuewise
from confirm_timers import matched
from live_lock import MODEL, SMART, DEST, verify
from live_trials import verified_calls, key, sample
from live_replay import journal, load
from live_summary import interval
from model.integrity import sha
from model.full_records import waveform
from model.record_reads import READS
from model.repeated import Replay, describe, timers

NAMES=("calls","additional")
LOCALES={"hi":"hin","en":"eng","vi":"vie","ru":"rus","id":"ind"}


def rows(name):
    by_call,_=verified_calls(name)
    for call in sorted(by_call):
        kept=[r for r in by_call[call] if r["event"]=="pause" and not r.get("self_bc_like")
              and not r.get("onset_in_overlap") and (r["pause_s"] is None or r["pause_s"]>.2)]
        if any(type(r["end_of_turn"])!=bool or r["language"] not in LOCALES for r in kept):
            raise ValueError("expected labeled pauses")
        yield from sample(kept,40)


def ident(r):
    return dict(key=key(r["id"]),lang=LOCALES[r["language"]],call=key(r["session"]),
                pause=r["pause_s"],end=r["end_of_turn"])


def measure(nets,r):
    result=ident(r)
    at={"full":1500,"smart":1500,"repeat":1500,"once":1500}
    if result["lang"]=="hin":
        at["indic"]=1500
    reads=[]
    for ms in READS:
        if r["pause_s"] is not None and r["pause_s"]<=ms/1000:
            break
        # The one-read alternatives do not schedule additional model evaluations.
        if ms>200 and all(at[k]<=ms for k in ("full","repeat","indic") if k in at):
            break
        x=waveform(r,ms)
        step={"ms":ms}
        if at["repeat"]>ms:
            smart=nets["smart"].predict(x,silence_ms=ms)
            step["smart"]=smart.end_of_turn
            if smart.end_of_turn>.5:
                at["repeat"]=ms
                if ms==200:
                    at["smart"]=ms
        for name in ("full","indic"):
            if at.get(name,0)<=ms:
                continue
            q=nets["full"].predict(x,silence_ms=ms,turn_profile="indic" if name=="indic" else "general")
            step[name]=[q.end_of_turn,q.will_continue]
            at[name]=ms if q.action=="end_turn" else int(q.reply_after_ms)
            if name=="full" and ms==200:
                at["once"]=at["full"]
                result["lang_hit"]=q.language==result["lang"]
                result["winner"]=q.language
                result["confidence"]=q.language_probability
        reads.append(step)
    if not reads:
        raise ValueError("no eligible pause")
    return dict(result,reads=reads,at=at)


def comparison(rows):
    data=Replay(np.array([np.inf if r["pause"] is None else r["pause"] for r in rows]),
                np.array([r["end"] for r in rows],bool),np.empty((len(rows),0,0)),
                np.array([r["call"] for r in rows]))
    names=["full","smart","repeat","once"]
    if all("indic" in r["at"] for r in rows):
        names.append("indic")
    at={k:np.array([r["at"][k] for r in rows]) for k in names}
    at["timer800"]=np.full(len(rows),800)
    for k in ("full","indic"):
        if k not in at:
            continue
        predictions=np.full((len(rows),len(READS),2),np.nan)
        for i,r in enumerate(rows):
            for e in r["reads"]:
                if k in e:
                    predictions[i,READS.index(e["ms"])]=e[k]
        expected=timers(predictions[:,:,0],predictions[:,:,1],np.array([.81]),3.)[:,0]
        np.testing.assert_array_equal(expected,at[k])
    out={k:describe(data,v) for k,v in at.items()}
    for k in ["full","smart","repeat"]+(["indic"] if "indic" in names else []):
        comp=matched(data,out[k]["mean_ms"])
        out["matched_"+k]=comp
        at["matched_"+k]=np.full(len(rows),comp["wait_ms"])
    def ci(k,alt):
        a,b=at[k],at[alt]
        left,right=a/1000<data.pause,b/1000<data.pause
        cuts=left.astype(int)-right.astype(int)
        delay=np.where(left,a,1500)-np.where(right,b,1500)
        return dict(cuts_pp=interval(data.session[~data.end],cuts[~data.end]),
                    mean_ms=interval(data.session[data.end],delay[data.end],scale=1.))
    intervals={k:{alt:ci(k,alt) for alt in ("smart","repeat","timer800","matched_"+k)}
               for k in ("full","indic") if k in names}
    return dict(n=len(rows),calls=len(set(data.session)),language=sum(r["lang_hit"] for r in rows),
                scores=out,change=intervals)


def report(lock):
    results={}
    for name in NAMES:
        events=load("turns-"+name,lock)
        if len(set(r["key"] for r in events))!=len(events):
            raise ValueError("repeated pause")
        results[name]=dict(total=comparison(events),languages={k:comparison([r for r in events if r["lang"]==k])
                            for k in sorted({r["lang"] for r in events})})
        for label,v in [("all",results[name]["total"]),*results[name]["languages"].items()]:
            print(name,label,v["n"],{k:(v["scores"][k]["cuts"],v["scores"][k]["mean_ms"]) for k in
                                      ("full","smart","repeat","timer800","matched_full","indic") if k in v["scores"]})
    return results


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--dry",action="store_true")
    args=p.parse_args()
    lock=verify()
    ort.set_default_logger_severity(3)
    nets={"full":Cuewise.load(MODEL,threads=args.threads),"smart":Cuewise.load(SMART,threads=args.threads)}
    if args.dry:
        print(nets["full"].policy)
        for name in NAMES:
            items=list(rows(name))
            print(name,len(items),len(set(r["session"] for r in items)),sum(r["end_of_turn"] for r in items))
        return
    protocol=dict(lock=lock,code=sha(__file__),timer=sha("eval/confirm_timers.py"),reads=list(READS),
                  policy=str(nets["full"].policy),limit=40)
    record=DEST/"turns-protocol.json"
    if not record.exists():
        with record.open("x") as f:
            json.dump(protocol,f,indent=2)
    if json.loads(record.read_text())!=protocol:
        raise ValueError("changed settings")
    for name in NAMES:
        journal("turns-"+name,rows(name),lambda r:measure(nets,r),ident,lock)
    result=report(lock)
    if verify()!=lock:
        raise ValueError("changed inputs")
    with (DEST/"turns.json").open("x") as f:
        json.dump(dict(protocol=protocol,results=result),f,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
