"""Check the assembled graph against every stored language vector and verify optional endpoint behavior."""
from collections import Counter
import argparse
import json
import time

import numpy as np
import onnxruntime as ort
import soundfile as sf

from cuewise import Cuewise, runtime
from cuewise.cue import decide
from regional_check import OUT, ROWS, CODES, sealed_items, entries, verify as verify_file, DATA
from live_lock import PARENT, MODEL, SMART, DEST, verify
from model.integrity import sha
from live_replay import journal, load


def sessions(threads=2):
    ort.set_default_logger_severity(3)
    return {k:Cuewise.load(path,threads=threads) for k,path in (("full",MODEL),("parent",PARENT),("smart",SMART))}


def evaluate(nets,x,check_old,profile,smart):
    full=nets["full"]
    general=full._run(x,None)
    result=dict(general=general["end_of_turn"].item(),hold=general["will_continue"].item())
    if check_old:
        prev=nets["parent"]._run(x,None)
        result["parent_language"]=nets["parent"].languages[int(np.argmax(prev["language"]))]
        result["drift"]={k:float(np.max(abs(general[k]-v))) for k,v in prev.items()
                         if k!="language" and not np.array_equal(general[k],v)}
    if profile:
        other=full._run(x,None,turn_profile="indic")
        for k in general:
            if k!="end_of_turn":
                np.testing.assert_array_equal(other[k],general[k],err_msg=k)
        result["indic"]=other["end_of_turn"].item()
    if smart:
        result["smart"]=nets["smart"]._run(x,None)["end_of_turn"].item()
    for k in ("general","indic"):
        if k in result:
            result[k+"_action"]=decide(dict(end_of_turn=result[k],will_continue=result["hold"]),full.policy,False,200.)
    return result,general["language"][0]


def anchored():
    for n,(g,kind,lang,x) in enumerate(sealed_items()):
        yield n,g,kind,lang,x


def ident(case):
    n,g,kind,lang,x=case
    return dict(n=n,group=g,kind=kind,lang=lang,samples=len(x))


def compare(nets,reference,labels,case):
    n,g,kind,lang,x=case
    if (reference["group"][n],reference["kind"][n],list(CODES)[reference["y"][n]])!=(g,kind,lang):
        raise ValueError("language confirmation order changed")
    # Compare all protected scores with the actual v096 graph on a systematic sample and all phone clips.
    result,scores=evaluate(nets,x,kind=="phone" or n%10==0,kind=="phone",kind=="phone")
    old=reference["scores"][n]
    result.update(ident(case),language_parity=bool(np.array_equal(old,scores)),
                  language_error=float(np.max(abs(old-scores))),top_same=bool(scores.argmax()==old.argmax()))
    if "parent_language" in result and list(CODES)[reference["old"][n]]!=result["parent_language"]:
        raise ValueError("mismatched reference graph")
    if kind=="phone":
        r=labels[n]
        if lang!=r["lang"]:
            raise ValueError("different phone file")
        result.update(y=r["endpoint"],voice=r["voice"],call=r["call"])
    return result


def pause_items():
    folder=DATA/"pauses-check"
    for i,r in enumerate(entries("pauses-check")):
        verify_file(folder,r)
        x,sr=sf.read(folder/r["file"],dtype="float32")
        if sr!=16000 or x.ndim!=1:
            raise ValueError("bad pause file")
        for end,label in r["times"]:
            if type(end)!=int or not 0<end<=len(x) or label not in (0,1):
                raise ValueError("bad pause offset")
            yield dict(record=i,lang=r["lang"],end=end,y=label),x[:end]


def pause(nets,item):
    meta,x=item
    result,_=evaluate(nets,x,False,False,True)
    return {**result,**meta}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--dev",action="store_true")
    args=p.parse_args()
    lock=verify()
    nets=sessions(args.threads)
    if args.dev:
        from regional_check import clips
        print(evaluate(nets,next(clips("indic-dev"))[2],True,True,True)[0])
        return
    report=json.loads(OUT.read_text())
    if sha(ROWS)!=report["rows_sha256"] or sha("eval/regional_check.py")!=report["code"]:
        raise ValueError("invalid staged check")
    protocol=dict(code=sha(__file__),lock=lock,reference=sha(ROWS),staged=sha(OUT),
                  profile="optional Indic only for Indic phone clips",pause="200 ms")
    record=DEST/"readback-protocol.json"
    if not record.exists():
        with record.open("x") as f:
            json.dump(protocol,f,indent=2)
    if json.loads(record.read_text())!=protocol:
        raise ValueError("different protocol")
    with np.load(ROWS,allow_pickle=False) as f:
        ref=dict(f)
    phone=np.flatnonzero(ref["kind"]=="phone")
    labels=dict(zip(phone,entries("indic-check"),strict=True))
    dev=entries("indic-dev")
    for key in ("sha","voice","call"):
        overlap={r[key] for r in dev}&{r[key] for r in labels.values()}
        print("shared",key,len(overlap))
        if overlap and key!="call":
            raise ValueError("phone audio or speaker leakage")
    journal("readback",anchored(),lambda c:compare(nets,ref,labels,c),ident,lock)
    rows=load("readback",lock)
    if len(rows)!=report["scored"]:
        raise ValueError("incomplete readback")
    print("language matches",sum(r["language_parity"] for r in rows),len(rows),
          "top",sum(r["top_same"] for r in rows),"max",max(r["language_error"] for r in rows))
    print("original protected scores",sum("drift" in r for r in rows),"drift",sum(bool(r.get("drift")) for r in rows))
    journal("read-pauses",pause_items(),lambda c:pause(nets,c),lambda c:c[0],lock)
    if verify()!=lock:
        raise ValueError("lock changed")


if __name__=="__main__":
    main()
