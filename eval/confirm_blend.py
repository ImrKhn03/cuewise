"""Frozen candidates. Drop either edit if it worsens a measured safety or recall count."""
import json
import numpy as np
import onnx
from cuewise import runtime
from model.pack_full import BASE, WORK
from model.skill_blend import pair
from model.full_records import records, sample, ROOT, guard
from model.overlap_cache import eligible
from model.full_skills import clips
from model.integrity import sha,dataset_key
from skill_screen import instrument


def samples():
    rows=sample(eligible(records("otospeech_280h")),1505)
    prior=json.loads(open("docs/full-v093.json").read())["confirm"]
    if dataset_key(rows,ROOT,paired=True)!=prior["inputs"]:
        raise ValueError("changed validation")
    rooms=json.loads((WORK/"rooms.json").read_text())
    guard(rows+rooms)
    for group,source in (("room",rooms),("overlap",rows)):
        for i,(row,(mic,ref,y)) in enumerate(zip(source,clips("echo" if group=="room" else "floor_dense_mixed",source))):
            for ms in ((500,) if group=="room" else (500,300)):
                n=len(mic)-(500-ms)*16
                yield (group if group=="room" else str(ms)),i,row,mic[:n],ref[:n],bool(y)


def record(d,name,r,y,e,b,live):
    sent=b>=.5 and not (e>=.5 and live)
    def inc(k,v):
        d[k]=d.get(k,0)+int(v)
    if name=="room":
        talk=r["kind"]=="double_talk"
        inc("positive",y)
        inc("caught",y and e>=.5)
        inc("negative",not y)
        inc("false",not y and e>=.5)
        inc("talk",talk)
        inc("veto",talk and e>=.5)
        inc("stops",y and sent)
    else:
        inc("positive",y)
        inc("negative",not y)
        inc("caught",sent and y)
        inc("stops",sent and not y)


def passes(ref,t):
    return all(t[k]["caught"]>=ref[k]["caught"] and
               all(t[k][m]<=ref[k][m] for m in ref[k] if m in ("stops","false","veto")) for k in ref)


def main():
    info=json.loads((WORK/"selection.json").read_text())
    if sha(BASE)!=info["parent"] or sha(WORK/"weights.npy")!=info["weights"] or sha(WORK/"rooms.json")!=info["rooms"]:
        raise ValueError("changed inputs")
    base=pair(BASE)
    new=np.load(WORK/"weights.npy",allow_pickle=False)
    net=instrument(onnx.load(BASE))
    stats={k:{} for k in ("parent","both","echo","floor")}
    for name,i,r,mic,ref,y in samples():
        x,skip,direct,barge,p=net.run(["duplex.features","history.skip","short.direct","barge_in","echo"],
            {"input_features":runtime.features(mic),"agent_features":runtime.features(ref)})
        delta=np.r_[x[0],1.]@(new-base)
        live=bool(np.any(ref))
        e=p.item()
        b=barge.item()
        def adjust(t,d):
            return t/(t+(1-t)*np.exp(-d))
        echo=1. if direct.item()>.5 else adjust(e,delta[0])
        floor=b if skip.item() else adjust(b,delta[1])
        for key,ep,bp in (("parent",e,b),("both",echo,floor),("echo",echo,b),("floor",e,floor)):
            record(stats[key].setdefault(name,{}),name,r,y,ep,bp,live)
        if (i+1)%400==0 and name!="300":
            print(name,i+1,flush=True)
    for k in ("300","500"):
        prior=json.loads(open("docs/full-v093.json").read())["confirm"]["results"][k]["trial"]
        if any(prior[v]!=stats["parent"][k][v] for v in ("caught","stops")):
            raise ValueError("parent replay changed")
    qualified=[k for k in ("both","echo","floor") if passes(stats["parent"],stats[k])]
    info=dict(code=sha(__file__),selection=sha(WORK/"selection.json"),data=stats,qualified=qualified)
    with (WORK/"confirm.json").open("x") as f:
        json.dump(info,f,indent=2)
    print(stats,qualified,flush=True)


if __name__=="__main__":
    main()
