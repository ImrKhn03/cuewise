"""Paired counterfactual echo checks, one real loopback with and without a second voice."""
from hashlib import sha256
import argparse
import json
from pathlib import Path

from live_lock import verify, DEST
from live_replay import models, journal, PROTECTED
from model.integrity import sha
from room_pairs import matched
from room_extended import CHECK, pairs


def identity(case):
    i,(call,mode,lang,far,near,ref) = case
    if not len(ref) or len(far)!=len(near) or len(far)!=len(ref):
        raise ValueError("invalid pair")
    return dict(number=i,call=call,moving="movement" in mode,lang=lang,
                audio=sha256(far+near+ref).hexdigest())


def measure(engines,case):
    result=identity(case)
    _,(_,_,_,far,near,ref)=case
    differences={}
    for group,mic in (("playback",far),("double",near)):
        by_engine={k:m.predict(mic,agent_audio=ref,agent_speaking=True,overlap_ms=800)
                   for k,m in engines.items()}
        for k in PROTECTED:
            a,b=(getattr(v,k) for v in by_engine.values())
            if a!=b:
                differences[k]=max(differences.get(k,0.),abs(a-b))
        result[group]={k:dict(p=q.barge_in,echo=q.echo,stop=q.action=="interrupt")
                       for k,q in by_engine.items()}
    result["differences"]=differences
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--dev",action="store_true")
    args=p.parse_args()
    token=verify()
    engines=models(args.threads)
    if args.dev:
        print(measure(engines,next(enumerate(matched("dev")))))
        return
    record=DEST/"room-protocol.json"
    protocol=dict(lock=token,code=sha(__file__),shards=[4,*CHECK],overlap_ms=800)
    if not record.exists():
        with record.open("x") as f:
            json.dump(protocol,f,indent=2)
    if json.loads(record.read_text())!=protocol:
        raise ValueError("changed room protocol")
    seen=set()
    for shard in (4,*CHECK):
        group=set()
        def cases():
            for i,case in enumerate(matched("check") if shard==4 else pairs(shard)):
                if case[0] in seen:
                    raise ValueError("repeated device across confirmation shards")
                group.add(case[0])
                yield i,case
        name=f"room-{shard}"
        journal(name,cases(),lambda x:measure(engines,x),identity,token)
        calls={json.loads(l)["call"] for l in (DEST/(name+".jsonl")).read_bytes().splitlines()}
        if not calls or seen.intersection(calls) or (group and calls!=group):
            raise ValueError("device coverage changed")
        seen.update(calls)
    if verify()!=token:
        raise ValueError("changed lock")


if __name__=="__main__":
    main()
