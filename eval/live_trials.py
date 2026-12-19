"""Unseen playback cases for Full. Labels are available only to the evaluator."""
from io import BytesIO
import json
from collections import Counter
from functools import lru_cache

import numpy as np
import soundfile as sf

from live_cases import (DATA, ROOT, Trial, PRE, RATE, POST, MODES, paths, manifest, partner,
                        mix, key, sample, eligible, length, read_window, recorded, rows, conversations)
from live_sources import REPOS
from model.integrity import sha


@lru_cache(maxsize=2)
def verified_calls(name):
    corpus={"calls":"hive_multilingual", "additional":"hive_additional"}[name]
    meta=json.loads((DATA/(name+".json")).read_text())
    if tuple(meta["source"]) != REPOS["calls"]:
        raise ValueError("unexpected conversation source")
    result={}
    seen=set()
    for path in paths(name,meta["entries"]):
        info=json.loads(path.read_text())
        sources=[path.with_suffix(f".ch{j}.flac") for j in range(2)]
        if [sha(p) for p in sources] != info["files"] or len(set(info["files"])) != 2 or seen.intersection(info["files"]):
            raise ValueError("changed or repeated channels")
        seen.update(info["files"])
        items=info["rows"]
        if any(r["split"]!="val" or r["corpus"]!=corpus or ROOT/r["audio_path"] not in sources
               or any(r.get(k) and r[k]!=r["audio_path"] for k in ("ihm_path","ihm_source")) for r in items):
            raise ValueError("unexpected row")
        ids={r["session"] for r in items}
        if len(ids)!=1 or next(iter(ids)) in result:
            raise ValueError("missing or duplicate session")
        result[next(iter(ids))]=items
    return result,seen


def overlap_rows(name):
    if name == "calls":
        return rows("check")
    data,seen=verified_calls(name)
    if verified_calls("calls")[1].intersection(seen):
        raise ValueError("repeated track")
    return [r for call in sorted(data) for r in sample(eligible(data[call]),40)]


def additional(modes=MODES):
    for r in overlap_rows("additional"):
        t=round(r["onset"]*RATE)
        paths_=[r["audio_path"],partner(r["audio_path"])]
        if t<PRE or t+POST>min(length(p) for p in paths_):
            continue
        identity=key(r["id"])
        rng=np.random.default_rng(int(identity,16))
        lead=int(rng.integers(16000,28801))
        x,y=[read_window(ROOT/p,(t-PRE)/RATE,(t+POST)/RATE) for p in paths_]
        if len(x)!=PRE+POST or len(x)!=len(y):
            raise ValueError("short case")
        for mode in modes:
            mic,ref,room=mix(identity,x,lead,mode,"check",y)
            yield Trial(identity,key(r["session"]),r["language"],mode,
                        "take" if r["overlap_class"]=="barge_in" else "ack",lead,mic,ref,PRE-lead,room)


def onset(x):
    # A proxy for the beginning of an isolated scripted utterance.
    levels=np.sqrt(np.mean(np.pad(x,(0,-len(x)%160)).reshape(-1,160)**2,axis=1))
    active=np.flatnonzero(levels > max(10**(-54/20),10**(-30/20)*levels.max()))
    if not len(active):
        raise ValueError("no active speech")
    return int(active[0])*160


def scripted():
    import pyarrow.parquet as pq
    item, = manifest("ih")
    path=DATA/"ih.parquet"
    if item["file"]!=path.name or sha(path)!=item["sha"]:
        raise ValueError("changed scripted audio")
    f=pq.ParquetFile(path)
    columns=[n for n in f.schema_arrow.names if n.startswith("user_turn_") and
             n.endswith(("_audio","_interruption_type"))]
    found=Counter()
    for i,batch in enumerate(f.iter_batches(batch_size=1,columns=columns)):
        rec,=batch.to_pylist()
        call=key("scripted/"+str(i))
        for j in range(1,21):
            token=f"user_turn_{j}_"
            kind=rec[token+"interruption_type"]
            if kind is None:
                continue
            found[kind]+=1
            if kind=="normal":
                continue
            if kind not in ("filler","pushback","impatient","topic_switch","correction"):
                raise ValueError("unknown script label")
            identity=key(call+":"+str(j))
            x,rate=sf.read(BytesIO(rec[token+"audio"]["bytes"]),dtype="float32")
            if rate!=RATE or x.ndim!=1 or not len(x) or not np.isfinite(x).all():
                raise ValueError("invalid scripted utterance")
            t=onset(x)
            clean=np.zeros(PRE+POST,"f")
            body=x[t:t+POST]
            clean[PRE:PRE+len(body)]=body
            lead=int(np.random.default_rng(int(identity,16)).integers(16000,28801))
            mic,ref,_=mix(identity,clean,lead,"synthetic","check")
            yield Trial(identity,call,"en",kind,"ack" if kind=="filler" else "take",lead,mic,ref,PRE-lead)
    if found!=Counter(pushback=105,impatient=84,topic_switch=73,correction=25,filler=60,normal=81):
        raise ValueError("coverage changed")


SETS=["recorded","scripted",*(name+"-"+mode for mode in MODES for name in ("calls","additional"))]


def trials(name):
    if name not in SETS:
        raise ValueError("unexpected split")
    if name=="recorded":
        return recorded("check")
    if name=="scripted":
        return scripted()
    corpus,mode=name.split("-")
    return conversations("check",(mode,)) if corpus=="calls" else additional((mode,))


def preflight():
    for name in ("calls","additional"):
        groups,_=verified_calls(name)
        print(name,len(groups),"conversations",len(overlap_rows(name)),"selected overlaps")
    for name in SETS:
        counts=Counter()
        ids=set()
        for ex in trials(name):
            if ex.key in ids or not len(ex.ref) or len(ex.ref)!=len(ex.mic):
                raise ValueError("duplicate or incomplete episode")
            counts[ex.language,ex.target]+=1
            ids.add(ex.key)
        print(name,len(ids),counts,flush=True)


if __name__=="__main__":
    preflight()
