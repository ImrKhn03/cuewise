"""New nonoverlapping AEC sections. Use only the public real corpus, never blind tests."""
from collections import defaultdict
from io import BytesIO
from pathlib import Path
import argparse
import json
import re
import tarfile

import numpy as np
import soundfile as sf

from live_cases import key,manifest,rms,pcm
from live_sources import REPOS, store
from model.integrity import sha
from regional_sources import verify
from wide_sources import WORK, PLAN, DATA, fetch, digest

ROOM=WORK/"room-plan.json"
INDEX=WORK/"sources/aec-challenge-16k.json"
LIMITS={"fit":(200,144),"confirm":(568,192)}
PARTS=tuple((k,i) for k in LIMITS for i in range(6))
ROOT=DATA/"rooms"
TAGS=("farend_singletalk","farend_singletalk_with_movement","doubletalk","doubletalk_with_movement")
NAME=re.compile(r"([A-Za-z0-9_-]+?)_((?:farend_singletalk|doubletalk)(?:_with_movement)?)_(lpb|mic)\.flac")


def previous():
    ids={}
    seen=set()
    for k in ("dev","check",*(f"extra{i}" for i in (1,2,3,5,6,7))):
        for r in manifest("aec-"+k):
            ids[key(r["id"])]=k
            for pair in r["recordings"].values():
                seen.update(t["sha"] for t in pair)
    return ids,seen


def protocol(kind,shard):
    if (kind,shard) not in PARTS:
        raise ValueError("unknown shard")
    index=json.loads(INDEX.read_text())
    if (index["id"],index["sha"])!=REPOS["aec"]:
        raise ValueError("changed source")
    src=f"real/shard_{shard:04d}.tar"
    row,=[item for item in index["siblings"] if item["rfilename"]==src]
    base,n=LIMITS[kind]
    start,stop=base<<20,(base+n)<<20
    if stop>row["size"] or start<(160<<20):
        raise ValueError("range exceeds source")
    return dict(repo=index["id"],rev=index["sha"],file=src,ranges=[start,stop],oid=row["lfs"]["sha256"],
                split=kind,shard=shard,plan=sha(ROOM),code=sha(__file__),parent=sha(PLAN))


def section(source):
    proto=("datasets/"+source["repo"],source["rev"],source["file"])
    start,end=source["ranges"]
    block=64<<20
    payload=b"".join(fetch(proto,p,min(end,p+block)) for p in range(start,end,block))
    return payload


def unpack(payload):
    """Resynchronize at a tar header using the format checksum, then skip member payloads."""
    grouped=defaultdict(dict)
    pos=0
    while pos+512<=len(payload):
        buffer=payload[pos:pos+512]
        pos+=512
        if b".flac" not in buffer[:100] and b"ustar" not in buffer:
            continue
        try:
            item=tarfile.TarInfo.frombuf(buffer,"utf8","strict")
        except (tarfile.HeaderError, UnicodeError):
            continue
        n=item.size
        if n<0 or n>len(payload):
            raise ValueError("invalid archive section")
        if pos+n>len(payload):
            break
        name=Path(item.name).name
        hit=NAME.fullmatch(name)
        if item.isfile() and hit and 20<=n<=4_000_000:
            guid,tag,track=hit.groups()
            if (tag,track) in grouped[key(guid)]:
                raise ValueError("duplicate track")
            grouped[key(guid)][tag,track]=payload[pos:pos+n]
        pos+=((n+511)//512)*512
    return grouped


def stage(folder,source,used,seen):
    raw=section(source)
    grouped=unpack(raw)
    rows=[]
    excluded=defaultdict(int)
    for call,tracks in sorted(grouped.items()):
        if call in used:
            excluded["previous"]+=1
            continue
        # An exact match to a previous channel includes reidentified recordings.
        if any(digest(x) in seen for x in tracks.values()):
            excluded["audio"]+=1
            continue
        values={}
        for mode in TAGS:
            if any((mode,t) not in tracks for t in ("lpb","mic")):
                continue
            audio=[tracks[mode,t] for t in ("lpb","mic")]
            data=[sf.read(BytesIO(b),dtype="float32") for b in audio]
            if (any(sr!=16000 or len(a)<64000 or a.ndim!=1 or not np.isfinite(a).all()
                    or np.max(np.abs(a))<1e-4 for a,sr in data) or len(data[0][0])!=len(data[1][0])):
                excluded["invalid"]+=1
                continue
            pair=[]
            for t,b in zip(("lpb","mic"),audio):
                p=folder/(call+"_"+mode+"_"+t+".flac")
                store(p,b)
                pair.append(dict(file=p.name,sha=sha(p)))
            values[mode]=pair
        if values:
            rows.append(dict(call=call,tracks=values))
    if len(rows)<10:
        raise ValueError("not enough new recordings "+str([len(grouped),len(rows),dict(excluded)]))
    return dict(**source,region=digest(raw),excluded=dict(excluded),entries=rows)


def records(kind,shard,fetch_new=False):
    used,seen=previous()
    for group,n in PARTS:
        part=group+"-"+str(n)
        folder=ROOT/part
        info=folder.with_suffix(".json")
        proto=protocol(group,n)
        if not info.exists() and (group,n)==(kind,shard) and fetch_new:
            folder.mkdir(exist_ok=True,parents=True)
            result=stage(folder,proto,used,seen)
            with info.open("x") as f:
                json.dump(result,f)
        meta=json.loads(info.read_text())
        if any(meta[k]!=v for k,v in proto.items()):
            raise ValueError("changed acoustic input")
        ids={r["call"] for r in meta["entries"]}
        tracks={p["sha"] for r in meta["entries"] for pair in r["tracks"].values() for p in pair}
        if (ids&used.keys() or len(ids)!=len(meta["entries"]) or seen&tracks):
            raise ValueError("overlap in echo controls")
        if (group,n)==(kind,shard):
            return folder,meta
        used.update(dict.fromkeys(ids,part))
        seen.update(tracks)
    raise ValueError("invalid partition")


def devices(kind,shard):
    folder,meta=records(kind,shard)
    for row in meta["entries"]:
        for mode,pair in row["tracks"].items():
            for r in pair:
                verify(folder,r)
            ref,mic=[sf.read(folder/r["file"],dtype="float32")[0] for r in pair]
            yield row["call"],mode,ref,mic


def callers(kind):
    # The development and verification speaker pools are separate source partitions.
    name="common-dev" if kind=="confirm" else "common-train"
    file=DATA/(name+".json")
    rows=json.loads(file.read_text())
    if rows["part"]!=name.split("-")[1] or rows["plan"]!=sha(PLAN):
        raise ValueError("wrong source")
    return DATA/name,[r for r in rows["entries"] if r["samples"]>=48000]


def pairs(kind,shard):
    if (kind,shard) not in PARTS:
        raise ValueError("unknown partition")
    folder,rows=callers(kind)
    order=np.random.default_rng(20261217+shard).permutation(len(rows))
    i=0
    for call,mode,ref,mic in devices(kind,shard):
        if not mode.startswith("farend"):
            continue
        for end in range(48000,len(mic)+1,16000):
            start=max(0,end-128000)
            a=mic[start:end]
            far=ref[start:end]
            if (rms(a[-16000:])<max(.0003,.4*rms(mic)) or rms(far[-16000:])<max(.0003,.4*rms(ref))):
                continue
            token=key(call+mode+str(end))
            rng=np.random.default_rng(int(token,16))
            row=rows[order[i%len(rows)]]
            i+=1
            verify(folder,row)
            v=sf.read(folder/row["file"],dtype="float32")[0]
            times=np.arange(16000,len(v)+1,1600)
            strength=np.array([min(rms(v[j-5120:j-2560]),rms(v[j-2560:j])) for j in times])
            choices=times[strength>=max(1e-4,np.percentile(strength,60))]
            if not len(choices):
                continue
            stop=int(rng.choice(choices))
            clean=v[max(0,stop-len(a)):stop]
            level=rms(a[-16000:])*10**(rng.uniform(-6,12)/20)
            clean=clean*min(level/max(1.e-6,rms(clean[-16000:])),50.)
            b=a+np.pad(clean,(len(a)-len(clean),0))
            scale=max(1.,1.02*np.max(np.abs(a)),1.02*np.max(np.abs(b)))
            yield token,call,mode,row["lang"],pcm(a/scale),pcm(b/scale),pcm(far)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("kind",choices=LIMITS)
    p.add_argument("--through",type=int,default=5)
    args=p.parse_args()
    for n in range(args.through+1):
        folder,meta=records(args.kind,n,fetch_new=True)
        counts=defaultdict(int)
        for _,mode,_,_ in devices(args.kind,n):
            counts[mode]+=1
        print(args.kind,n,len(meta["entries"]),dict(counts),meta["excluded"],flush=True)
