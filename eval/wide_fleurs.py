"""More FLEURS speech, with source IDs disjoint from every v0.9.7 window.

Only training archives feed projection fitting. New verification clips come
from dev after the previous windows. Speakers may recur across dev windows.
"""
import argparse
from io import BytesIO
import json
from pathlib import Path
import tarfile

import numpy as np
import soundfile as sf

from model.integrity import sha
from regional_sources import CODES, DATA as OLD, SOURCES, verify
from wide_sources import DATA, WORK, PLAN, fetch, write_clip

PIN=SOURCES["regional"]
SIZES=WORK/"sources/fleurs.json"
N={"train":256,"dev":48}
N_SKIP={"train":104,"dev":24}
BLOCK=32_000_000


class Source:
    """Forward-only reader. Do not download the whole archive or extract paths."""
    def __init__(self,key):
        index=json.loads(SIZES.read_text())
        if (index["id"],index["sha"])!=PIN:
            raise ValueError("unknown FLEURS version")
        row,=[r for r in index["siblings"] if r["rfilename"]==key]
        self.limit=row["size"]
        self.position=0
        self.source=("datasets/"+PIN[0],PIN[1],key)
        self.remainder=BytesIO()
        self.oid=row["lfs"]["sha256"]

    def read(self,n):
        if n<0:
            raise ValueError("requires bounded ranges")
        out=self.remainder.read(n)
        while len(out)<n and self.position<self.limit:
            stop=min(self.limit,self.position+BLOCK)
            chunk=fetch(self.source,self.position,stop)
            self.remainder=BytesIO(chunk)
            self.position=stop
            out+=self.remainder.read(n-len(out))
        return out


def excluded():
    seen={}
    for name in ("fleurs-calibrate","fleurs-dev","fleurs-check","regional-dev","regional-check"):
        meta=json.loads((OLD/(name+".json")).read_text())
        if tuple(meta["source"])!=PIN:
            raise ValueError("different source")
        for r in meta["entries"]:
            if r["file"] in seen:
                raise ValueError("duplicate source ID in v0.9.7")
            seen[r["file"]]=r["sha"]
    return seen


def clip(member,archive):
    if not member.isfile() or not Path(member.name).stem.isdigit() or member.size>8_000_000:
        return None
    a,sr=sf.read(BytesIO(archive.extractfile(member).read()),dtype="float32")
    if sr!=16000 or a.ndim!=1 or len(a)<4*16000 or not np.isfinite(a).all():
        return None
    valid=np.flatnonzero(np.abs(a)>.001*max(.001,np.max(np.abs(a))))
    if not len(valid) or valid[-1]-valid[0]<48000:
        return None
    end=valid[-1]+1
    return np.clip(np.rint(a[max(0,end-128000):end]*32768.),-32768,32767).astype("<i2")


def get(folder,part,code,old,previous):
    meta=folder/(code+".json")
    key=f"data/{CODES[code]}/audio/{part}.tar.gz"
    source=Source(key)
    proto=dict(pin=list(PIN),key=key,oid=source.oid,split=part,code=sha(__file__),plan=sha(PLAN))
    if meta.exists():
        info=json.loads(meta.read_text())
        if any(info[k]!=v for k,v in proto.items()):
            raise ValueError("changed provenance")
        rows=info["entries"]
        for r in rows:
            verify(folder,r)
    else:
        rows=[]
        seen=set(old)|set(previous)
        audio=set(old.values())|set(previous.values())
        eligible=0
        with tarfile.open(fileobj=source,mode="r|gz") as tar:
            for m in tar:
                x=clip(m,tar)
                if x is None:
                    continue
                eligible+=1
                name=code+"-"+Path(m.name).stem+".flac"
                if eligible<=N_SKIP[part]:
                    if name not in old:
                        raise ValueError("changed FLEURS order "+name)
                    continue
                if name in seen:
                    continue
                info=write_clip(folder/name,x)
                if info["sha"] in audio:
                    continue
                seen.add(name)
                audio.add(info["sha"])
                rows.append(dict(lang=code,**info))
                if len(rows)==N[part]:
                    break
        if len(rows)!=N[part]:
            raise ValueError("short source "+code)
        with meta.open("x") as f:
            json.dump(dict(**proto,entries=rows),f)
    if len(rows)!=N[part] or any(r["lang"]!=code for r in rows):
        raise ValueError("inconsistent source")
    return rows,source.position


def build(part,only=None):
    folder=DATA/("fleurs-"+part)
    folder.mkdir(parents=True,exist_ok=True)
    old=excluded()
    previous={}
    if part=="dev":
        prev=json.loads((DATA/"fleurs-train.json").read_text())
        previous={r["file"]:r["sha"] for r in prev["entries"]}
    seen=set(old.values())|set(previous.values())
    all_rows=[]
    for code in CODES:
        if only and code!=only:
            continue
        items,n=get(folder,part,code,old,previous)
        for r in items:
            if r["sha"] in seen or r["file"] in previous or r["file"] in old:
                raise ValueError("repeated clip")
            seen.add(r["sha"])
            previous[r["file"]]=r["sha"]
        all_rows.extend(items)
        print(part,code,len(items),n,flush=True)
    if not only:
        path=folder.with_suffix(".json")
        meta=dict(source=list(PIN),part=part,plan=sha(PLAN),code=sha(__file__),entries=all_rows)
        if not path.exists():
            with path.open("x") as f:
                json.dump(meta,f)
        elif json.loads(path.read_text())!=meta:
            raise ValueError("manifest drift")
        print(part,len(all_rows),sha(path))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("part",choices=list(N))
    p.add_argument("--only",choices=list(CODES))
    args=p.parse_args()
    build(args.part,args.only)
