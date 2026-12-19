"""Sample disjoint speakers for native Indian telephone checks, without transcripts.

The upstream parquet has mixed split row groups. Read only allowed split labels
and audio and never export source material. Compressed downloads stay in memory
one shard at a time to bound disk use. Ignore quarantined test partitions.
"""
from collections import defaultdict
import gc
import hashlib
from io import BytesIO
import json
import shutil
import subprocess
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
from regional_sources import DATA, WORK, PHONE, SOURCES, encode, verify, key, sha


def directory(group,path):
    repo,rev=SOURCES[group]
    return {d["path"]:d for d in json.loads(subprocess.check_output([
        "curl","-fsSL","--max-time","45","--retry","3",f"https://huggingface.co/api/datasets/{repo}/tree/{rev}/{path}"]))}


def stream(group,meta):
    repo,rev=SOURCES[group]
    path,n=meta["path"],meta["size"]
    if n>900_000_000 or n<16384 or not path.endswith(".parquet"):
        raise ValueError("unexpected source shard")
    url=f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"
    buf=BytesIO()
    # Split to allow a bounded retry without duplicating the shard in memory.
    block=100_000_000
    for start in range(0,n,block):
        stop=min(start+block,n)
        chunk=subprocess.check_output(["curl","--proto","=https","--proto-redir","=https","-fsSL","--retry","3",
              "--range",f"{start}-{stop-1}","--max-filesize",str(stop-start),"--max-time","200",url])
        if len(chunk)!=stop-start:
            raise ValueError("truncated source")
        buf.write(chunk)
        del chunk
    if hashlib.sha256(buf.getbuffer()).hexdigest()!=meta["lfs"]["oid"]:
        raise ValueError("unexpected file hash")
    return pq.ParquetFile(pa.BufferReader(buf.getbuffer()))


def sample(source,code):
    split_by_voice={}
    by_split=defaultdict(list)
    for j in range(source.num_row_groups):
        table=source.read_row_group(j, columns=["split","speaker_id","session","endpoint_bool","language","chunk","ambiguous"])
        for i,s in enumerate(table["split"].to_pylist()):
            if s not in ("train","dev"):
                continue
            voice=table["speaker_id"][i].as_py()
            session=table["session"][i].as_py()
            label=table["endpoint_bool"][i].as_py()
            if voice is None or session is None or label is None or table["ambiguous"][i].as_py():
                continue
            person=key(code+"/"+str(voice))
            if split_by_voice.setdefault(person,s)!=s:
                raise ValueError("speaker overlap within "+code)
            rank=key(f"{code}/{j}/{i}")
            by_split[s].append((rank,person,key(session),j,i,int(label)))
    selected=defaultdict(dict)
    for s,limit in [("train",256),("dev",96)]:
        counts=defaultdict(int)
        taken=0
        for rank,person,call,j,i,label in sorted(by_split[s]):
            if counts[person]>=max(8,limit//10):
                continue
            selected[j][i]=(rank,person,call,label,s)
            counts[person]+=1
            taken+=1
            if taken==limit:
                break
        print(code,s,taken,len(counts),flush=True)
        if taken<20:
            raise ValueError("too few usable samples in "+code+" "+s)
    return selected


def extract(code,meta):
    source=stream("indic",meta)
    chosen=sample(source,code)
    result={"dev":[],"check":[]}
    hashes=set()
    for j,rows in sorted(chosen.items()):
        data=source.read_row_group(j,columns=["audio.bytes"])["audio"]
        for i,(rank,person,call,label,s) in sorted(rows.items()):
            part={"train":"dev","dev":"check"}[s]
            raw=data[i].as_py()["bytes"]
            a,sr=sf.read(BytesIO(raw),dtype="float32")
            if sr!=16000 or a.ndim!=1 or not len(a) or not np.isfinite(a).all():
                raise ValueError(f"unexpected audio at {sr} Hz, shape {a.shape}")
            a=a[-128000:]
            info=encode(DATA/("indic-"+part)/(code+"-"+rank+".flac"),a)
            if info["sha"] in hashes:
                continue
            hashes.add(info["sha"])
            result[part].append(dict(**info,source_split=s,lang=code,voice=person,call=call,endpoint=label))
        del data
    for part,entries in result.items():
        dest=DATA/("indic-"+part)/(code+".json")
        if dest.is_file():
            if json.loads(dest.read_text())!=entries:
                raise ValueError("cache differs")
        else:
            with dest.open("x") as f:
                json.dump(entries,f)
    return


def main():
    groups={"dev":[],"check":[]}
    tree=directory("indic","built")
    for part in groups:
        (DATA/("indic-"+part)).mkdir(exist_ok=True)
    for code in PHONE:
        if any(not (DATA/("indic-"+part)/(code+".json")).exists() for part in groups):
            if shutil.disk_usage(DATA).free<1800*1024**2:
                raise OSError("not enough free space")
            extract(code,tree["built/"+code+".parquet"])
            gc.collect()
        for part,rows in groups.items():
            folder=DATA/("indic-"+part)
            clips=json.loads((folder/(code+".json")).read_text())
            for r in clips:
                verify(folder,r)
            rows.extend(clips)
        print("complete",code,flush=True)
    for k in ("sha","voice","call"):
        if {r[k] for r in groups["dev"]}&{r[k] for r in groups["check"]}:
            raise ValueError("overlap on "+k)
    for part,rows in groups.items():
        with (DATA/("indic-"+part+".json")).open("x") as f:
            json.dump(dict(source=SOURCES["indic"],code=sha(__file__),entries=rows),f,indent=2)
        print("indexed",part,len(rows),flush=True)


if __name__=="__main__":
    main()
