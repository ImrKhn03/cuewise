"""Pinned sources for 48-way language experiments. No downloaded code is executed."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryFile
import zipfile

import numpy as np
import soundfile as sf

from model.integrity import sha
from regional_sources import CODES

WORK=Path("runs/full-v098")
PLAN=WORK/"plan.json"
DATA=Path("training/data/full_v098_val")
COMMON=("datasets/speechbrain/common_language","16ea653dd7d6a92f8fd80839466b1c6be1df300a","data/CommonLanguage.zip")
SIZE=3778055905
TAIL=15000000
INDEX="144ab0659f63509c54d67930e4f812213fbd59d150e9f9fba8478d328a47aa6c"
LOCATIONS=dict(zip(
    "Arabic Catalan Chinese_China Czech Dutch English Estonian French German Greek Indonesian Italian Japanese Latvian Polish Portuguese Romanian Russian Slovenian Spanish Swedish Tamil Turkish Ukranian".split(),
    "ara cat zho ces nld eng est fra deu ell ind ita jpn lav pol por ron rus slv spa swe tam tur ukr".split(),strict=True))
PINS={
    "silero":("kawshikbuet17/realtime-language-detection-onnx","394b86e6ac37569192754db2d76749f3fe72eb40",
              "silero-lang-classifier-95/model_orig.onnx",16972591,
              "12a91f706ad6ca5a5eba4e84a96739d077e56f121ec71db86a752f62e218a227"),
    "indic":("altslate/indic-spoken-lid-small","b775f8b7256590bedb29370ca03ce3f301f0dea3","model-int8.onnx",23442717,
              "6d38352b4269e054a5dc0cace40f2f3c5899235165b2bafde0131e20ce0fb7f4"),
    "indic_turn":("altslate/indic-call-turn-detector-small","39553f0914b65a784c711234779e8ebd682f7bce","model-int8.onnx",23912913,
              "20268f9b6ee9eaf7c19c5448ced9c0a7945a35dae723f39b078b8ef94934c44c"),
    "tiny":("openai/whisper-tiny","169d4a4341b33bc18d8881c4b69c2e104e1cc0af","model.safetensors",151061672,
              "7ebd0e69e78190ffe1438491fa05cc1f5c1aa3a4c4db3bc1723adbb551ea2395"),
    "script":("datasets/cekura/turn-taking-bench","f629c591adcd0a94e223e6ea72654400aa9cb8c5",
              "public-00000-of-00001.parquet",67637141,"43cd57a6dfc9365e9919bada49cb331aa41b6213eaa6e88399c2b0f7004d478c")}


def digest(b):
    return hashlib.sha256(b).hexdigest()


def fetch(source,start,stop):
    """A bounded HTTPS range. Reject a server returning anything but the requested bytes."""
    repo,rev,key=source
    n=stop-start
    if not (0<n<=100_000_000 and 0<=start) or shutil.disk_usage(WORK).free<1_900_000_000+n:
        raise ValueError("check range and available space")
    url=f"https://huggingface.co/{repo}/resolve/{rev}/{key}"
    b=subprocess.check_output(["curl","--proto","=https","--proto-redir","=https","-fsSL","--retry","3",
        "--max-time","210","--range",f"{start}-{stop-1}","--max-filesize",str(n),url])
    if len(b)!=n:
        raise ValueError("short range")
    return b


def asset(key):
    repo,rev,src,n,checksum=PINS[key]
    path=(DATA if key=="script" else WORK/"donors")/key/Path(src).name
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix(".part")
        block=64_000_000
        with tmp.open("wb") as out:
            for i in range(0,n,block):
                out.write(fetch((repo,rev,src),i,min(i+block,n)))
        if sha(tmp)!=checksum:
            raise ValueError("download checksum")
        tmp.replace(path)
    if sha(path)!=checksum:
        raise ValueError("changed asset")
    return path


def write_clip(path,x):
    if len(x)<1600 or len(x)>1_920_000 or x.ndim!=1 or not np.isfinite(x).all():
        raise ValueError("invalid waveform")
    if not path.exists():
        tmp=path.with_suffix(".tmp")
        sf.write(tmp,x,16000,format="FLAC",subtype="PCM_16")
        tmp.replace(path)
    a,sr=sf.read(path,dtype="int16")
    if sr!=16000 or not np.array_equal(a,x):
        raise ValueError("converted audio mismatch")
    return dict(file=path.name,samples=len(x),sha=sha(path),pcm=digest(x.astype("<i2",copy=False).tobytes()))


def get_index():
    path=WORK/"explore/central"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(fetch(COMMON,SIZE-TAIL,SIZE))
    if sha(path)!=INDEX:
        raise ValueError("unexpected zip index")
    return path.read_bytes()


def common(split,include=None):
    """Use only mapped language sections. Validate each entry's CRC and PCM after conversion."""
    if split not in ("train","dev"):
        raise ValueError("unsupported partition")
    footer=get_index()
    folder=DATA/("common-"+split)
    folder.mkdir(exist_ok=True,parents=True)
    total=[]
    with TemporaryFile(dir=folder) as f:
        f.seek(SIZE-TAIL)
        f.write(footer)
        f.flush()
        with zipfile.ZipFile(f) as z:
            entries=z.infolist()
            for name,code in LOCATIONS.items():
                if include and code not in include:
                    continue
                out=folder/(code+".json")
                prefix=f"common_voice_kpd/{name}/{split}/"
                idx=[j for j,e in enumerate(entries) if e.filename.startswith(prefix) and e.filename.endswith(".wav")]
                if not idx or code not in CODES:
                    raise ValueError("missing language "+code)
                part=entries[min(idx):max(idx)+1]
                if not all(i.filename.startswith(prefix) for i in part):
                    raise ValueError("interleaved partition")
                start=part[0].header_offset
                stop=entries[max(idx)+1].header_offset
                if not out.exists():
                    blob=fetch(COMMON,start,stop)
                    f.seek(start)
                    f.write(blob)
                    f.flush()
                    region=digest(blob)
                    del blob
                    rows=[]
                    for j in idx:
                        entry=entries[j]
                        if not 0<entry.file_size<4_000_000:
                            raise ValueError("unexpected clip size")
                        x,sr=sf.read(BytesIO(z.read(entry)),dtype="int16")
                        if sr!=16000 or x.ndim!=1:
                            raise ValueError(f"expected 16 kHz mono, got {sr}")
                        if len(x)<3200 or not np.any(x):
                            continue
                        voice=digest(entry.filename.rsplit("/",1)[0].encode())[:24]
                        k=digest(entry.filename.encode())[:24]
                        info=write_clip(folder/(code+"-"+k+".flac"),x)
                        rows.append(dict(lang=code,speaker_group=voice,**info))
                    metadata=dict(source=COMMON,index=INDEX,part=split,code=sha(__file__),plan=sha(PLAN),
                                  byte_range=[start,stop],range_sha=region,entries=rows)
                    with out.open("x") as fp:
                        json.dump(metadata,fp)
                meta=json.loads(out.read_text())
                if (tuple(meta["source"])!=COMMON or meta["index"]!=INDEX or meta["part"]!=split
                        or meta["byte_range"]!=[start,stop] or meta["plan"]!=sha(PLAN)):
                    raise ValueError("changed common source")
                rows=meta["entries"]
                if any(r["lang"]!=code or sha(folder/r["file"])!=r["sha"] for r in rows):
                    raise ValueError("changed clip")
                print(code,split,len(rows),len(set(r["speaker_group"] for r in rows)),flush=True)
                total.extend(rows)
    if include:
        return
    seen=set()
    if split=="train" and (DATA/"common-dev.json").exists():
        seen.update(r["pcm"] for r in json.loads((DATA/"common-dev.json").read_text())["entries"])
    elif split=="train":
        raise ValueError("index validation before creating the fit set")
    keep=[]
    for r in total:
        if r["pcm"] not in seen:
            keep.append(r)
            seen.add(r["pcm"])
    print(split,len(total),len(keep),"unique",flush=True)
    metadata=dict(source=COMMON,index=INDEX,part=split,code=sha(__file__),plan=sha(PLAN),entries=keep,
                  excluded=len(total)-len(keep))
    out=folder.with_suffix(".json")
    if out.exists():
        if json.loads(out.read_text())["entries"]!=keep:
            raise ValueError("changed index")
    else:
        with out.open("x") as f:
            json.dump(metadata,f)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("jobs",nargs="+",choices=[*PINS,"dev","train"])
    p.add_argument("--include",nargs="+")
    args=p.parse_args()
    for job in args.jobs:
        if job in PINS:
            print(job,asset(job))
        else:
            common(job,args.include)
