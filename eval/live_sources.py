"""Bounded public evaluation sources. Audio stays in the ignored local cache."""
import argparse
from collections import defaultdict
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
from tempfile import TemporaryDirectory
import numpy as np
import soundfile as sf
from model.integrity import sha

WORK=Path("runs/full-v097")
DATA=Path("training/data/full_v097_val")
REPOS={
    "aec":("richiejp/aec-challenge-16k","af84a26b20cb60a10495bb2926dcc3278096bbf4"),
    "fleurs":("google/fleurs","70bb2e84b976b7e960aa89f1c648e09c59f894dd"),
    "calls":("datahiveai/multilingual-conversations-sample","c29728a0c9792ba486807fa1ea9ca64e292cec01"),
    "ih":("bosonai/IHBench","cbd8280ab59bc4a50c48cbe0511a307fba9945cf")
}
LANG=dict(zip("ara ben dan deu eng fin fra hin ind ita jpn kor mar nld nor pol por rus spa tur ukr vie zho".split(),
    "ar_eg bn_in da_dk de_de en_us fi_fi fr_fr hi_in id_id it_it ja_jp ko_kr mr_in nl_nl nb_no pl_pl pt_br ru_ru es_419 tr_tr uk_ua vi_vn cmn_hans_cn".split(),strict=True))


def download(name,key,path,size=None):
    repo,rev=REPOS[name]
    if shutil.disk_usage(DATA).free < 1800*1024**2 + (size or 0):
        raise OSError("not enough space for temporary data")
    url=f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{key}"
    args=["curl","--proto","=https","--proto-redir","=https","-fsSL","--retry","3","--max-time","240"]
    if size:
        args+=["--range","0-"+str(size-1),"--max-filesize",str(size)]
    subprocess.run([*args,"-o",str(path),url],check=True)


def persist(name, entries):
    info=dict(source=REPOS[name.split("-")[0]],code=sha(__file__),entries=entries)
    with (DATA/(name+".json")).open("x") as f:
        json.dump(info,f,indent=2)
    print("complete",name,len(entries),flush=True)


def store(path,b):
    if path.exists():
        if sha(path)!=hashlib.sha256(b).hexdigest():
            raise ValueError("different cache")
    else:
        with path.open("xb") as f:
            f.write(b)


def aec(tmp,part):
    shard={"dev":0,"check":4,**{f"extra{i}":i for i in (1,2,3,5,6,7)}}[part]
    folder=DATA/("aec-"+part)
    folder.mkdir(exist_ok=True)
    path=tmp/"sites.tar"
    download("aec",f"real/shard_{shard:04d}.tar",path,160*1024**2)
    by_id=defaultdict(dict)
    try:
        with tarfile.open(path,"r:") as src:
            for m in src:
                name=Path(m.name).name
                hit=re.fullmatch(r'([A-Za-z0-9_-]+?)_((?:farend_singletalk|doubletalk)(?:_with_movement)?)_(lpb|mic)\.flac',name)
                if not hit or not m.isfile() or m.size>4_000_000:
                    continue
                k,mode,track=hit.groups()
                by_id[k][mode,track]=src.extractfile(m).read()
    except (tarfile.ReadError, EOFError):
        # A prefix may end in the middle of the last member. Use complete pairs only.
        pass
    entries=[]
    for k,items in sorted(by_id.items()):
        if len(entries)>=60:
            break
        records={}
        for mode in ("farend_singletalk","farend_singletalk_with_movement","doubletalk","doubletalk_with_movement"):
            if not all((mode,t) in items for t in ("lpb","mic")):
                continue
            b=[items[mode,t] for t in ("lpb","mic")]
            data=[sf.read(BytesIO(v),dtype="float32") for v in b]
            if any(sr!=16000 or y.ndim!=1 or len(y)<64000 or np.max(abs(y))<.0001 for y,sr in data):
                continue
            if len(data[0][0])!=len(data[1][0]):
                continue
            files=[]
            for t,v in zip(("lpb","mic"),b):
                out=folder/(k+"_"+mode+"_"+t+".flac")
                store(out,v)
                files.append(dict(file=out.name,sha=sha(out)))
            records[mode]=files
        if records:
            entries.append(dict(id=k,recordings=records))
    if len(entries)<30:
        raise ValueError("not enough paired device recordings")
    print("recordings",sum(len(d["recordings"]) for d in entries))
    persist("aec-"+part,entries)


def fleurs(tmp,part):
    kind="dev" if part=="check" else "train"
    skip,count=(24,80) if part=="calibrate" else (0,24)
    folder=DATA/("fleurs-"+part)
    folder.mkdir(exist_ok=True)
    entries=[]
    for code,locale in LANG.items():
        index=folder/(code+".json")
        if index.is_file():
            rows=json.loads(index.read_text())
            if any(sha(folder/r["file"])!=r["sha"] for r in rows):
                raise ValueError("fleurs changed")
        else:
            archive=tmp/"speech.tar.gz"
            rows=[]
            for size in ((60,98,145) if skip else (15,35,65)):
                download("fleurs",f"data/{locale}/audio/{kind}.tar.gz",archive,size*1024**2)
                rows=[]
                preceding=[]
                try:
                    with tarfile.open(archive,"r|gz") as tar:
                        for m in tar:
                            stem=Path(m.name).stem
                            if not m.isfile() or not stem.isdigit() or m.size>8_000_000:
                                continue
                            a,sr=sf.read(BytesIO(tar.extractfile(m).read()),dtype="float32")
                            if sr!=16000 or a.ndim!=1 or len(a)<4*16000 or not np.isfinite(a).all():
                                continue
                            # Final eight seconds, remove gross padding only.
                            valid=np.flatnonzero(np.abs(a)>.001*max(.001,np.max(np.abs(a))))
                            if not len(valid) or valid[-1]-valid[0]<48000:
                                continue
                            if len(preceding)<skip:
                                preceding.append(code+"-"+stem+".flac")
                                continue
                            a=a[max(0,valid[-1]+1-128000):valid[-1]+1]
                            buffer=BytesIO()
                            sf.write(buffer,a,sr,format="FLAC",subtype="PCM_16")
                            out=folder/(code+"-"+stem+".flac")
                            store(out,buffer.getvalue())
                            rows.append(dict(lang=code,file=out.name,sha=sha(out)))
                            if len(rows)==count:
                                break
                except (tarfile.ReadError,EOFError):
                    pass
                if skip and preceding!=[r["file"] for r in json.loads((DATA/"fleurs-dev"/index.name).read_text())]:
                    raise ValueError("unexpected training audio order")
                if len(rows)==count:
                    break
            if len(rows)!=count:
                raise ValueError("not enough audio for "+code)
            with index.open("x") as f:
                json.dump(rows,f)
        print(code,len(rows),flush=True)
        entries.extend(rows)
    persist("fleurs-"+part,entries)


def calls(tmp):
    from prepare_duplex import label_conversation, Silero, Conversation, DATA_DIR
    folder=DATA/"calls"
    folder.mkdir(exist_ok=True)
    vad=Silero()
    meta=tmp/"metadata.jsonl"
    download("calls","preview/metadata.jsonl",meta)
    rows=list(map(json.loads,meta.read_text().splitlines()))
    entries=[]
    for lang in ("hi","vi","id","ru"):
        names=sorted(r["file_name"] for r in rows if r["language"]==lang and r["duration_seconds"]>=180)
        for name in names[:(12 if lang=="hi" else 6)]:
            if not re.fullmatch(r"[a-z]{2}_[0-9]{6}\.mp3",name):
                raise ValueError("unexpected source")
            stem=Path(name).stem
            index=folder/(stem+".json")
            tracks=[folder/(stem+".ch"+str(j)+".flac") for j in (0,1)]
            if not index.exists():
                path=tmp/name
                download("calls","preview/"+name,path)
                # Limit to six minutes per file. Do not load the source transcripts.
                subprocess.run(["ffmpeg","-nostdin","-loglevel","error","-y","-t","360","-i",str(path),
                        "-filter_complex","[0:a]channelsplit=channel_layout=stereo[l][r]",
                        "-map","[l]","-ar","16000",str(tracks[0]),"-map","[r]","-ar","16000",str(tracks[1])],check=True)
                path.unlink()
                c=Conversation(stem,stem,tuple(str(p.resolve().relative_to(DATA_DIR.resolve())) for p in tracks))
                events,_,stats=label_conversation(c,"hive_multilingual",vad)
                with index.open("x") as f:
                    json.dump(dict(files=[sha(p) for p in tracks],seconds=stats["duration_s"],
                        rows=[dict(r,split="val",language=lang) for r in events]),f)
            saved=json.loads(index.read_text())
            if saved["files"]!=[sha(p) for p in tracks]:
                raise ValueError("track changed")
            entries.append(dict(file=index.name,lang=lang,seconds=saved["seconds"],sha=sha(index)))
            print(name,saved["seconds"],flush=True)
    persist("calls",entries)


def ih(tmp):
    path=tmp/"conversations.parquet"
    download("ih",path.name,path)
    if sha(path)!="a6f2ae50f7d96a099e90df2559a9047d5d0ceaffa3cbc386ed81d410b2380c27":
        raise ValueError("different source")
    dest=DATA/"ih.parquet"
    if dest.exists():
        raise FileExistsError(dest)
    path.rename(dest)
    persist("ih",[dict(file=dest.name,sha=sha(dest))])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("task",choices=("aec-dev","aec-check","fleurs-dev","fleurs-calibrate","fleurs-check","calls","ih",
                                         *(f"aec-extra{i}" for i in (1,2,3,5,6,7))))
    name=parser.parse_args().task
    DATA.mkdir(exist_ok=True)
    if (DATA/(name+".json")).exists():
        raise FileExistsError(name)
    with TemporaryDirectory(dir=DATA) as tmp:
        task,*args=name.split("-")
        {"aec":aec,"fleurs":fleurs,"calls":calls,"ih":ih}[task](Path(tmp),*args)
