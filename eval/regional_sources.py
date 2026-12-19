"""Public development and confirmation sources for regional language evaluation.

No transcripts, speaker details or individual identifiers are exported. Source audio
and temporary clips stay in the ignored local cache. See NOTICE for attribution.
"""
import argparse
from collections import defaultdict
from io import BytesIO
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from live_sources import DATA, WORK, LANG, REPOS, download, store
from model.integrity import sha

NEW=dict(zip("asm guj kan mal nep ori pan snd tam tel urd swe ces ell hun ron bul cat slk hrv srp slv lit lav est".split(),
             "as_in gu_in kn_in ml_in ne_np or_in pa_in sd_in ta_in te_in ur_pk sv_se cs_cz el_gr hu_hu ro_ro bg_bg ca_es sk_sk hr_hr sr_rs sl_si lt_lt lv_lv et_ee".split(),strict=True))
CODES={**LANG,**NEW}
INDIA="asm ben guj hin kan mal mar nep ori pan snd tam tel urd".split()
EUROPE="dan deu fin fra ita nld nor pol por rus spa tur ukr swe ces ell hun ron bul cat slk hrv srp slv lit lav est".split()
PHONE="asm ben guj hin kan mal mar ori pan tam tel".split()
SOURCES={
    "regional":REPOS["fleurs"],
    "indic":("adimyth/indic-smart-turn-data","ee800fa15babe62c00fb25f494a6310877679081"),
    "pauses":("Scicom-intl/semantic-vad-eot","7ba83361203db5e83e266eaeef6a0f7e335cf409"),
    "speech":("eQOURSE/multilingual-speech","68de945ebf85bf150419a895a3ee9653d9372020"),
    "smart":("pipecat-ai/smart-turn-data-v3.2-train","f8c95d284595defb6b88a715c356cbc5c31b7ad1")
}


def key(s):
    return hashlib.sha256(("regional-20261216/"+str(s)).encode()).hexdigest()[:24]


def encode(out,a):
    buffer=BytesIO()
    sf.write(buffer,a,16000,format="FLAC",subtype="PCM_16")
    store(out,buffer.getvalue())
    return dict(file=out.name,sha=sha(out))


def fleurs(code,part,folder,tmp):
    kind="dev" if part=="check" else "train"
    count=24 if part=="check" else 104
    archive=tmp/"samples.tar.gz"
    for size in ((22,46,80) if part=="check" else (62,95,150)):
        download("fleurs",f"data/{CODES[code]}/audio/{kind}.tar.gz",archive,size*1024**2)
        rows=[]
        try:
            with tarfile.open(archive,"r|gz") as tar:
                for m in tar:
                    name=Path(m.name).stem
                    if not m.isfile() or not name.isdigit() or m.size>8_000_000:
                        continue
                    a,sr=sf.read(BytesIO(tar.extractfile(m).read()),dtype="float32")
                    if sr!=16000 or a.ndim!=1 or len(a)<4*16000 or not np.isfinite(a).all():
                        continue
                    valid=np.flatnonzero(np.abs(a)>.001*max(.001,np.max(np.abs(a))))
                    if not len(valid) or valid[-1]-valid[0]<48000:
                        continue
                    a=a[max(0,valid[-1]+1-128000):valid[-1]+1]
                    info=encode(folder/(code+"-"+name+".flac"),a)
                    rows.append(dict(lang=code,subset=part if part=="check" or len(rows)<24 else "calibrate",**info))
                    if len(rows)==count:
                        return rows
        except (tarfile.ReadError,EOFError):
            pass
    raise ValueError("not enough speech for "+code)


def verify(folder,d):
    if (Path(d["file"]).name!=d["file"] or sha(folder/d["file"])!=d["sha"]):
        raise ValueError("changed audio cache")


def read(name):
    meta=json.loads((DATA/(name+".json")).read_text())
    if tuple(meta["source"])!=SOURCES[name.split("-")[0]]:
        raise ValueError("source changed")
    return meta["entries"]


def fetch(name):
    group,part=name.split("-")
    folder=DATA/name
    folder.mkdir(exist_ok=True)
    entries=[]
    jobs={"regional":(NEW,fleurs)}
    codes,fn=jobs[group]
    for code in codes:
        path=folder/(code+".json")
        if not path.exists():
            with tempfile.TemporaryDirectory(dir=DATA) as tmp:
                records=fn(code,part,folder,Path(tmp))
            with path.open("x") as f:
                json.dump(records,f)
        rows=json.loads(path.read_text())
        for r in rows:
            verify(folder,r)
        entries+=rows
        print(name,code,len(rows),flush=True)
    if len({r["file"] for r in entries})!=len(entries):
        raise ValueError("repeated clip")
    with folder.with_suffix(".json").open("x") as f:
        json.dump(dict(source=SOURCES[group],code=sha(__file__),entries=entries),f,indent=2)
    print("complete",name,len(entries),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=("regional-dev","regional-check"))
    fetch(p.parse_args().task)
