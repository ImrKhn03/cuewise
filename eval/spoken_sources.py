"""Secondary validation recordings. Never use their predictions to fit weights."""
from collections import defaultdict
from pathlib import Path
import json
import re
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from model.integrity import sha
from live_sources import DATA, REPOS, WORK, download
from regional_sources import SOURCES
from prepare_duplex import DATA_DIR, SILERO, Silero, Conversation, label_conversation

PLAN=WORK/"spoken-plan.json"
CODES=dict(zip("Assamese Bengali Gujarati Hindi Kannada Malayalam Marathi Nepali Odia Punjabi Tamil Telugu Urdu".split(),
               "asm ben guj hin kan mal mar nep ori pan tam tel urd".split(),strict=True))
EXPECTED={"additional":REPOS["calls"],"spoken":SOURCES["speech"]}


def track(path,output):
    subprocess.run(["ffmpeg","-nostdin","-loglevel","error","-y","-i",str(path),"-ac","1","-ar","16000",str(output)],
                   check=True)


def spoken(tmp,folder):
    repo,rev=EXPECTED["spoken"]
    meta=json.loads(subprocess.check_output(["curl","-fsSL","--max-time","45","--retry","3",
                    f"https://huggingface.co/api/datasets/{repo}/tree/{rev}/audio"]))
    files={v["path"]:v["lfs"]["oid"] for v in meta if v.get("lfs")}
    def fetch(path):
        out=tmp/Path(path).name
        subprocess.run(["curl","--proto","=https","--proto-redir","=https","-fsSL","--retry","3","--max-time","200",
                  "-o",str(out),f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"],check=True)
        return out
    index=fetch("metadata.jsonl")
    timestamps=defaultdict(list)
    missing=defaultdict(int)
    for line in index.read_bytes().splitlines():
        r=json.loads(line)
        if r["audio_file"]!="audio/"+r["language"]+".wav" or r["language"] not in CODES:
            raise ValueError("unknown source")
        if r["start_seconds"] is None or r["end_seconds"] is None:
            missing[r["language"]]+=1
            continue
        timestamps[r["language"]].append([round(r["start_seconds"]*16000),round(r["end_seconds"]*16000)])
    for name,code in CODES.items():
        src="audio/"+name+".wav"
        item=fetch(src)
        if sha(item)!=files[src]:
            raise ValueError("source changed")
        output=folder/(code+".flac")
        track(item,output)
        item.unlink()
        length=sf.info(output).frames
        intervals=[(i,j) for i,j in sorted(timestamps[name]) if 0<=i<j<=length]
        yield dict(lang=code,file=output.name,sha=sha(output),input=files[src],length=length,
                   intervals=intervals,missing=missing[name],invalid=len(timestamps[name])-len(intervals),
                   index=sha(index))


def english(tmp,folder):
    meta=tmp/"meta"
    download("calls","preview/metadata.jsonl",meta)
    pool=sorted(v["file_name"] for v in map(json.loads,meta.read_bytes().splitlines()) if v["language"]=="en")
    if len(pool)!=24:
        raise ValueError("unexpected English collection")
    repo,rev=EXPECTED["additional"]
    seen=set()
    for prior in (DATA/"calls").glob("*.flac"):
        seen.add(sha(prior))
    vad=Silero()
    for n,name in enumerate(pool):
        if not re.fullmatch("en_[0-9]{6}[.]mp3",name):
            raise ValueError("unexpected filename")
        stem=Path(name).stem
        output=folder/(stem+".json")
        tracks=[folder/f"{stem}.ch{j}.flac" for j in (0,1)]
        if not output.exists():
            clip=tmp/name
            download("calls","preview/"+name,clip)
            subprocess.run(["ffmpeg","-nostdin","-loglevel","error","-y","-t","360","-i",str(clip),"-filter_complex",
              "[0:a]channelsplit=channel_layout=stereo[l][r]","-map","[l]","-ar","16000",str(tracks[0]),
              "-map","[r]","-ar","16000",str(tracks[1])],check=True)
            dig=sha(clip)
            clip.unlink()
            if sf.info(tracks[0]).frames!=sf.info(tracks[1]).frames:
                raise ValueError("misaligned English tracks")
            c=Conversation(stem,stem,tuple(str(p.resolve().relative_to(DATA_DIR.resolve())) for p in tracks))
            events,_,info=label_conversation(c,"hive_additional",vad)
            with output.open("x") as f:
                json.dump(dict(source=dig,files=[sha(t) for t in tracks],seconds=info["duration_s"],
                     rows=[dict(r,split="val",language="en") for r in events]),f)
        item=json.loads(output.read_text())
        if [sha(t) for t in tracks]!=item["files"]:
            raise ValueError("track changed")
        if seen.intersection(item["files"]) or len(set(item["files"]))!=2:
            print("excluded repeated channel",n,flush=True)
            continue
        seen.update(item["files"])
        yield dict(lang="en",file=output.name,sha=sha(output),seconds=item["seconds"],vad=sha(SILERO),index=sha(meta))


def build(key):
    folder=DATA/key
    out=folder.with_suffix(".json")
    if out.exists():
        raise FileExistsError(out)
    folder.mkdir(exist_ok=True)
    entries=[]
    with TemporaryDirectory(dir=DATA) as name:
        for item in {"spoken":spoken,"additional":english}[key](Path(name),folder):
            entries.append(item)
            print(key,item["lang"],len(entries),flush=True)
    with out.open("x") as f:
        json.dump(dict(source=EXPECTED[key],code=sha(__file__),plan=sha(PLAN),entries=entries),f,indent=2)


if __name__=="__main__":
    import sys
    for k in sys.argv[1:]:
        build(k)
