"""Additional English, Hindi and Russian conversations. Audio stays local.

Exclude all earlier recordings. The five remaining US calls include voices
from the earlier speaker-disjoint set. Keep those results separate. Never use
the audio or any labels here to choose parameters.
"""
import argparse
from collections import Counter
from pathlib import Path
import json
import re
import subprocess
import tempfile

import soundfile as sf

from live_sources import DATA as OLD, REPOS
from model.integrity import sha
from prepare_duplex import Conversation, DATA_DIR, SILERO, Silero, label_conversation
from wide_sources import WORK, PLAN, DATA, digest, fetch

FRESH=DATA/"calls"
US=("datahiveai/en-us-conversations-sample","25b2acb386968b67b373c663d537a8fc527a3a52")
MULTI=REPOS["calls"]
MANIFEST=DATA/"calls.json"
LANGS=("en","hi","ru")


def index(source):
    repo,rev=source
    ref=WORK/"sources"/(repo.split("/")[-1]+".json")
    info=json.loads(ref.read_text())
    if (info["id"],info["sha"])!=source or info.get("gated") or info["cardData"]["license"]!="cc-by-4.0":
        raise ValueError("unexpected conversation data source")
    return {r["rfilename"][8:]:r for r in info["siblings"] if r["rfilename"].startswith("preview/")}


def subset(source):
    ext="ogg" if source==US else "mp3"
    old=Path("training/data/full_v096_val") if source==US else OLD/"calls"
    existing={p.stem for p in old.glob("*.json")}
    if len(existing)!=(31 if source==US else 30):
        raise ValueError("changed prior conversation IDs")
    candidates=[]
    for name,row in sorted(index(source).items()):
        lang=name[:2]
        if lang not in (("en",) if source==US else ("hi","ru")):
            continue
        if not re.fullmatch("[a-z]{2}_[0-9]{6}[.]"+ext,name):
            raise ValueError("unexpected conversation path")
        if Path(name).stem in existing:
            continue
        candidates.append((name,lang,row))
    expected={"en":5} if source==US else {"hi":10,"ru":14}
    if Counter(c[1] for c in candidates)!=expected:
        raise ValueError("changed coverage")
    return candidates


def capture(name,lang,meta,source,vad):
    stem=Path(name).stem
    out=FRESH/(stem+".json")
    files=[FRESH/(stem+f".ch{j}.flac") for j in range(2)]
    pinned=meta["lfs"]["sha256"]
    if not out.exists():
        raw=fetch(("datasets/"+source[0],source[1],"preview/"+name),0,meta["size"])
        if digest(raw)!=pinned:
            raise ValueError("changed recording")
        with tempfile.TemporaryDirectory(dir=FRESH) as temp:
            path=Path(temp)/name
            path.write_bytes(raw)
            subprocess.run(["ffmpeg","-nostdin","-loglevel","error","-y","-t","360","-i",str(path),
                "-filter_complex","[0:a]channelsplit=channel_layout=stereo[l][r]",
                "-map","[l]","-ar","16000",str(files[0]),"-map","[r]","-ar","16000",str(files[1])],check=True)
        if sf.info(files[0]).frames!=sf.info(files[1]).frames:
            raise ValueError("channel length mismatch")
        session="new-"+stem
        pair=tuple(str(p.resolve().relative_to(DATA_DIR.resolve())) for p in files)
        rows,_,info=label_conversation(Conversation(session,session,pair),"wide_hive",vad)
        payload=dict(source=list(source),input=pinned,code=sha(__file__),plan=sha(PLAN),
                     detector=sha(SILERO),annotation=sha("training/prepare_duplex.py"),
                     seconds=info["duration_s"],files=[sha(p) for p in files],
                     rows=[dict(r,split="val",language=lang) for r in rows])
        with out.open("x") as f:
            json.dump(payload,f)
    record=json.loads(out.read_text())
    if (record["files"]!=[sha(p) for p in files] or record["input"]!=pinned or record["plan"]!=sha(PLAN)
            or record["source"]!=list(source) or record["code"]!=sha(__file__) or
            record["detector"]!=sha(SILERO) or record["annotation"]!=sha("training/prepare_duplex.py")):
        raise ValueError("stale conversation")
    return record,dict(file=out.name,sha=sha(out),lang=lang)


def build():
    FRESH.mkdir(exist_ok=True,parents=True)
    used=set()
    for folder in (OLD/"calls",OLD/"additional",Path("training/data/full_v096_val/audio")):
        for p in folder.glob("*.flac"):
            used.add(sha(p))
    entries=[]
    vad=Silero()
    for src in (MULTI,US):
        for name,lang,row in subset(src):
            rec,item=capture(name,lang,row,src,vad)
            if set(rec["files"])&used or len(set(rec["files"]))!=2:
                raise ValueError("duplicate audio")
            used.update(rec["files"])
            entries.append(item)
            print(lang,len(entries),rec["seconds"],len(rec["rows"]),flush=True)
    data=dict(source=[list(MULTI),list(US)],code=sha(__file__),plan=sha(PLAN),entries=entries)
    if not MANIFEST.exists():
        with MANIFEST.open("x") as f:
            json.dump(data,f)
    if data!=json.loads(MANIFEST.read_text()):
        raise ValueError("inconsistent evaluation source")
    print("complete",Counter(r["lang"] for r in entries),sha(MANIFEST))


def sessions():
    info=json.loads(MANIFEST.read_text())
    if (info["code"]!=sha(__file__) or info["plan"]!=sha(PLAN)
            or info["source"]!=[list(MULTI),list(US)] or len(info["entries"])!=29):
        raise ValueError("changed conversation manifest")
    seen=set()
    for entry in info["entries"]:
        file=FRESH/entry["file"]
        if file.parent!=FRESH or sha(file)!=entry["sha"]:
            raise ValueError("changed session")
        rec=json.loads(file.read_text())
        tracks=[file.with_suffix(f".ch{j}.flac") for j in range(2)]
        if rec["files"]!=[sha(p) for p in tracks] or set(rec["files"])&seen:
            raise ValueError("invalid tracks")
        seen.update(rec["files"])
        paths={p.resolve() for p in tracks}
        rows=rec["rows"]
        if (not rows or len({r["session"] for r in rows})!=1 or any(r["corpus"]!="wide_hive" or
                r["language"]!=entry["lang"] or r["split"]!="val" or
                (DATA_DIR/r["audio_path"]).resolve() not in paths for r in rows)):
            raise ValueError("invalid source row")
        yield rows


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--dry",action="store_true")
    args=p.parse_args()
    if args.dry:
        print(Counter(lang for src in (US,MULTI) for _,lang,_ in subset(src)))
    else:
        build()
