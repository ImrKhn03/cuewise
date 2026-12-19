"""Pin new public dual-channel calls, one per speaker. Keep only local tracks and timing labels."""
from contextlib import closing
import json
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

import soundfile as sf

from model.integrity import sha
from prepare_duplex import DATA_DIR, SILERO, Silero, Conversation, label_conversation, split_channels

WORK = Path("runs/full-v096")
PLAN = WORK/"plan.json"
ROOT = DATA_DIR/"full_v096_val"
MANIFEST = ROOT/"val.jsonl"


def choose(meta):
    seen = set()
    for row in sorted(meta,key=lambda m:m["file_name"]):
        pair = sorted(row["speakers"],key=lambda r:r["channel"])
        ids = tuple(str(p["speaker_id"]) for p in pair)
        if len(set(ids))!=2 or [p["channel"] for p in pair]!=[0,1] or row["pii_words"]:
            raise ValueError("unexpected channel or masking record")
        if not seen.intersection(ids):
            seen.update(ids)
            yield row["file_name"],ids


def fetch(url,path):
    subprocess.run(["curl","--proto","=https","--proto-redir","=https","-fsSL","--max-time","120",
                    "--retry","3","-o",str(path),url],check=True)


def main():
    cfg=json.loads(PLAN.read_text())
    repo,rev=cfg["source"],cfg["revision"]
    base=f"https://huggingface.co/datasets/{repo}/resolve/{rev}/preview/"
    ROOT.mkdir(exist_ok=True)
    if MANIFEST.exists() or (WORK/"fresh.json").exists():
        raise FileExistsError(MANIFEST)
    with TemporaryDirectory(dir=ROOT) as tmp:
        path=Path(tmp)/"index"
        fetch(f"https://huggingface.co/api/datasets/{repo}/tree/{rev}/preview",path)
        checks={Path(v["path"]).name:v["lfs"]["oid"] for v in json.loads(path.read_text()) if "lfs" in v}
        fetch(base+"metadata.jsonl",path)
        meta=[json.loads(line) for line in path.read_text().splitlines()]
        if len(meta)!=36:
            raise ValueError("changed sample")
        selected=list(choose(meta))
        info=dict(code=sha(__file__),plan=sha(PLAN),vad=sha(SILERO),metadata=sha(path),
                  sessions=len(selected),speakers=2*len(selected),audio={},seconds=0.)
        print("sessions",len(selected),flush=True)
        vad=Silero()
        records=[]
        for i,(name,pair) in enumerate(selected):
            if not re.fullmatch(r"en_[0-9]{6}\.ogg",name) or shutil.disk_usage(ROOT).free<2*1024**3:
                raise ValueError("unexpected filename or insufficient free space")
            stem=Path(name).stem
            saved=ROOT/(stem+".json")
            if saved.exists():
                it=json.loads(saved.read_text())
                if it["input"]!=checks[name] or it["tracks"]!=[sha(ROOT/"audio"/f"{stem}.ch{j}.flac") for j in (0,1)]:
                    raise ValueError("recording changed")
            else:
                src=Path(tmp)/name
                fetch(base+name,src)
                if sha(src)!=checks[name]:
                    raise ValueError("audio integrity")
                tracks=split_channels(src,ROOT/"audio")
                src.unlink()
                if sf.info(tracks[0]).frames!=sf.info(tracks[1]).frames:
                    raise ValueError("unaligned recording")
                c=Conversation(stem,stem,tuple(str(x.relative_to(DATA_DIR)) for x in tracks),pair)
                rows,_,stats=label_conversation(c,"datahive",vad)
                it=dict(input=checks[name],tracks=[sha(p) for p in tracks],seconds=stats["duration_s"],
                        rows=[dict(r,split="val") for r in rows])
                with saved.open("x") as f:
                    json.dump(it,f)
            info["audio"][name]=it["input"]
            info["seconds"]+=it["seconds"]
            records+=it["rows"]
            print("processed",i+1,flush=True)
    with MANIFEST.open("x") as f:
        for row in records:
            f.write(json.dumps(row)+"\n")
    info["manifest"]=sha(MANIFEST)
    with (WORK/"fresh.json").open("x") as f:
        json.dump(info,f,indent=2)


if __name__=="__main__":
    main()
