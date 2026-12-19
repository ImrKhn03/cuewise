"""Separate multilingual read-speech diagnostics. No benchmark test partition."""
from io import BytesIO
import json
import soundfile as sf
import numpy as np
from regional_sources import DATA, SOURCES, verify, key, sha
from live_sources import store
from phone_sources import directory, stream

LANGS=dict(zip(("english","french","german","polish","portuguese","russian","spanish","turkish"),
               "eng fra deu pol por rus spa tur".split(),strict=True))
FOLDER=DATA/"pauses-check"


def collect(meta,code):
    src=stream("pauses",meta)
    options=[]
    for j in range(src.num_row_groups):
        t=src.read_row_group(j,columns=["id","duration","silence_spans"])
        for i,r in enumerate(t.to_pylist()):
            spans=r["silence_spans"] or []
            if not spans or spans[-1]["end"]-spans[-1]["start"]<.19999:
                continue
            options.append((key(r["id"]),j,i,spans,r["duration"]))
    take=sorted(options)[:128]
    rows=[]
    for j in sorted({d[1] for d in take}):
        sounds=src.read_row_group(j,columns=["audio.bytes"])["audio"]
        for ident,g,i,spans,duration in take:
            if g!=j:
                continue
            b=sounds[i].as_py()["bytes"]
            x,sr=sf.read(BytesIO(b),dtype="float32")
            if sr!=16000 or x.ndim!=1 or abs(len(x)/sr-duration)>.04:
                raise ValueError("audio length mismatch")
            times=[]
            # Score once at 200 ms of a real pause. Short gaps are not eligible.
            for k,d in enumerate(spans):
                pause=d["end"]-d["start"]
                if pause<.19999 or pause>5:
                    continue
                end=round((d["start"]+.2)*sr)
                if end>len(x)+2 or end<=0:
                    raise ValueError("decision outside audio")
                times.append([min(end,len(x)),int(k+1==len(spans))])
            if times:
                path=FOLDER/(code+"-"+ident+".mp3")
                store(path,b)
                rows.append(dict(file=path.name,sha=sha(path),lang=code,times=times))
    return rows


if __name__=="__main__":
    FOLDER.mkdir(exist_ok=True)
    tree=directory("pauses","data/validation")
    entries=[]
    for lang,code in LANGS.items():
        dest=FOLDER/(code+".json")
        if not dest.exists():
            meta,=[v for k,v in tree.items() if f"ml-{lang}-" in k]
            rows=collect(meta,code)
            with dest.open("x") as f:
                json.dump(rows,f)
        rows=json.loads(dest.read_text())
        for r in rows:
            verify(FOLDER,r)
        print(code,len(rows),sum(len(r["times"]) for r in rows),flush=True)
        entries.extend(rows)
    with FOLDER.with_suffix(".json").open("x") as f:
        json.dump(dict(source=SOURCES["pauses"],code=sha(__file__),entries=entries),f,indent=2)
