"""Packet replay cases. All labels and true timestamps stay outside the detector."""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from io import BytesIO
import json
import numpy as np
import soundfile as sf
from live_sources import DATA, WORK, REPOS
from late_cases import WAVES, pcm, length
from model.full_records import ROOT, sample
from model.integrity import sha
from model.data import read_window
from model.echo_data import rms, echo_of, gate
from model.overlap_cache import eligible
from prepare_derived import partner

RATE=16000
PACKET=512
PRE=RATE*8
POST=RATE*5//4
MODES=("synthetic","partner","device")


@dataclass
class Trial:
    key: str
    call: str
    language: str
    source: str
    target: str
    onset: int | None   # relative to the beginning of the playback trial
    mic: bytes
    ref: bytes
    warm: int = 0      # samples of preceding context, before the trial starts
    room: str = ""

    def __post_init__(self):
        if len(self.mic)!=len(self.ref) or len(self.mic)%2 or len(self.mic)<=2*self.warm:
            raise ValueError("unaligned channels")

    def packets(self):
        for pos in range(2*self.warm,len(self.mic),2*PACKET):
            yield self.mic[pos:pos+2*PACKET],self.ref[pos:pos+2*PACKET]

    def window(self, t):
        """Matched reads for offline diagnostics only, with t in samples."""
        end=self.warm+t
        if not 0 < end <= len(self.mic)//2:
            raise ValueError("outside trial")
        return tuple(v[max(0,end-PRE)*2:end*2] for v in (self.mic,self.ref))


def key(s):
    return hashlib.sha256(("live-v1/"+s).encode()).hexdigest()[:16]


def manifest(name):
    meta=json.loads((DATA/(name+".json")).read_text())
    if tuple(meta["source"])!=REPOS[name.split("-")[0]]:
        raise ValueError("unexpected source")
    return meta["entries"]


def paths(folder,items):
    for d in items:
        path=DATA/folder/d["file"]
        if path.parent!=DATA/folder or sha(path)!=d["sha"]:
            raise ValueError("changed data")
        yield path


@lru_cache(maxsize=2)
def devices(part):
    folder="aec-"+part
    seen={k:{r["id"] for r in manifest("aec-"+k)} for k in ("dev","check")}
    if seen["dev"] & seen["check"]:
        raise ValueError("repeated recording identifier")
    result=[]
    for item in manifest(folder):
        for mode,files in sorted(item["recordings"].items()):
            ref,mic=[sf.read(p,dtype="float32")[0] for p in paths(folder,files)]
            result.append((key(item["id"]),mode,ref,mic))
    return result


def recorded(part):
    for call,mode,ref,mic in devices(part):
        yield Trial(key(call+mode),call,"-",mode,
                    "pure" if mode.startswith("farend") else "double",
                    None,pcm(mic),pcm(ref),room=call)


def rows(part):
    if part=="dev":
        from late_replay import load
        all_rows,chosen=load()
        return [dict(r,language="en") for r in chosen]
    if part!="check":
        raise ValueError("unknown split")
    all_rows=[]
    for path in paths("calls",manifest("calls")):
        info=json.loads(path.read_text())
        if [sha(path.with_suffix(f".ch{j}.flac")) for j in (0,1)]!=info["files"]:
            raise ValueError("recordings changed")
        all_rows.extend(info["rows"])
    if any(r["split"]!="val" or r["corpus"]!="hive_multilingual" for r in all_rows):
        raise ValueError("unexpected split")
    candidates=eligible(all_rows)
    return [r for call in sorted({r["session"] for r in candidates})
            for r in sample([v for v in candidates if v["session"]==call],40)]


def fake_play(n,rng):
    """An uninterrupted queue of unrelated English and Hindi TTS phrases."""
    a=[]
    while sum(map(len,a))<n+16000:
        a.extend([WAVES()[rng.integers(len(WAVES()))],np.zeros(rng.integers(400,2801),"f")])
    start=rng.integers(0,16000)
    return np.concatenate(a)[start:start+n]


def mix(id_,clean,lead,mode,part,track=None):
    rng=np.random.default_rng(int(key(id_+mode),16))
    n=len(clean)-PRE+lead
    room=""
    if mode=="device":
        # Pick a far-end-only real room segment, independent of the target.
        pairs=[v for v in devices(part) if v[1].startswith("farend") and len(v[2])>=n]
        room,_,ref,mic=pairs[rng.integers(len(pairs))]
        starts=np.arange(0,len(ref)-n+1,1600)
        strengths=np.array([rms(mic[i:i+n]) for i in starts])
        i=rng.choice(starts[strengths>=np.median(strengths)])
        ref=ref[i:i+n]
        echo=mic[i:i+n]
    else:
        if mode=="synthetic":
            ref=fake_play(n,rng)
        elif mode=="partner":
            ref=track[-n:]
        else:
            raise ValueError("unknown playback source")
        echo=echo_of(gate(ref),rng,1.)
    # Set simulated echo strength once per scene. The detector receives PCM only.
    near=max(rms(clean[-(POST+lead):]),.003)
    if rms(echo)>1e-5:
        echo=echo*min(near*10**(rng.uniform(-18,3)/20)/rms(echo),80.)
    mic=clean.copy()
    mic[-n:]+=echo
    return pcm(mic),pcm(np.pad(ref,(len(mic)-n,0))),room


def conversations(part,modes=MODES):
    for r in rows(part):
        t=round(r["onset"]*RATE)
        if t<PRE or t+POST>min(length(p) for p in (r["audio_path"],partner(r["audio_path"]))):
            continue
        identity=key(r["id"])
        rng=np.random.default_rng(int(identity,16))
        lead=int(rng.integers(16000,28801))
        x,y=[read_window(ROOT/p,(t-PRE)/RATE,(t+POST)/RATE) for p in (r["audio_path"],partner(r["audio_path"]))]
        if len(x)!=PRE+POST or len(x)!=len(y):
            raise ValueError("short case")
        for mode in modes:
            mic,ref,room=mix(identity,x,lead,mode,part,y)
            yield Trial(identity,key(r["session"]),r["language"],mode,
                        "take" if r["overlap_class"]=="barge_in" else "ack",lead,mic,ref,PRE-lead,room)
