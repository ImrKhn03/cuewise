"""Two causal reads of each fixed mixture. No real conversations are exported."""
from functools import lru_cache
import hashlib
import numpy as np
import soundfile as sf
from model.data import read_window
from model.echoed import with_echo
from model.full_records import ROOT, sample
from model.overlap_cache import eligible
from prepare_derived import partner
from intent_screen import signals

TRACK=132800  # 7.5 seconds before onset, 800 ms after
EARLY=128000
WAVES=lru_cache(maxsize=1)(signals)


@lru_cache(maxsize=1024)
def length(path):
    return sf.info(ROOT/path).frames


def complete(row):
    end=round(row["onset"]*16000)+12800
    return end>=TRACK and min(length(row["audio_path"]),length(partner(row["audio_path"])))>=end


def selected(all_rows):
    rows=[r for r in eligible(all_rows) if complete(r)]
    return [row for s in sorted({r["session"] for r in rows})
            for row in sample([r for r in rows if r["session"]==s],40)]


def mix(row,kind):
    if kind not in ("partner","synthetic"):
        raise ValueError("unknown playback source")
    seed=int(hashlib.sha256(("v096/"+row["id"]).encode()).hexdigest()[:12],16)
    end=round(row["onset"]*16000)+12800
    def load(path):
        a=read_window(ROOT/path,(end-TRACK)/16000,end/16000)
        if len(a)!=TRACK:
            raise ValueError("incomplete window")
        return a
    clean=load(row["audio_path"])
    if kind=="partner":
        ref=load(partner(row["audio_path"]))
    else:
        waves=WAVES()
        src=waves[seed%len(waves)]
        # End the 800 ms read within the agent's pre-recorded phrase.
        ref=src[:max(12800,int(len(src)*.85))]
        if len(ref)<12800:
            raise ValueError("short reference")
        ref=np.pad(ref,(TRACK-len(ref),0))
    mic=with_echo(clean,ref,np.random.default_rng(seed))
    return mic,ref,row["overlap_class"]=="barge_in"


def pcm(a):
    return np.rint(np.clip(a,-1,32767/32768)*32768).astype("<i2").tobytes()
