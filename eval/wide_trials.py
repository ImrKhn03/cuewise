"""Prepare playback trials from previously unused calls and fixed role annotations."""
from collections import Counter
from functools import lru_cache
from io import BytesIO
import json

import numpy as np
import soundfile as sf

from live_cases import (Trial,RATE,PRE,POST,MODES,read_window,key,partner,eligible,length,
                        sample,mix,pcm,rms,ROOT)
from wide_calls import sessions
from wide_rooms import devices
from wide_sources import asset

MAPPING={"Floor-taking Competitive Interruption":"take","Acknowledgement Backchannel":"ack"}


@lru_cache(maxsize=1)
def room_bank():
    # Use matched recorded reference/microphone tracks and one room per trial.
    result=[]
    for shard in range(6):
        for call,mode,ref,mic in devices("confirm",shard):
            if mode.startswith("farend") and len(ref)==len(mic) and len(ref)>=POST+28800:
                result.append((call,ref,mic))
    if not result:
        raise ValueError("empty device pool")
    return result


def room_mix(token,clean,lead):
    rng=np.random.default_rng(int(key(token+"device"),16))
    n=len(clean)-PRE+lead
    room,ref,echo=room_bank()[rng.integers(len(room_bank()))]
    starts=np.arange(0,len(ref)-n+1,1600)
    strength=np.array([rms(echo[i:i+n]) for i in starts])
    i=rng.choice(starts[strength>=np.median(strength)])
    ref,echo=ref[i:i+n],echo[i:i+n]
    near=max(rms(clean[-(POST+lead):]),.003)
    if rms(echo)>1.e-5:
        echo=echo*min(near*10**(rng.uniform(-18,3)/20)/rms(echo),80.)
    x=clean.copy()
    x[-n:]+=echo
    return pcm(x),pcm(np.pad(ref,(len(x)-n,0))),room


def calls(modes=MODES):
    if not set(modes).issubset(MODES):
        raise ValueError("invalid playback mode")
    seen=set()
    for group in sessions():
        for row in sample(eligible(group),40):
            t=round(row["onset"]*RATE)
            paths=(row["audio_path"],partner(row["audio_path"]))
            if t<PRE or t+POST>min(length(k) for k in paths):
                continue
            a,y=[read_window(ROOT/p,(t-PRE)/RATE,(t+POST)/RATE) for p in paths]
            token=key(row["id"])
            if len(a)!=PRE+POST or len(a)!=len(y) or token in seen:
                raise ValueError("unexpected or repeated interruption")
            seen.add(token)
            lead=int(np.random.default_rng(int(token,16)).integers(16000,28801))
            target={"barge_in":"take","backchannel":"ack"}[row["overlap_class"]]
            for mode in modes:
                mic,ref,room=(room_mix(token,a,lead) if mode=="device" else mix(token,a,lead,mode,"confirm",y))
                yield Trial(token,key(row["session"]),row["language"],mode,target,lead,mic,ref,PRE-lead,room)


def resample(track):
    """48 kHz to 16 kHz with a centered lowpass and no residual group delay."""
    if track.ndim!=1 or not np.isfinite(track).all() or len(track)<97:
        raise ValueError("invalid script audio")
    t=np.arange(-48,49)
    kernel=.305*np.sinc(.305*t)*np.kaiser(len(t),8.)
    kernel/=kernel.sum()
    # Applying the same linear filter to both channels preserves alignment.
    return np.convolve(track,kernel.astype("f"),mode="same")[::3].astype("f")


def read_track(record):
    x,sr=sf.read(BytesIO(record["bytes"]),dtype="float32")
    if sr!=48000:
        raise ValueError("unexpected script rate")
    return resample(x)


def window(x,t):
    if t<0 or t+POST>len(x):
        raise ValueError("incomplete decision interval")
    return np.pad(x[max(0,t-PRE):t+POST],(max(0,PRE-t),0))


def scripted():
    import pyarrow.parquet as pq
    source=pq.ParquetFile(asset("script"))
    for group in source.iter_batches(batch_size=1):
        row=group.to_pylist()[0]
        tracks=[read_track(row[f"speaker_{i}_audio"]) for i in (1,2)]
        call=key(json.loads(row["authored"])["spec_id"])
        for i in (1,2):
            annotations=row[f"speaker_{i}_annotation_a"]
            for j,mark in enumerate(annotations):
                if mark["label"] not in MAPPING:
                    continue
                t=round(mark["start_s"]*RATE)
                if t+POST>min(map(len,tracks)):
                    continue
                token=key(f'{row["conversation_id"]}/{i}/{j}')
                # Left pad the start of the recording. A trial with insufficient
                # real audio after the labeled onset is excluded above.
                a,b=[window(x,t) for x in tracks]
                if i==2:
                    a,b=b,a
                lead=int(np.random.default_rng(int(token,16)).integers(16000,28801))
                mic,ref,room=mix(token,a,lead,"partner","confirm",b)
                yield Trial(token,call,"en","script",MAPPING[mark["label"]],lead,mic,ref,PRE-lead,room)


def controls():
    for i in range(6):
        for call,mode,ref,mic in devices("confirm",i):
            if mode.startswith("farend") and len(ref)==len(mic):
                yield Trial(key(call+mode),call,"-",mode,"pure",None,pcm(mic),pcm(ref),0,call)


def pauses():
    for group in sessions():
        rows=[r for r in group if r["event"]=="pause" and not r.get("self_bc_like")
              and not r.get("onset_in_overlap") and (r["pause_s"] is None or r["pause_s"]>.2)]
        if any(type(r["end_of_turn"])!=bool or r["language"] not in ("en","hi","ru") for r in rows):
            raise ValueError("invalid pause")
        yield from sample(rows,40)


def preflight():
    counts=Counter()
    unique=set()
    by_mode={k:set() for k in MODES}
    for fn in (scripted,calls,controls):
        for x in fn():
            token=x.key,x.source
            if token in unique or len(x.mic)!=len(x.ref):
                raise ValueError("duplicate trial")
            unique.add(token)
            counts[x.source,x.target,x.language]+=1
            if x.source in MODES:
                by_mode[x.source].add((x.key,x.target))
            if x.onset is not None and len(x.window(x.onset+12800)[0])!=PRE*2:
                raise ValueError("truncated decision")
        print(fn.__name__,counts,flush=True)
        counts.clear()
    if any(by_mode[k]!=by_mode["device"] for k in MODES):
        raise ValueError("unmatched modes")
    print("pauses",Counter((r["language"],r["end_of_turn"]) for r in pauses()))


if __name__=="__main__":
    preflight()
