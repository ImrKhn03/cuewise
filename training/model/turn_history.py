"""Short-term acoustic history for the finish decision only.

Measure voice bursts relative to local background in the available window.
All inputs come from the caller before the decision packet.
"""
import json
import numpy as np
import soundfile as sf
from . import turn_value as M
from .integrity import sha, dataset_key

A = M.F.A
OUT = M.OUT/"history"


def energy(audio):
    samples = (len(audio)//320)*320
    return 10*np.log10(1e-10+np.mean(audio[:samples].reshape(-1,320)**2, axis=1))


def history(level):
    # 400 chronological, complete 20 ms energy frames. No center padding.
    level = np.asarray(level,dtype=np.float32)
    if level.shape[-1]!=400:
        raise ValueError("eight seconds expected")
    floor, peak = np.percentile(level,[10,95],axis=-1,keepdims=True)
    width = np.maximum(peak-floor, 6.)
    norm = np.clip((level-peak)/width,-1.,.3)
    result = [np.clip(floor,-85,-30),np.clip(peak,-65,0),width]
    for n in (5,10,20,35,60,100,200,400):
        s = norm[...,-n:]
        result.extend([s.mean(axis=-1,keepdims=True),s.std(axis=-1,keepdims=True)])
    for frac in (.25,.5,.75):
        voiced = norm > -frac
        last = np.argmax(voiced[...,::-1],axis=-1)
        last = np.where(voiced.any(axis=-1),last,400)
        result.extend([np.minimum(last[...,None],cap) for cap in (10,40,80)])
        for n in (10,25,50,100,200,400):
            v = voiced[...,-n:]
            result.extend([v.mean(axis=-1,keepdims=True),
                           np.sum(v[...,1:] & ~v[...,:-1],axis=-1,keepdims=True)])
        # The length of the last run after bridging gaps below 160 ms.
        idx = np.arange(400)
        recent = np.cumsum(voiced,axis=-1)
        gaps = (recent[...,8:]==recent[...,:-8]) & (idx[8:]<400-last[...,None])
        start = np.max(np.where(gaps,idx[8:]+1,0),axis=-1)
        run = np.maximum(0,400-last-start)
        result.extend([np.minimum(run[...,None],cap) for cap in (25,75,200)])
    return np.concatenate(result,axis=-1)


def frames(path, stops):
    result = np.zeros((len(stops),400),np.float32)
    # Use full aligned frames ending at each timestamp. Never use a future frame.
    with sf.SoundFile(path) as f:
        if f.samplerate != 16000 or f.channels != 1:
            raise ValueError("invalid recording")
        for j,stop in enumerate(stops):
            begin = int(stop)-128000
            f.seek(max(0,begin))
            x = f.read(max(0,int(stop)-max(0,begin)),dtype="float32")
            x = np.pad(x, (max(0,-begin), max(0,128000-max(0,-begin)-len(x))))
            result[j] = energy(x)
    return result


def train():
    from collections import defaultdict
    for n,rows in A.splits().items():
        mapping = defaultdict(list)
        stored = M.F.P.load_split(A.POOL, n)
        meta = stored["meta"]
        result = np.empty((len(meta),400),np.float32)
        for j,(i,ms,*_) in enumerate(meta):
            r = rows[int(i)]
            path = next(A.ROOT/r[k] for k in ("ihm_path","ihm_source","audio_path") if r.get(k) and (A.ROOT/r[k]).is_file())
            mapping[path].append((j,round(r["decision_time"]*16000)+int(ms)*16))
        key = dataset_key(rows,A.ROOT)
        info = json.loads((A.POOL/(n+".json")).read_text())
        if key != info["audio_rows"] or info["npz_sha256"] != sha(A.POOL/(n+".npz")):
            raise ValueError("changed pool")
        for path,items in mapping.items():
            ids,stops = zip(*items)
            result[list(ids)] = frames(path,stops)
        with (OUT/(n+".npz")).open("xb") as f:
            np.savez(f,frames=result,key=key,code=sha(__file__))
        print(n,len(meta),flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    train()
