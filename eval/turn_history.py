"""Build a causal local energy probe for decision timing experiments."""
import numpy as np
import soundfile as sf

from model import turn_history as H, turn_value as M
from model.integrity import sha
import turn_value as V
import turn_finish_reads as R


def prepare():
    for name in R.P.FIT:
        for i,path in enumerate(R.tracks(name)):
            events, _ = R.read(name,i,path)
            stops = events[:,0,None]+V.TIMES
            mask = stops<events[:,1,None]
            out = np.full((*stops.shape,400),np.nan,np.float32)
            pcm,sr = sf.read(path,dtype="int16")
            if sr!=16000 or pcm.ndim != 1:
                raise ValueError("invalid audio")
            # Match the live signed PCM16 conversion and window.
            for a,b in zip(*np.where(mask)):
                end = int(stops[a,b])*16
                x = pcm[max(0,end-128000):end].astype(np.float32)/32768
                out[a,b] = H.energy(np.pad(x,(128000-len(x),0)))
            dest = H.OUT/f"{name}-{i:02}.npz"
            with dest.open("xb") as f:
                np.savez(f,frames=out,events=events,source=sha(path),code=sha(H.__file__))
        print(name,flush=True)


def extract(name,d):
    arrays = []
    for i,(path,rows) in enumerate(R.tracks(name).items()):
        with np.load(H.OUT/f"{name}-{i:02}.npz",allow_pickle=False) as cache:
            events,state = R.read(name,i,path)
            if (cache["source"]!=sha(path) or cache["code"]!=sha(H.__file__) or
                    not np.array_equal(events,cache["events"])):
                raise ValueError("wrong VAD window")
            valid = np.isfinite(cache["frames"][:,:,0])
            signals = H.history(cache["frames"][valid])
            aligned = V.V.match([r["decision_time"]*1000 for r in rows],events[:,0])
            x = np.full((len(events)+len(rows)-len(aligned),len(V.TIMES),signals.shape[1]),np.nan)
            x[:len(events)][valid] = signals
            arrays.append(x)
    history = np.concatenate(arrays)
    if not np.array_equal(np.isfinite(history[:,:,0]),np.isfinite(d.finish)):
        raise ValueError("missing observations")
    return history


if __name__=="__main__":
    prepare()
