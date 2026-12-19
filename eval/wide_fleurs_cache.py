"""Compute training-only features on additional FLEURS clips. No verification splits."""
import argparse
import json
import time

import numpy as np
import soundfile as sf

from cuewise import runtime
from language_dev import BASE, NAMES, model
from model.augment import phone_line
from model.integrity import sha
from regional_sources import CODES, verify
from wide_cache import DEST
from wide_fleurs import PIN, N
from wide_sources import PLAN, DATA, digest

SRC=DATA/"fleurs-train"
MODES=("natural","short","varied")


def views(x,mode,rng):
    if mode=="natural":
        return x
    if mode=="short":
        n=int(rng.integers(20800,56001))
        stop=int(rng.integers(min(n,len(x)),len(x)+1))
        x=x[max(0,stop-n):stop]
        if rng.uniform()<.33:
            x=phone_line(x,rng)
        return np.pad(x,(0,int(rng.integers(800,5601))))
    if mode!="varied":
        raise ValueError("unknown view")
    # Vocal tract and channel perturbations, identical across language labels.
    speed=np.exp(rng.uniform(-.16,.16))
    a=np.interp(np.arange(0,len(x)-1,speed),np.arange(len(x)),x).astype("f")
    if rng.uniform()<.6:
        a=phone_line(a,rng)
    gain=np.float32(10**(rng.uniform(-7,4)/20))
    return np.pad(np.clip(a*gain,-1,1),(0,int(rng.integers(0,6401))))[-128000:]


def capture(code,items,net,mode):
    silent=runtime.features(np.zeros(0,"f"))
    rows=[]
    values=[]
    for r in items:
        verify(SRC,r)
        if r["lang"]!=code:
            raise ValueError("wrong code")
        a,sr=sf.read(SRC/r["file"],dtype="int16")
        if sr!=16000 or digest(a.astype("<i2",copy=False).tobytes())!=r["pcm"]:
            raise ValueError("invalid waveform")
        seed=int(r["pcm"][:16],16)
        x=views(a.astype("f")/32768.,mode,np.random.default_rng(seed))
        outputs=net.run(NAMES,{"input_features":runtime.features(x),"agent_features":silent})
        cols=outputs[:3]+[t for h in outputs[3:] for t in (h.mean(1),h.std(1))]
        values.append([v[0].astype("f2") for v in cols])
        # Source ID split before augmentation. Primary development data also remain separate.
        group="dev" if int(r["pcm"][-10:],16)%8==0 else "calibrate"
        rows.append((list(CODES).index(code),group,r["pcm"],digest(x.tobytes()),len(x)))
    data=dict(zip(("y","group","pcm","hash","length"),map(np.stack,zip(*rows)),strict=True))
    for i,block in enumerate(zip(*values)):
        z=np.stack(block)
        if not np.isfinite(z).all():
            raise ValueError("invalid activation")
        data[f"x{i}"]=z
    return data


def run(mode,threads,partial=False):
    folder=DEST/("fleurs-"+mode)
    folder.mkdir(exist_ok=True,parents=True)
    host=sha(BASE)
    net=model(threads)
    start=time.monotonic()
    for code in CODES:
        if partial and not (SRC/(code+".json")).exists():
            break
        manifest=SRC/(code+".json")
        source=json.loads(manifest.read_text())
        if (tuple(source["pin"])!=PIN or source["split"]!="train" or source["plan"]!=sha(PLAN)
                or source["code"]!=sha("eval/wide_fleurs.py") or len(source["entries"])!=N["train"]):
            raise ValueError("unexpected training manifest")
        path=folder/(code+".npz")
        proto=dict(code=sha(__file__),manifest=sha(manifest),plan=sha(PLAN),host=host,mode=mode,group=code)
        out=path.with_suffix(".json")
        if out.exists():
            meta=json.loads(out.read_text())
            if meta["features"]!=sha(path) or any(meta[k]!=v for k,v in proto.items()):
                raise ValueError("changed cache")
            continue
        data=capture(code,source["entries"],net,mode)
        with path.with_suffix(".tmp").open("wb") as f:
            np.savez_compressed(f,**data)
        path.with_suffix(".tmp").replace(path)
        with out.open("x") as f:
            json.dump(dict(**proto,features=sha(path),n=len(data["y"])),f,indent=2)
        print(code,len(data["y"]),sum(data["group"]=="dev"),round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=MODES)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--partial",action="store_true")
    args=p.parse_args()
    run(args.mode,args.threads,args.partial)
