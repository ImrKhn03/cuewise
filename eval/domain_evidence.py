"""Language and pause evidence for the endpoint domain without restoring large raw files."""
from io import BytesIO
import gc
import hashlib
import json
import time
import shutil

import numpy as np
import soundfile as sf
from cuewise import runtime
from phone_sources import directory,stream
from regional_sources import SOURCES,LANG,WORK
from prepare_smart_turn import val_bucket
from language_dev import BASE,sha,NAMES,model

DEST=WORK/"domain"
SHARDS=(25,26)
AUDIT=35


def manifest():
    return directory("smart","data")


def rows(meta,n):
    if n not in SHARDS+(AUDIT,) or meta["path"]!=f"data/train-{n:05}-of-00083.parquet":
        raise ValueError("unplanned training shard")
    source=stream("smart",meta)
    for batch in source.iter_batches(batch_size=32,columns=["audio","id","language","endpoint_bool"]):
        for r in batch.to_pylist():
            lang=r["language"]
            if lang in ("eng","hin") or lang not in LANG:
                continue
            y=r["endpoint_bool"]
            if y is None:
                continue
            raw,sr=sf.read(BytesIO(r["audio"]["bytes"]),dtype="float32",always_2d=True)
            if sr!=16000 or not len(raw) or not np.isfinite(raw).all():
                raise ValueError("unexpected format")
            x=raw[-128000:,0]
            yield lang,"dev" if val_bucket(r["id"]) else "calibrate",int(y),x,hashlib.sha256(x.tobytes()).hexdigest()


def capture():
    DEST.mkdir(exist_ok=True)
    m=model()
    meta=manifest()
    silent=runtime.features(np.zeros(0,"f"))
    for n in SHARDS:
        path=DEST/f"{n}.npz"
        if path.exists():
            continue
        if shutil.disk_usage(WORK).free<1450*1024**2:
            raise OSError("low space for activation capture")
        info=meta[f"data/train-{n:05}-of-00083.parquet"]
        t=time.time()
        values=[]
        for lang,partition,y,x,digest in rows(info,n):
            result=m.run(NAMES+["end_of_turn","will_continue"],{"input_features":runtime.features(x),"agent_features":silent})
            feats=result[:3]+[v for layer in result[3:len(NAMES)] for v in (layer.mean(1),layer.std(1))]
            values.append([list(LANG).index(lang),partition,y,digest,result[-2].item(),result[-1].item(),
                           *[v[0].astype("f2") for v in feats]])
            if len(values)%500==0:
                print(n,len(values),round(time.time()-t,1),flush=True)
        gc.collect()
        keys=["y","group","endpoint","hash","end","hold"]+[f"x{i}" for i in range(13)]
        data=dict(zip(keys,map(np.stack,zip(*values)),strict=True))
        del values
        if any(not np.isfinite(v).all() for k,v in data.items() if k.startswith("x")):
            raise ValueError("nonfinite features")
        with path.open("xb") as f:
            np.savez_compressed(f,**data)
        with path.with_suffix(".json").open("x") as f:
            json.dump(dict(base=sha(BASE),source=SOURCES["smart"],shard=info["lfs"]["oid"],
                           features=sha(path),code=sha(__file__),rows=len(data["y"])),f,indent=2)
        print("complete",n,len(data["y"]),sum(data["group"]=="dev"),round(time.time()-t,1),flush=True)
        del data
        gc.collect()


if __name__=="__main__":
    capture()
