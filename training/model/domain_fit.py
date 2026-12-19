"""Additional in-domain utterances for the original language inventory.

Use the same deterministic validation flag as the repository. Remove exact
duplicates before any screening. Rows used by the encoder remain in-domain
development evidence even if the language head has never seen them.
"""
from pathlib import Path
import json
import numpy as np
from . import regional as R
from .integrity import sha
from regional_sources import LANG, SOURCES

FOLDER=R.WORK/"domain"
NAMES=(25,26)


def samples(features, names=NAMES):
    seen=set()
    for name in ("anchors","protect","dev","calibrate","regional","indic"):
        with np.load(R.FOLDER/(name+".npz"),allow_pickle=False) as f:
            seen.update(f["hash"].tolist())
    for path in sorted((R.WORK/"indic").glob("???.npz")):
        with np.load(path,allow_pickle=False) as f:
            seen.update(f["hash"].tolist())
    cache=[]
    for n in names:
        if n not in NAMES:
            raise ValueError("shard is reserved for audit")
        path=FOLDER/(str(n)+".npz")
        meta=json.loads(path.with_suffix(".json").read_text())
        if (sha(path)!=meta["features"] or sha("eval/domain_evidence.py")!=meta["code"] or
                tuple(meta["source"])!=SOURCES["smart"] or sha(R.BASE)!=meta["base"]):
            raise ValueError("changed domain features")
        with np.load(path,allow_pickle=False) as f:
            y=f["y"]
            if np.any((y<0)|(y>=len(LANG))) or not set(f["group"])<= {"calibrate","dev"}:
                raise ValueError("unexpected domain sample")
            cache.append((n,f["group"]=="dev",y,f["hash"]))
    held={k for _,val,_,hashes in cache for k in hashes[val]}
    for n,val,y,keys in cache:
        indices=[]
        for i,k in enumerate(keys):
            if k in seen or (not val[i] and k in held):
                continue
            seen.add(k)
            indices.append(i)
        with np.load(FOLDER/(str(n)+".npz"),allow_pickle=False) as f:
            x=np.concatenate([f[f"x{i}"][indices] for i in features],axis=1).astype("f")
            yield R.Examples(x,f["x0"][indices].astype("f"),y[indices],np.full(len(indices),"domain"),
                             val[indices],np.full(len(indices),str(n)))


def combined(d,features,names=NAMES):
    if not names:
        return d
    chunks=[d,*samples(features,names)]
    return R.Examples(*(np.concatenate([getattr(e,k) for e in chunks]) for k in R.Examples.__annotations__))


def provenance():
    return {str(n):sha(FOLDER/(str(n)+".npz")) for n in NAMES}
