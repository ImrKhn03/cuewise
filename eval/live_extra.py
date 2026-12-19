"""Secondary sources for the locked evaluation. No fitting, speaker lookup or transcript collection."""
from collections import Counter
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import soundfile as sf
import onnxruntime as ort

from cuewise import Cuewise
from domain_evidence import DEST as DOMAIN, manifest, AUDIT, rows
from live_lock import verify, MODEL, PARENT, SMART, DEST, WORK
from model.integrity import sha
from regional_sources import CODES, INDIA, DATA, SOURCES, verify as verify_file


def previous():
    seen=set()
    for p in (list(DOMAIN.glob("*.npz"))+list((WORK/"language").glob("*.npz"))+
              list((WORK/"indic").glob("???.npz"))):
        with np.load(p,allow_pickle=False) as f:
            if "hash" in f:
                seen.update(f["hash"].tolist())
    return seen


def audit(name):
    token=verify()
    out=DEST/("extra-"+name+".json")
    if out.exists():
        raise FileExistsError("already scored")
    ort.set_default_logger_severity(3)
    engines={k:Cuewise.load(p,threads=2) for k,p in (("full",MODEL),("parent",PARENT),("smart",SMART))}
    report=dict(lock=token,script=sha(__file__),study=name)
    seen=previous()
    removed=Counter()
    aggregate={}
    langs=list(CODES)
    def measure(x,lang,kind,y=None):
        by_lang=aggregate.setdefault(kind,{})
        counter=by_lang.setdefault(lang,Counter())
        digest=hashlib.sha256(x.tobytes()).hexdigest()
        if name=="domain":
            if digest in seen:
                removed["duplicated"]+=1
                return
            seen.add(digest)
        a,b=[engines[k]._run(x,None) for k in ("full","parent")]
        counter["n"]+=1
        counter["old"]+=int(langs[int(b["language"].argmax())]==lang)
        counter["new"]+=int(langs[int(a["language"].argmax())]==lang)
        counter["drift"]+=int(any(not np.array_equal(a[k],b[k]) for k in b if k!="language"))
        if y is None:
            ids=np.array([langs.index(k) for k in [*INDIA,"eng"]])
            counter["region"]+=int(langs[ids[a["language"][0,ids].argmax()]]==lang)
        else:
            counter["end"]+=int(y)
            smart=engines["smart"]._run(x,None)
            for k,scores in (("general",a),("smart",smart)):
                pred=scores["end_of_turn"].item()>=.5
                counter[k+"_hit" if y else k+"_early"]+=int(pred)
    if name=="spoken":
        meta=json.loads((DATA/"spoken.json").read_text())
        if tuple(meta["source"])!=SOURCES["speech"] or meta["plan"]!=sha(WORK/"spoken-plan.json"):
            raise ValueError("unexpected speech manifest")
        report.update(source=meta["source"],manifest=sha(DATA/"spoken.json"))
        for d in meta["entries"]:
            verify_file(DATA/"spoken",d)
            x,rate=sf.read(DATA/"spoken"/d["file"],dtype="float32")
            if len(x)!=d["length"] or rate!=16000 or x.ndim!=1:
                raise ValueError("invalid speech")
            removed["missing"]+=d["missing"]
            removed["invalid"]+=d["invalid"]
            for i,j in d["intervals"]:
                if not 0<=i<j<=len(x):
                    raise ValueError("bad interval")
                measure(x[max(i,j-128000):j],d["lang"],"segment")
                measure(x[max(0,j-128000):j],d["lang"],"context")
            print(d["lang"],len(d["intervals"]),flush=True)
    elif name=="domain":
        src=manifest()[f"data/train-{AUDIT:05}-of-00083.parquet"]
        report.update(source=SOURCES["smart"],shard=src["lfs"]["oid"],n=AUDIT,plan=sha(WORK/"domain-plan.json"))
        for i,(lang,part,y,x,digest) in enumerate(rows(src,AUDIT),1):
            if hashlib.sha256(x.tobytes()).hexdigest()!=digest:
                raise ValueError("unexpected sample")
            measure(x,lang,part,y)
            if i%100==0:
                print(i,flush=True)
    report["counts"]=aggregate
    report["omitted"]=removed
    report["totals"]={k:sum((v for v in values.values()),start=Counter()) for k,values in aggregate.items()}
    print(report["totals"])
    if verify()!=token:
        raise ValueError("changed lock")
    with out.open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name",choices=["spoken","domain"])
    audit(p.parse_args().name)
