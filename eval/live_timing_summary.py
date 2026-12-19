"""Verify balanced, paired performance samples and save a compact portable record."""
from pathlib import Path
import argparse
import json

import numpy as np
from live_lock import verify,MODEL,SMART,PARENT,WORK,DEST
from model.integrity import sha


def summaries(work,model,parent=PARENT):
    lock=verify()
    out=dict(lock=lock,model=sha(model),paired={},queue=[],files={},
             rules="Full and reference in opposite orders on identical windows. Both p50 and p95 must be lower in each raw trial.")
    inputs=set()
    platforms=set()
    raw_pass=[]
    for mode in ("raw","pause","late","queue"):
        for r in (0,1):
            path=work/(mode+str(r)+".json")
            d=json.loads(path.read_text())
            out["files"][str(path)]=sha(path)
            if (d["n"]!=128 or d["threads"]!=4 or d["reverse"]!=r or d["hashes"]!=dict(
                    reference=sha(parent if mode=="late" else SMART),full=sha(model))):
                raise ValueError("incorrect model, settings or order")
            inputs.add(d["inputs"])
            platforms.add((d["cpu"],d["node"]))
            if mode=="queue":
                if d["parallel"]!=1 or d["workers_per_model"]!=1 or set(d["results"])!={"1","4","8"}:
                    raise ValueError("unmatched queue trials")
                out["queue"].append(d)
                continue
            if d["mode"]!=mode:
                raise ValueError("wrong path")
            samples={}
            for key,row in d["results"].items():
                xs=samples[key]=np.array(row["samples_ms"])
                if len(xs)!=128 or not np.isfinite(xs).all() or np.any(xs<=0):
                    raise ValueError("invalid latency")
                np.testing.assert_allclose([row["p50_ms"],row["p95_ms"]],
                    [np.median(xs),np.percentile(xs,95,method="inverted_cdf")],atol=.00056,rtol=0)
            comparison=samples["full"]-samples["reference"]
            if not int(sum(comparison<0))<=d["wins"]<=int(sum(comparison<=0)):
                raise ValueError("unpaired wins")
            passed=all(d["results"]["full"][k]<d["results"]["reference"][k] for k in ("p50_ms","p95_ms"))
            if mode=="raw":
                raw_pass.append(passed)
            d.update(both_lower=passed,median_difference_ms=round(float(np.median(comparison)),4))
            out["paired"].setdefault(mode,[]).append(d)
    if len(inputs)!=1 or len(platforms)!=1 or len(raw_pass)!=2:
        raise ValueError("windows or environment mismatch")
    out["passed_raw"]=all(raw_pass)
    out["scripts"]={k:sha(k) for k in ("js/live-pair.mjs","js/live-concurrency.mjs","eval/node_windows.py",__file__)}
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--work",type=Path,default=WORK)
    p.add_argument("--model",type=Path,default=MODEL)
    p.add_argument("--output",type=Path,default=DEST/"timing.json")
    args=p.parse_args()
    result=summaries(args.work,args.model)
    with args.output.open("x") as f:
        json.dump(result,f,allow_nan=False,indent=2)
    print("passed",result["passed_raw"])
    for k,r in result["paired"].items():
        print(k,[(v["wins"],v["both_lower"]) for v in r])
