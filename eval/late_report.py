"""Verify the evidence chain and report paired results with conversation-level resampling."""
import json
from pathlib import Path
import numpy as np

from model.late_transfer import WORK, DEST, PARENT, sha, verify
from model.intent_build import TRIAL


def check(ok,field):
    if not ok:
        raise ValueError("invalid study input: "+field)


def paired(rows,label):
    subset=[r for r in rows if r["y"]==label]
    if not subset:
        return None
    sessions=sorted({r["session"] for r in rows})
    group=np.zeros((len(sessions),2),int)
    gained=lost=0
    for r in subset:
        before=r["first"] or r["late"]
        after=r["first"] or r["new"]
        gained+=int(after and not before)
        lost+=int(before and not after)
        group[sessions.index(r["session"])]+=[int(after)-int(before),1]
    indices=np.random.default_rng(9600).integers(0,len(group),(10000,len(group)))
    n,d=group[indices].sum(1).T
    interval=np.percentile(100*n[d>0]/d[d>0],[2.5,97.5])
    return dict(added=gained,removed=lost,delta_pp=round(100*(gained-lost)/len(subset),3),
                paired_bootstrap_95_pp=interval.round(3).tolist())


def summarize(rows):
    out=dict(calls=len({r["session"] for r in rows}),positive=sum(r["y"] for r in rows),
             negative=sum(not r["y"] for r in rows),echo=sum(r["echo"] for r in rows))
    for name,keys in {"base500":["first"],"v095_500":["transfer"],"base800":["late"],"v096_800":["new"],
                      "base":["first","late"],"v096":["first","new"]}.items():
        sent=[r for r in rows if any(r[k] for k in keys)]
        out[name]=dict(caught=sum(r["y"] for r in sent),stops=sum(not r["y"] for r in sent))
    out.update(detection=paired(rows,True),false_stops=paired(rows,False))
    for idx,key in enumerate(("stream","room_guard")):
        events=[r["vad"][idx] for r in rows if "vad" in r]
        lags=[v[1] for v in events if v[1]>0]
        out[key]=dict(n=len(events),speaking_at_onset=sum(a for a,b,c in events),starts_by_500=len(lags),
                      starts_by_800=sum(c for a,b,c in events),any_activity=sum(a or c for a,b,c in events),
                      start_lag_median_ms=float(np.median(lags)) if lags else None)
    return out


def main():
    verify()
    keys=("plan","freeze","fresh","dev","choice","trial","replay","scripts")
    r={k:json.loads((WORK/(k+".json")).read_text()) for k in keys}
    lock=json.loads((WORK/"replay-lock.json").read_text())
    check(all(r["replay"][k]==v for k,v in lock.items() if k!="room"),"frozen replay")
    r["room_input_digest"]=lock["room"]
    for k,parent in (("fresh","plan"),("dev","freeze"),("choice","dev"),("trial","choice"),
                     ("replay","trial"),("replay","fresh")):
        check(r[k][parent]==sha(WORK/(parent+".json")),k+" "+parent)
    for k,src in (("fresh","eval/fresh_duplex.py"),("dev","eval/late_dev.py"),("choice","training/model/late_select.py"),
                  ("trial","training/model/late_build.py")):
        check(sha(src)==r[k]["code"],src)
    for file,digest in r["replay"]["code"].items():
        check(sha(file)==digest,file)
    for name,digest in r["dev"]["files"].items():
        check(sha(WORK/(name+".npz"))==digest,name)
    check(r["replay"]["graphs"]==[sha(PARENT),sha(TRIAL),sha(DEST)],"replay graphs")
    check(r["trial"]["model"]==sha(DEST) and r["trial"]["parent"]==sha(PARENT),"model")
    check(r["scripts"]["model"]==sha(DEST) and r["scripts"]["parent"]==sha(PARENT)
          and r["scripts"]["code"]==sha("eval/late_scripts.py"),"scripts")
    check(r["trial"]["outputs"]==r["replay"]["outputs"] and len(r["trial"]["outputs"])==11,"heads")
    results={}
    for kind in ("partner","synthetic","room"):
        path=WORK/(kind+".jsonl")
        check(sha(path)==r["replay"][kind]["sha"],kind)
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        check(len(rows)==r["replay"][kind]["count"]>0,kind+" samples")
        results[kind]=summarize(rows)
    check(all(results["partner"][k]==results["synthetic"][k] for k in ("positive","negative")),"paired counts")
    r["results"]=results
    r["passed_counts"]=all(d["v096"]["stops"]<=d["base"]["stops"] and
                           d["v096"]["caught"]>=d["base"]["caught"]+int(k=="synthetic")
                           for k,d in results.items())
    r["timing"]={}
    prior=json.loads(Path("docs/full-v095.json").read_text())["pair0"]
    for mode in ("raw","pause","late"):
        for i in (0,1):
            k=mode+str(i)
            t=json.loads((WORK/(k+".json")).read_text())
            check(t["mode"]==mode and t["reverse"]==i and t["threads"]==4 and t["n"]==128,k)
            check(t["hashes"]["full"]==sha(DEST) and t["inputs"]==prior["inputs"],k)
            check(t["hashes"]["reference"]==(sha(PARENT) if mode=="late" else prior["hashes"]["smart"]),k)
            r["timing"][k]=t
    r["files"]={s:sha(s) for s in ("js/late-pair.mjs","js/voice.mjs","js/cuewise.mjs","js/late.test.mjs",
        "js/check-overlap.mjs","NOTICE",
        "eval/late_report.py","eval/node_windows.py","python/cuewise/worker.py","training/model/tests/test_late_transfer.py")}
    r["plan_text"]=(WORK/"plan.json").read_text()
    r["freeze_text"]=(WORK/"freeze.json").read_text()
    with Path("docs/full-v096.json").open("x") as f:
        json.dump(r,f,indent=2,allow_nan=False)
        f.write("\n")
    print("passed counts",r["passed_counts"])
    print(results)


if __name__=="__main__":
    main()
