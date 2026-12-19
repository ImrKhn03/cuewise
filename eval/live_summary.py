"""Aggregate matched decisions by conversation. Never count adjacent packets as independent calls."""
import json
from collections import Counter
from pathlib import Path
import numpy as np

from live_lock import DEST, verify
from live_replay import load
from live_trials import SETS
from model.integrity import sha


def stats(x):
    if not len(x):
        return dict(n=0)
    return dict(n=len(x),median=round(float(np.median(x)),3),
                p95=round(float(np.percentile(x,95,method="inverted_cdf")),3))


def interval(groups,delta,*,scale=100.,n=10000):
    """Weighted by eligible examples, resampling their whole groups."""
    uniq,idx=np.unique(groups,return_inverse=True)
    if len(uniq)<2:
        return None
    rng=np.random.default_rng(20261217)
    w=rng.multinomial(len(uniq),np.full(len(uniq),1./len(uniq)),size=n)
    means=(w@np.bincount(idx,weights=delta))/(w@np.bincount(idx))
    return [round(float(x),3) for x in scale*np.quantile(means,[.025,.975])]


def delta(rows,test):
    diffs=np.array([int(test(r,"full"))-int(test(r,"parent")) for r in rows])
    return dict(net=int(diffs.sum()),gains=int(sum(diffs==1)),losses=int(sum(diffs==-1)),
                change_pp=round(float(diffs.mean()*100.),3) if len(rows) else None,
                ci95_pp=interval([r["call"] for r in rows],diffs))


def changes(rows):
    keys=set(k for r in rows for k in r.get("differences",{}))
    return {k:dict(episodes=sum(k in r.get("differences",{}) for r in rows),
                   maximum=max(r.get("differences",{}).get(k,0) for r in rows)) for k in sorted(keys)}


def judgment(r,system,mode):
    true=r["onset_ms"]
    if mode=="live":
        schedule=r["live"][system]
        events=schedule["decisions"]
        started=any(-150<=t-true<=350 for t in schedule["starts"])
        aligned=[e for e in events if -150<=e["start"]-true<=350]
    else:
        events=r["fixed"][system]
        started=True
        aligned=events
    stop=next((e for e in events if e["stop"]),None)
    delay=(stop["at"]-true if mode=="live" else stop["ms"]) if stop else None
    take=r["target"]=="take"
    correct=bool(take and stop is not None and 0<=delay<=1000 and stop in aligned)
    return dict(hit=correct,early=correct and stop["ms"]==500,late=correct and stop["ms"]==800,
                delay=delay if correct else None,wrong_time=bool(take and stop and not correct),
                false=bool(not take and stop),ack_early=bool(not take and stop and stop["ms"]==500),
                pre=bool(stop and delay<0),start=started,read=bool(aligned),
                on_time=correct and delay<=600,echo_block=bool(take and any(e["echo"]>=.5 for e in aligned)))


def performance(rows,mode,uncertainty=True):
    y={}
    for k in ("parent","full"):
        for r in rows:
            y[k,r["key"]]=judgment(r,k,mode)
    yes=[r for r in rows if r["target"]=="take"]
    no=[r for r in rows if r["target"]=="ack"]
    assert len(rows)==len(yes)+len(no)
    result=dict(episodes=len(rows),calls=len(set(r["call"] for r in rows)),take=len(yes),ack=len(no))
    for k in ("parent","full"):
        counts={field:sum(y[k,r["key"]][field] for r in rows)
                for field in ("hit","false","early","late","wrong_time","pre","ack_early","on_time","echo_block")}
        caught=[y[k,r["key"]]["delay"] for r in yes if y[k,r["key"]]["hit"]]
        counts["delay_ms"]=stats(caught)
        if mode=="live":
            counts["matched_start_take"]=sum(y[k,r["key"]]["start"] for r in yes)
            counts["matched_read_take"]=sum(y[k,r["key"]]["read"] for r in yes)
            counts["delay_from_matched_start_ms"]=stats([t-r["onset_ms"]+64 for r in yes for t in
                [next((s for s in r["live"][k]["starts"] if -150<=s-r["onset_ms"]<=350),None)] if t is not None])
            counts["starts"]=sum(len(r["live"][k]["starts"]) for r in rows)
            counts["decisions"]=sum(len(r["live"][k]["decisions"]) for r in rows)
        else:
            for ms in (500,800):
                counts[f"only_{ms}"]={name:sum(any(e["stop"] and e["ms"]==ms for e in r["fixed"][k])
                                             for r in group) for name,group in (("hit",yes),("false",no))}
        result[k]=counts
    if uncertainty:
        result["change"]={field:delta(group,lambda r,k:y[k,r["key"]][field])
                          for field,group in (("hit",yes),("false",no),("early",yes),("wrong_time",yes))}
    return result


def episode_summary(rows):
    if len({r["key"] for r in rows})!=len(rows):
        raise ValueError("duplicate event")
    label="lang" if len({r["lang"] for r in rows})>1 else "source"
    groups={s:[r for r in rows if r[label]==s] for s in sorted({r[label] for r in rows})}
    return dict(protected_drift=changes(rows),**{mode:dict(total=performance(rows,mode),
                groups={name:performance(sub,mode,False) for name,sub in groups.items()} if len(groups)>1 else {})
                for mode in ("live","fixed")})


def recorded(rows):
    def counts(group):
        sec=sum(r["seconds"] for r in group)
        summary=dict(n=len(group),ids=len({r["call"] for r in group}),seconds=round(sec,3))
        for k in ("parent","full"):
            live=[r["live"][k] for r in group]
            starts=sum(len(v["starts"]) for v in live)
            stops=sum(any(e["stop"] for e in v["decisions"]) for v in live)
            summary[k]=dict(with_start=sum(bool(v["starts"]) for v in live),starts=starts,
                            starts_per_minute=round(starts*60/sec,3),stops=stops,stops_per_minute=round(stops*60/sec,3))
        summary["stop_change"]=delta(group,lambda r,k:any(e["stop"] for e in r["live"][k]["decisions"]))
        return summary
    return {t:counts([r for r in rows if r["target"]==t]) for t in ("pure","double")}


def room_summary(rows):
    def counts(group):
        result=dict(pairs=len(group),ids=len(set(r["call"] for r in group)),protected_drift=changes(group))
        for kind in ("playback","double"):
            result[kind]={k:dict(echo=sum(r[kind][k]["echo"]>=.5 for r in group),
                                 stops=sum(r[kind][k]["stop"] for r in group)) for k in ("parent","full")}
            result[kind]["change"]=delta(group,lambda r,k:r[kind][k]["echo"]>=.5)
        detected=result["playback"]["full"]["echo"]
        false=result["double"]["full"]["echo"]
        result["passed"]=bool(detected>=.8*len(group) and false<=.01*len(group)
                        and detected>=result["playback"]["parent"]["echo"]
                        and false<=result["double"]["parent"]["echo"]
                        and result["playback"]["full"]["stops"]<=result["playback"]["parent"]["stops"]
                        and not result["protected_drift"])
        return result
    return dict(all=counts(rows),moving=counts([r for r in rows if r["moving"]]),
                stationary=counts([r for r in rows if not r["moving"]]))


def summarize(write=False):
    token=verify()
    report=dict(lock=token,script=sha(__file__),live={},rooms={},inputs={})
    for name in SETS:
        stem="live-"+name
        if not (DEST/(stem+".done")).exists() and not write:
            continue
        rows=load(stem,token)
        report["inputs"][stem]=sha(DEST/(stem+".jsonl"))
        if name=="recorded":
            report["recorded"]=recorded(rows)
            print(name,[(t,s["parent"]["stops"],s["full"]["stops"],s["n"]) for t,s in report["recorded"].items()])
        else:
            r=report["live"][name]=episode_summary(rows)
            for mode in ("live","fixed"):
                cell=r[mode]["total"]
                print(name,mode,cell["take"],cell["ack"],*[tuple(cell[k][n] for n in
                      ("hit","false","early","wrong_time","pre")) for k in ("parent","full")],r["protected_drift"])
    groups=[]
    for i in (4,5,6,7):
        stem=f"room-{i}"
        if not (DEST/(stem+".done")).exists() and not write:
            continue
        rows=load(stem,token)
        report["inputs"][stem]=sha(DEST/(stem+".jsonl"))
        if i>4:
            groups.extend(rows)
        report["rooms"][str(i)]=room_summary(rows)
    if len(report["rooms"])==4:
        report["rooms"]["supplemental"]=room_summary(groups)
    for k,r in report["rooms"].items():
        q=r["all"]
        print("room",k,q["pairs"],*[tuple(q[t][sys]["echo"] for t in ("playback","double"))
                                   for sys in ("parent","full")],q["passed"])
    if write:
        with (DEST/"overlap.json").open("x") as f:
            json.dump(report,f,indent=2,allow_nan=False)
    return report


if __name__=="__main__":
    import sys
    summarize("--write" in sys.argv)
