"""Report the registered language comparisons and separate endpoint decisions per language."""
import json
from collections import Counter
import numpy as np

from live_lock import verify, DEST
from live_replay import load
from live_summary import interval, changes
from regional_check import OUT, ROWS, LISTS, CODES
from regional_sources import INDIA, EUROPE
from model.integrity import sha
from model.intent_transport import roc


def classification(rows):
    phone="indic" in rows[0]
    names=("smart","general","indic") if phone else ("smart","general")
    y=np.array([r["y"] for r in rows],bool)
    groups=np.array([r["voice" if phone else "record"] for r in rows])
    out=dict(n=len(rows),groups=len(set(groups)),positive=int(sum(y)),negative=int(sum(~y)))
    binary={}
    for k in names:
        values=np.array([r[k] for r in rows])
        hit=values>=.5
        binary[k]=hit
        auc=roc(y,values)[0]
        score=out[k]=dict(hit=int(hit[y].sum()),false=int(hit[~y].sum()),
                          correct=int(sum(y==hit)),auc=round(float(auc),5) if np.isfinite(auc) else None)
        if k!="smart":
            send=np.array([r[k+"_action"]=="end_turn" for r in rows])
            score["action_at_200"]=dict(hit=int(send[y].sum()),false=int(send[~y].sum()))
    out["change_vs_smart"]={}
    for k in names[1:]:
        diff=binary[k].astype(int)-binary["smart"].astype(int)
        out["change_vs_smart"][k]=dict(hit_pp_95=interval(groups[y],diff[y]),
                                        false_pp_95=interval(groups[~y],diff[~y]))
    if phone:
        diff=binary["indic"].astype(int)-binary["general"].astype(int)
        out["indic_vs_general"]=dict(hit_pp_95=interval(groups[y],diff[y]),false_pp_95=interval(groups[~y],diff[~y]))
    return out


def groupby(rows):
    return {**{lang:classification([r for r in rows if r["lang"]==lang]) for lang in sorted({r["lang"] for r in rows})},
            "total":classification(rows)}


def geographic(summary):
    regions={"English":["eng"],"South Asian":INDIA,"European":EUROPE}
    out={}
    for suffix in ("long","medium"):
        combined={k:v for n in ("regional-check","fleurs-check")
                  for k,v in summary[n+"/"+suffix].items() if k!="total"}
        out[suffix]={g:{k:sum(combined[c][k] for c in codes) for k in ("n","new","old")} for g,codes in regions.items()}
    return out


def ranks():
    with np.load(ROWS,allow_pickle=False) as f:
        scores=f["scores"]
        y=f["y"]
        groups=f["group"]
        kinds=f["kind"]
    result={}
    for group,kind in sorted(set(zip(groups,kinds))):
        ix=(groups==group)&(kinds==kind)
        x=scores[ix]
        truth=y[ix]
        order=np.argsort(-x,axis=1,kind="stable")
        top=x.max(1)
        acc=(order[:,0]==truth).astype(float)
        edges=np.linspace(0.,1.,11)
        ece=0.
        bins=[]
        for j,(a,b) in enumerate(zip(edges,edges[1:])):
            selected=(top>=a)&((top<b)|(j==9))
            if not selected.any():
                continue
            ece+=selected.mean()*abs(float(top[selected].mean()-acc[selected].mean()))
            bins.append(dict(min=round(float(a),2),n=int(sum(selected)),correct=int(sum(acc[selected])),
                             mean=round(float(top[selected].mean()),4)))
        result[group+"/"+kind]=dict(n=len(x),top1=int(sum(acc)),top3=int(sum(np.any(order[:,:3]==truth[:,None],axis=1))),
            mean_confidence=round(float(top.mean()),5),ece=round(float(ece),5),bins=bins)
    return result


def summarize(lock):
    check=json.loads(OUT.read_text())
    prot=json.loads((DEST/"readback-protocol.json").read_text())
    if prot["reference"]!=sha(ROWS) or prot["staged"]!=sha(OUT) or prot["lock"]!=lock:
        raise ValueError("unlinked reference")
    read=load("readback",lock)
    phone=[r for r in read if r["kind"]=="phone"]
    pause=load("read-pauses",lock)
    assert len(phone)==check["clips"]["indic-check/phone"] and len(read)==check["scored"]
    coverage=dict(n=len(read),language_equal=sum(r["language_parity"] for r in read),
        winner_equal=sum(r["top_same"] for r in read),max_error=max(r["language_error"] for r in read),
        protected_checked=sum("drift" in r for r in read),protected_drift=changes([dict(differences=r["drift"])
            for r in read if "drift" in r]))
    fields=("passed","scored","other_outputs_identical","conditions","summary","shortlists","lists","manifests")
    return dict(lock=lock,script=sha(__file__),verification=coverage,staged={k:check[k] for k in fields},
        regional=geographic(check["summary"]),confidence=ranks(),phone=groupby(phone),pauses=groupby(pause),
        evidence=prot,inputs={k:sha(DEST/(k+".jsonl")) for k in ("readback","read-pauses")})


if __name__=="__main__":
    result=summarize(verify())
    print(result["verification"])
    for name in ("phone","pauses"):
        print(name,result[name]["total"])
    with (DEST/"language-turns.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
