"""Transfer a 14-language donor to Cuewise's pooled frame statistics.

Only paired development speech is used. Fit an affine transformation of the
hidden space by ridge regression, multiply by the actual dequantized final
matrix and discard the donor network. Evaluate the transfer on excluded voices
before deciding whether to use the resulting columns in the 48-way graph.
"""
import argparse
import json

import numpy as np

from model import regional as R, regional_fit as F
from model.integrity import sha
from regional_sources import PHONE
from wide_cache import DEST, PROVIDED
from wide_sources import PLAN, PINS

FILE=DEST/"indic-teacher.npz"
HOST=R.FOLDER/"indic.npz"
CODES=list(R.CODES)
ORDER=np.array([CODES.index(k) for k in PHONE])


def evidence():
    meta=json.loads(FILE.with_suffix(".json").read_text())
    if (meta["file"]!=sha(FILE) or meta["graph"]!=PINS["indic"][-1]
            or meta["host"]!=sha(HOST) or meta["code"]!=sha("eval/wide_cache.py")
            or meta["plan"]!=sha(PLAN)):
        raise ValueError("changed donor evidence")
    with np.load(FILE,allow_pickle=False) as f:
        pools,weight,bias,ids,logits=map(f.__getitem__,("pools","weight","bias","ids","logits"))
    with np.load(HOST,allow_pickle=False) as f:
        val=f["group"]=="dev"
        y=f["y"]
        if set(f["voice"][val]) & set(f["voice"][~val]):
            raise ValueError("development speakers in fit")
        x=np.concatenate([f[f"x{i}"] for i in F.FEATURES],axis=1).astype("f")
    if (len(y)!=len(pools) or not np.array_equal(ids,[CODES.index(k) for k in PROVIDED])
            or set(y)!=set(ORDER) or np.any(~np.isfinite(logits))):
        raise ValueError("wrong paired activations")
    return x,pools,weight,bias,ids,logits,y,val


def align(x,pools,weight,bias,reg):
    """Dual solve for dense paired features. No donor classification labels are needed."""
    if (not np.isfinite(reg) or reg<=0 or x.ndim!=2 or len(pools)!=len(x) or
            weight.shape!=(pools.shape[1],len(bias)) or not len(x)):
        raise ValueError("invalid alignment")
    x=x.astype("d")
    pools=pools.astype("d")
    m=x.mean(0)
    s=x.std(0).clip(min=.005)
    z=(x-m)/s
    v=pools.mean(0)
    k=z@z.T
    k.flat[::len(k)+1]+=len(k)*reg
    transport=(z.T@np.linalg.solve(k,pools-v))/s[:,None]
    # Compose the donor's linear head with the hidden-space alignment, including both intercepts.
    a=transport@weight
    b=(v-m@transport)@weight+bias
    return a.astype("f"),b.astype("f")


def phone_columns(a,b,ids):
    order=[ids.tolist().index(k) for k in ORDER]
    a=a[:,order]
    b=b[order]
    return a-a.mean(1,keepdims=True),b-b.mean()


def transferred(reg,refit=False):
    x,p,w,b,ids,_,_,val=evidence()
    mask=~val if not refit else np.ones(len(x),bool)
    a,d=align(x[mask],p[mask],w,b,reg)
    return phone_columns(a,d,ids)


def assess():
    x,p,w,b,ids,logits,y,val=evidence()
    labels=np.array([ORDER.tolist().index(i) for i in y])
    wh,bh=phone_columns(w,b,ids)
    def report(z):
        q=z[val]
        correct=q.argmax(1)==labels[val]
        return dict(total=int(len(q)),correct=int(correct.sum()),
                    spread=round(float(np.mean(q.std(axis=1))),4),
                    by_language={code:[int(correct[labels[val]==i].sum()),int((labels[val]==i).sum())]
                                 for i,code in enumerate(PHONE)})
    results={"donor14":int((ids[logits[val].argmax(1)]==y[val]).sum()),
             "donor11":report(p@wh+bh),"aligned":{}}
    for reg in (.025,.1,.5,2.,8.,32.,128.):
        a,d=align(x[~val],p[~val],w,b,reg)
        head_a,head_b=phone_columns(a,d,ids)
        report_aligned=report(x@head_a+head_b)
        results["aligned"][reg]=report_aligned
        print(reg,report_aligned["correct"],report_aligned["spread"],flush=True)
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--record",action="store_true")
    args=p.parse_args()
    result=assess()
    print("donor on development voices",result["donor14"],result["donor11"]["correct"])
    if args.record:
        with (DEST/"alignment.json").open("x") as f:
            json.dump(dict(result=result,code=sha(__file__),source=sha(FILE)),f,indent=2)
