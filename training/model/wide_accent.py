"""Transfer 24 domain columns while preserving the original 82 language columns."""
from itertools import product
import json
import numpy as np

from . import wide_guard as G
from .integrity import sha

L, W, B = G.L, G.L.W, G.A.B
OUT = L.OUT / "accent.npz"


def fit(batch):
    codes,target,order = W.partition(batch)
    d = batch.data
    mass = W.mass(batch,(.3,.18,.12,.4),.75)
    if mass[d.valid].any():
        raise ValueError("unexpected development weight")
    stats = W.F.moments(d.x,target,mass,len(codes))
    n = int(sum(codes//48 < 3))
    if not np.array_equal(order[:, :3], G.S.shipped()["order"]):
        raise ValueError("readout order")
    style = np.eye(4)[codes//48]
    gates = {}
    sources = {}
    for reg in (.0005,.02,.35):
        projections = W.projections(stats,reg,("ridge","lda","centroid"))
        # Ridge is linear in the targets. Sum the columns for style 3 to
        # obtain its indicator in the same feature coordinates.
        ga,gb = (v @ style[:,3] for v in projections["ridge"])
        gates[str(reg)] = (ga,gb)
        for method,(a,b) in projections.items():
            for mix in ((0.,.3) if method=="ridge" else (0.,)):
                transfer = W.shared(codes,mix,(1.,1.,1.,1.))[:,n:]
                aa,bb = a@transfer,b@transfer
                # An affine term common to every language cancels within
                # this block. Center it before calibrating against other blocks.
                aa -= aa.mean(1,keepdims=True)
                bb -= bb.mean()
                m,cov,_,scale,_ = stats
                sa = aa*scale[:,None]
                spread = np.sqrt(np.mean((sa*(cov@sa)).sum(0)+(m@aa+bb)**2))
                sources[f"{reg}/{method}/{mix}"] = (aa/spread,bb/spread)
    a,b = G.A.style(batch)
    gates["style"] = (a[:,3],b[3])
    for name in ("spoken-a","calls-a"):
        v,_ = B.read(name,batch,codes)
        sources[name] = (v["A"][:,n:],v["b"][n:])
    return codes[n:]%48, order, gates, sources


def screen(d, labels, parents, old, gates, sources):
    common = np.isin(d.kind,("common","aug"))
    predicted = [L.logits(d,v) for v in parents]
    limits = [v.max(1) for v in predicted]
    correct = [v.argmax(1)==d.y for v in predicted]
    previous = L.logits(d,old).argmax(1)==d.y
    masks = W.masks(d)
    groups = [v for k,v in masks.items() if k.startswith(("common","aug"))]
    # Protect even the smaller regional slices, and also track individual labels.
    groups += [common & (d.y==i) for i in labels]
    check = np.stack(groups).astype("f")
    ref = check @ previous.astype("f")
    candidates = []
    floor = np.inf
    channels = {k:d.x@a+b for k,(a,b) in gates.items()}
    start = old["A"].shape[1]-len(labels)
    pa,pb = old["A"][:,start:],old["b"][start:]
    anchor = d.x@pa+pb
    # Keep most of the previously verified readout. The same blend applies
    # to every language, including low-resource languages.
    for (key,(a,b)),mix in product(sources.items(),(.1,.25,.5)):
        scores = d.x@a+b
        scale = 1. if key.endswith("-a") else 1.5
        scores = (1.-mix)*anchor+mix*scale*scores
        win = labels[scores.argmax(1)]==d.y
        top = scores.max(1)
        for g,strength in product(gates,(0.,6.,12.,20.,32.,48.)):
            v = top + channels[g]*strength*mix
            for cut in (.45,.55,.65,.75,.85,.95,1.05,1.15):
                z = v - strength*cut*mix
                if any(np.any((z > limit-.015) & ~common & right & ~win)
                       for limit,right in zip(limits,correct)):
                    continue
                final = np.where(z>limits[-1],win,correct[-1])
                if final.sum() <= previous.sum():
                    continue
                counts = check @ final.astype("f")
                floor = min(floor,float(np.maximum(ref-counts,0).sum()))
                if (counts < ref).any():
                    continue
                first = np.where(z>limits[0],win,correct[0])
                gain = int((first & common).sum())
                candidates.append((gain,-strength,key,g,scale,cut,mix))
    if not candidates:
        raise ValueError(f"no projection preserved protected labels, deficit {floor}")
    _,neg,key,g,scale,cut,mix = max(candidates)
    aa,bb = sources[key]
    a,b = gates[g]
    print("eligible",len(candidates),max(candidates),flush=True)
    return ((1.-mix)*pa+mix*(aa*scale-neg*a[:,None]),(1.-mix)*pb+mix*(bb*scale-neg*(b-cut)),
            dict(source=key,gate=g,scale=scale,strength=-neg,cut=cut,mix=mix))


def run():
    batch = W.assemble(True,True,("natural","short"))
    guard = json.loads(G.PATH.with_suffix(".json").read_text())
    if sha(G.PATH)!=guard["weights"] or sha(G.__file__)!=guard["code"]:
        raise ValueError("unknown guarded weights")
    with np.load(G.PATH) as f:
        old = dict(f)
    parents = [B.anchor(batch),G.S.shipped()]
    labels,order,gates,sources = fit(batch)
    d = batch.data.select(batch.data.valid)
    a,b,settings = screen(d,labels,parents,old,gates,sources)
    def merge(v):
        return dict(A=np.column_stack([v["A"],a]).astype("f"), b=np.r_[v["b"],b].astype("f"),
                    order=order.astype("int64"), prior=np.float32(0.))
    final = merge(parents[-1])
    common = np.isin(d.kind,("common","aug"))
    report = dict(settings=settings,code=sha(__file__),parent=sha(G.PATH),plan=sha(W.PLAN),
                  inputs=batch.inputs,labels=list(L.CODES),checks={})
    for name,parent,ref in (("anchor",parents[0],parents[0]),("shipped",parents[1],parents[1]),
                            ("guarded",parents[1],old)):
        u,v = L.logits(d,ref),L.logits(d,merge(parent))
        lost = (u.argmax(1)==d.y) & (v.argmax(1)!=d.y)
        if np.any(lost & ~common):
            raise ValueError("lost protected prediction")
        r,s = W.evaluate(d,u), W.evaluate(d,v)
        if name=="guarded":
            for label in labels:
                ix = common & (d.y==label)
                if (v[ix].argmax(1)==label).sum() < (u[ix].argmax(1)==label).sum():
                    raise ValueError("language loss")
            if any(s[k][0]<r[k][0] for k in r):
                raise ValueError("cohort loss")
        report["checks"][name] = dict(before=r, after=s, lost=int(lost.sum()),
                                     protected_lost=int((lost & ~common).sum()))
        print(name,{k:(r[k][0],s[k][0]) for k in r if r[k]!=s[k]}, int(lost.sum()),flush=True)
    report["by_language"] = L.label_report(d,L.logits(d,final))
    with OUT.open("xb") as f:
        np.savez_compressed(f,**final)
    report["weights"] = sha(OUT)
    with OUT.with_suffix(".json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)


if __name__=="__main__":
    run()
