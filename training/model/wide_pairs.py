"""Closed-form echo repair with an explicit contrast between paired recordings."""
import json
from itertools import product
import numpy as np

from . import wide_margin as M
from .integrity import sha

P = M.E
V, E = P.V, P.E
OUT = V.OUTPUT / "paired.npz"
DEVICES = tuple("device"+str(i) for i in V.NAMES)


def folded(groups, skip, recipe):
    original,_ = P.S.read()
    stats = P.residual(groups, skip, original, recipe["fit"])
    return P.combine(original,V.solve(stats,**recipe["solve"]),recipe["alpha"])


def design(groups, skip, parent, mass, dimensions):
    _,y,w,_,_ = V.capture(groups,skip,mass,.5,1.5)
    names = ["train","field", *("device"+str(i) for i in V.NAMES if i not in skip)]
    x = np.vstack([E.signals(groups[k])[groups[k].active] for k in names])
    z = np.clip((x-parent["center"])*parent["inverse"],-3.,3.).astype("d")
    current = np.concatenate([E.projection(groups[k],parent)[groups[k].active] for k in names])
    score = current + .015*x[:,-1]
    _,axes = np.linalg.eigh((z.T*w) @ z)
    axes = axes[:,::-1][:,:dimensions]
    i,j = np.triu_indices(dimensions)
    q = z@axes
    features = np.column_stack([z,abs(z),q[:,i]*q[:,j]*np.sqrt(np.where(i==j,1.,2.)/z.shape[1])])
    ix = np.arange(int(groups["train"].active.sum()),len(y),2)
    if not y[ix].all() or y[ix+1].any():
        raise ValueError("expected paired recordings")
    return features, y, w, score, axes, ix


def contrast(design, parent, weight, neg, margin):
    x,y,w,score,axes,ix = design
    target = np.where(y,np.maximum(.71+margin-score,0.),np.minimum(.71-margin-score,0.))
    h = w*np.where(y,1.,neg)
    h /= h.sum()
    center = h@x
    z = x-center
    cov = (z.T*h)@z
    rhs = z.T@(h*target)
    # A physical pair shares playback and device. Subtract the two vectors
    # and correct the pair's separation without changing the shared bias.
    diff = x[ix]-x[ix+1]
    gap = score[ix]-score[ix+1]
    pw = weight*w[ix]/w[ix].sum()
    cov += (diff.T*pw)@diff
    rhs += diff.T@(pw*np.clip(2*margin-gap,0.,.8))
    return cov,rhs,parent["center"],parent["inverse"],center,float(h@target),axes


def select(groups, original, by_fold, raw):
    ts = np.arange(1350,1471)/2000.
    rows = []
    for amount,blend in product((.03,.075,.15,.25,.4,.8),(.013,.014,.015,.016,.017)):
        table = {k:by_fold[k]+amount*raw[k] for k in V.CHECK}
        counts = V.summarize(groups,table,blend,ts)
        valid = np.ones(len(ts),bool)
        gain = np.zeros_like(ts)
        worst = np.ones_like(ts)
        for k,a in counts.items():
            old = np.asarray(original[k])[:,None]
            valid &= (a[0]>=old[0]) & (a[1:]<=old[1:]).all(0)
            gain += a[0]-old[0]-5*(a[1]-old[1])
            if k in DEVICES:
                worst = np.minimum(worst, a[0]/groups[k].y.sum())
        # Require a strict device benefit, with an unchanged false-positive
        # ceiling. Prefer settings that tolerate small numerical differences.
        valid &= sum(counts[k][0]-original[k][0] for k in DEVICES)>0
        rank = gain + 600*worst + .1*np.convolve(valid.astype(float),np.ones(5),"same")
        if not valid.any():
            continue
        i = int(np.argmax(np.where(valid,rank,-np.inf)))
        cfg = dict(blend=blend,cut=float(ts[i]),slope=12.,low=0.,high=1.)
        rows.append(dict(amount=amount,settings=cfg,score=float(rank[i]),gain=int(gain[i]),worst=float(worst[i]),
                         counts={k:a[:,i].tolist() for k,a in counts.items()}))
    return max(rows,key=lambda r:r["score"],default=None)


def run():
    groups = V.batch()
    recipe = json.loads(M.ECHO.read_text())["choices"][0]
    folds = {skip:folded(groups,skip,recipe) for skip in (*V.FOLDS,())}
    keys = {skip:(["device"+str(i) for i in skip] if skip else P.C.SET) for skip in folds}
    base = {k:E.projection(groups[k],p) for skip,p in folds.items() for k in keys[skip]}
    for skip,parent in folds.items():
        for k in keys[skip]:
            if E.count(groups[k],P.C.predict(groups[k],parent,**recipe["settings"])>=.5)!=recipe["counts"][k]:
                raise ValueError("unreproducible echo baseline")
    winners = []
    for mass,dim in product((.8,3.),(8,24)):
        data = {s:design(groups,s,p,mass,dim) for s,p in folds.items()}
        for weight,neg,margin in product((.1,1.),(1.,3.),(.15,.32)):
            stats = {s:contrast(d,folds[s],weight,neg,margin) for s,d in data.items()}
            for shrink,cross in ((.002,.5),(.02,3.),(.2,1.)):
                deltas = {s:V.solve(v,shrink,cross) for s,v in stats.items()}
                raw = {k:E.projection(groups[k],v) for s,v in deltas.items() for k in keys[s]}
                choice = select(groups,recipe["counts"],base,raw)
                if choice is None or choice["gain"] <= 0:
                    continue
                new = {s:P.combine(p,deltas[s],choice["amount"]) for s,p in folds.items()}
                for s,p in new.items():
                    for k in keys[s]:
                        if E.count(groups[k],P.C.predict(groups[k],p,**choice["settings"])>=.5)!=choice["counts"][k]:
                            raise ValueError("rounding changed the decision")
                choice["fit"] = dict(mass=mass,dim=dim,weight=weight,neg=neg,margin=margin,shrink=shrink,cross=cross)
                winners.append((choice,new[()]))
        print(mass,dim,len(winners),max([r["gain"] for r,_ in winners],default=0),flush=True)
    if winners:
        best,params = max(winners,key=lambda pair:pair[0]["score"])
        print(best)
        report = dict(code=sha(__file__),parent=sha(M.ECHO),plan=sha(V.PLAN),before=recipe["counts"],**best)
        with OUT.open("xb") as f:
            np.savez_compressed(f,**params)
        report["weights"] = sha(OUT)
        with OUT.with_suffix(".json").open("x") as f:
            json.dump(report,f,indent=2,allow_nan=False)


if __name__=="__main__":
    run()
