"""Closed-form error-focused repair of both live deadlines in the 13-output Full graph."""
from dataclasses import replace
import json

import numpy as np
import onnx

from . import digit_export as X, paired_build as B, wide_deadlines as D
from .integrity import sha

OUT = B.OUT.parent/"protected-repair"
MODEL = OUT/"cuewise-full.onnx"
PARENT = "48807deaa6ce67abe40e0c3c3cd358ede4d0819a90b1ff0531ef886a44d142ed"
I = D.I


def bank(train, w, j):
    x, y, aligned, eligible, source = D.examples(train, w, j)
    base = w[:, j].astype("d")
    sign = 2*y.astype("d")-1
    margin = sign*(x@base[:-1]+base[-1])
    directions, recipes = [], []
    # Balance sources and classes after accounting for the probability
    # that the other deadline has already stopped this speech segment.
    for temp, penalty, focus in ((.35, .35, None), (.9, 1., None), (.35, 2., None),
                                 *[(.5,1.,k) for k in range(3)]):
        error = 1/(1+np.exp(np.clip(margin/temp,-40.,40.)))
        mass = np.where(eligible,1.,.1)*np.where(aligned,1.,penalty)*(.08+error)
        strata = source*2+y
        mass /= np.bincount(strata, weights=mass)[strata]
        if focus is not None:
            mass *= np.where(source==focus, 1., .05)
        mass /= mass.sum()
        targets = np.column_stack([sign*error, y*error, -(~y).astype(float)*error])
        for blocks in ((), (0,), (1,), (2,), (3,), (4,), (5,), (0,1), (1,4), (3,5)):
            ids = np.concatenate([np.arange(I.N), *[
                I.N+I.T.WIDTH*k+np.arange(I.T.WIDTH) for k in blocks]])
            a = x[:,ids].astype("d")
            center = mass@a
            inv = 1/np.maximum(.025,np.sqrt(mass@(a-center)**2))
            z = (a-center)*inv
            cov = (z.T*mass)@z
            rhs = z.T@(mass[:,None]*targets)
            for ridge in (.03,.5,8.):
                coef = np.linalg.solve(cov+ridge*np.eye(len(ids)),rhs)*inv[:,None]
                delta = np.zeros((len(base),3))
                delta[ids] = coef
                # Specify the offset separately from the direction.
                delta[-1] = -center@coef
                directions.extend(delta.T)
                recipes.extend(dict(temp=temp, penalty=penalty, focus=focus, blocks=blocks,
                                    ridge=ridge, target=t) for t in ("both","miss","false"))
    matrix = np.column_stack(directions)
    columns, settings = [base[:,None]], [dict(parent=True)]
    for scale in (.08,.2,.45,1.):
        for bias in (0.,-.015,.015,-.04,.04,-.09,.09):
            v = base[:,None]+scale*matrix
            v[-1] += bias
            columns.append(v)
            settings.extend(dict(s,scale=scale,bias=bias) for s in recipes)
    return np.column_stack(columns).astype("f"),settings


def protect(d, a, b):
    """Preserve each timely device stop and every previously quiet acknowledgment."""
    z = np.minimum(a[:,0],b[:,0])
    good = np.r_[d.y & d.aligned,False][z]
    quiet = z==len(d.y)
    def subset(mask):
        return D.pair_counts(d, np.where(mask[:,None],a,len(d.y)),
                             np.where(mask[:,None],b,len(d.y)))
    kept = subset(good)[0]
    new = subset(quiet)
    return (kept==good.sum()) & (new[1]==0) & (new[2]==0)


def shortlist(groups, tables, j, width=360):
    ids = D.unique([t[j] for t in tables.values()])
    cost, reward = np.zeros((2,len(ids)))
    for key,d in groups.items():
        a,b = [v[:,ids if i==j else [0]] for i,v in enumerate(tables[key])]
        z = np.minimum(a,b)
        c = D.metrics(d,z,a<b)
        h,f,m,p,e,q = c-c[:,0,None]
        cost += np.maximum((c-c[:,0,None])*np.array([-1,1,1,1,-1,1])[:,None],0).sum(0)
        reward += (h-1.6*f-1.25*m-.45*p+.15*e-.15*q)*(3 if key=="device" else 1)
        if key=="device":
            hit = np.r_[d.y & d.aligned,False][z]
            bad = np.r_[~(d.y & d.aligned),False][z]
            cost += 4*((hit<hit[:,0,None])|(bad>bad[:,0,None])).sum(0)
            gain = h-f-m
    ranks = (reward-10*cost, gain*6-cost, reward-2*cost)
    return np.unique(np.r_[0,np.concatenate([ids[np.argsort(-r,kind="stable")[:width]] for r in ranks])])


def choose(groups, tables, selected):
    shape = tuple(map(len,selected))
    ok = np.ones(shape,bool)
    score = np.zeros(shape)
    for key,d in groups.items():
        a,b = [v[:,s] for v,s in zip(tables[key],selected,strict=True)]
        c = D.pair_counts(d,a,b)
        h,f,m,p,e,q = c-c[:,0,0,None,None]
        ok &= (h>=0)&(f<=0)&(m<=0)&(p<=0)
        ok &= (e>=0)&(q<=0)
        if key=="device":
            ok &= protect(d,a,b) & ((h>0)|(f<0)|(m<0))
        score += (h-1.6*f-1.25*m-.45*p+.15*e-.15*q)*(
            3. if key=="device" else .25 if key.startswith("held:") else 1.)
    if not ok.any():
        raise ValueError("no protected device gain")
    best = np.unravel_index(np.where(ok,score,-np.inf).argmax(),shape)
    return [s[i] for s,i in zip(selected,best)],int(ok.sum())


def assemble(old,new):
    if sha(X.MODEL)!=PARENT or not np.isfinite(new).all():
        raise ValueError("wrong parent or invalid projection")
    model = onnx.load(X.MODEL)
    B.project(B.B.branch(model.graph,"overlap.select"),old,new)
    meta = {p.key:p.value for p in model.metadata_props}
    meta["cuewise.experimental"] = "full-v0.9.8-live-repair"
    onnx.helper.set_model_props(model,meta)
    onnx.checker.check_model(model,full_check=True)
    return model


def inputs():
    _,w,echo = B.weights()
    train,valid,_ = I.data("live",echo)
    groups = {**{"held:"+k:I.subset(v,v.holdout,True) for k,v in train.items()}, **valid}
    return train,{k:replace(v,x=v.x[:,:I.T.LENGTH].copy()) for k,v in groups.items()},w


def run():
    train,groups,w = inputs()
    banks = [bank(train,w,j) for j in (0,1)]
    tables = {k:[D.first(d,v,j) for j,(v,_) in enumerate(banks)] for k,d in groups.items()}
    selected = [shortlist(groups,tables,j) for j in (0,1)]
    print("shortlist",list(map(len,selected)),flush=True)
    picks,eligible = choose(groups,tables,selected)
    new = np.column_stack([v[:,i] for i,(v,_) in zip(picks,banks)])
    counts = {}
    for key,d in groups.items():
        a,b = [v[:,[0,i]] for v,i in zip(tables[key],picks)]
        got = D.metrics(d,np.minimum(a,b),a<b)
        for j,weights in enumerate((w,new)):
            np.testing.assert_array_equal(D.M.counts(d,weights),got[:,j])
        counts[key] = dict(before=got[:,0].tolist(),after=got[:,1].tolist())
    print(counts,flush=True)
    m = assemble(w,new)
    OUT.mkdir(parents=True,exist_ok=True)
    B.B.publish(MODEL,m.SerializeToString())
    record = dict(graph=sha(MODEL),parent=PARENT,code=sha(__file__),plan=sha(I.PLAN),
                  deadlines=sha(D.__file__),weights=sha(D.OUT),echo=sha(B.P.OUT),
                  eligible=eligible,counts=counts,changed=int((w!=new).sum()),
                  settings=[s[i] for i,(_,s) in zip(picks,banks)])
    B.B.publish(OUT/"build.json",json.dumps(record,indent=2).encode())
    print(record["settings"],record["changed"],record["graph"])


if __name__=="__main__":
    run()
