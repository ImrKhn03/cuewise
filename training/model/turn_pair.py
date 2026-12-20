"""Closed-form turn readout using the change between two pause reads.

A second read already exists at 480/500 ms. Reuse the first read's state
within that pause. No new inference, continuation probability or lookahead.
"""
import json
import numpy as np
from . import turn_value as M
from .integrity import sha

OUT = M.OUT.parent/"pair"
REG = (.1,1.,10.)
COST = (0.,.5,1.,2.,4.)


def features(first, second):
    # First 448 columns are the shared attention and finish states.
    # Last two are finish probability and bounded log odds.
    delta = second[...,:448] - first[...,:448]
    return np.concatenate((second[...,:448],delta,np.abs(delta),
                           first[...,448:],second[...,448:]),axis=-1)


def targets(end,pause,due):
    """Positive for a real ending. Negative for a cut avoidable by 800 ms."""
    return np.column_stack([end.astype(float),
                            ((~end)&(pause>due)&(pause<=800)).astype(float),
                            ((~end)&(pause<=due)).astype(float)])


def deadline(p):
    return np.ceil(1000*(M.F.logit(.81)-M.F.logit(p.astype(float)))/3.)


def solve(x,y,reg):
    # Use the same affine feature transform for all outputs.
    (z,), (mean,scale) = M.F.P.standardize(x)
    z = np.column_stack([z,np.ones(len(z))])
    diag = np.full(z.shape[1],reg*len(z))
    diag[-5:-1] *= .01
    diag[-1] = 0.
    w = np.linalg.solve(z.T@z+np.diag(diag), z.T@y)
    return np.vstack([w[:-1]/scale[:,None],w[-1]-(mean/scale)@w[:-1]])


def fit(x,y):
    return np.stack([solve(x,y,r) for r in REG],axis=-1)


def predict(x,w):
    return (x @ w[:-1].reshape(len(w)-1,-1)).reshape(len(x),*w.shape[1:])+w[-1]


def main():
    x,p,end,pause,session = M.training()
    at = M.F.deadlines(p,np.zeros_like(p),[M.F.BASE])[:,0]
    due = deadline(p)
    # Select by predictions available at the first and second read only.
    eligible = (due[:,0]>500)&(due[:,1]<=800)&(pause>500)
    i = np.flatnonzero(eligible)
    if not np.array_equal(at[i],np.maximum(500,due[i,1])):
        raise ValueError("pending interval mismatch")
    a = features(x[i,0],x[i,1])
    target = targets(end[i],pause[i],at[i])
    folds = M.F.P.folds(session[i])
    held = np.full((len(i),3,len(REG)),np.nan)
    for k in np.unique(folds):
        train = folds!=k
        held[~train] = predict(a[~train],fit(a[train],target[train]))
    if not np.isfinite(held).all():
        raise ValueError("incomplete folds")
    w = fit(a,target)
    OUT.mkdir(exist_ok=True)
    path = OUT/"paired.npz"
    with path.open("xb") as f:
        np.savez(f,w=w,held=held,ids=i,at=at,pause=pause,session=session,end=end)
    info = dict(code=sha(__file__),parent=sha(M.F.P.PARENT),reader=sha(M.__file__),
                sha=sha(path),eligible=len(i),sessions=len(np.unique(session[i])),
                target_counts=target.sum(axis=0).tolist())
    path.with_suffix(".json").write_text(json.dumps(info,indent=2))
    print(info)


if __name__=="__main__":
    main()
