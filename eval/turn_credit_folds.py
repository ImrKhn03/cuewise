"""Stress-test the selected edit by fitting it again without each training fold.

This is an out-of-fold diagnostic on encoder training data. It cannot certify
a new speaker or application. No threshold selection here.
"""
import json
import numpy as np
import turn_credit as C
from turn_credit import M, V, sha


def main():
    source = M.OUT/"credit.json"
    selected = json.loads(source.read_text())["selected"]
    x,p,end,pause,groups = M.training()
    fold = M.F.P.folds(groups)
    old = M.F.deadlines(p,np.zeros_like(p),[M.F.BASE])[:,0]
    after = old.copy()
    for k in np.unique(fold):
        use = fold != k
        w,specs = M.fit(x[use],end[use],pause[use])
        rows = np.flatnonzero(~use)
        d = V.Calls(x[rows,:,:-2],p[rows],pause[rows],np.zeros(len(rows)),pause[rows],
                    end[rows].astype(int),groups[rows])
        for j,r in enumerate(selected):
            t = C.trial(d,j,False,*C.matrix(w,specs,j,[r]))[:,0]
            after[rows] = np.minimum(after[rows],t)
    result = dict(source=sha(source),code=sha(__file__),sets={})
    for name in [*M.F.P.TRAIN,"pooled"]:
        mask = np.char.startswith(groups,"train-"+name+"/") if name!="pooled" else np.ones(len(end),bool)
        d = M.F.Replay(pause[mask]/1000,end[mask],p[mask],groups[mask])
        before = M.F.T.measurement(d,old[mask])
        edited = M.F.T.measurement(d,after[mask])
        result["sets"][name] = dict(before=before,after=edited,paired=M.F.paired(d,after[mask],old[mask]))
        print(name, before,edited,flush=True)
    with (M.OUT/"folds.json").open("x") as f:
        json.dump(result,f,indent=2)


if __name__ == "__main__":
    main()
