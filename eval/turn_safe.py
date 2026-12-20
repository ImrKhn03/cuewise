"""Reject any early projection that newly cuts in on a training fold as well.

All seven data partitions here count as selection data. Report the results
of the original, less constrained selection separately in folds.json.
"""
import json
import numpy as np
import turn_credit as C
from turn_credit import M, V, sha

DEST = M.OUT/"constrained"


def main():
    w,specs = C.S.inputs()
    x,p,end,pause,groups = M.training()
    folds = M.F.P.folds(groups)
    passed = np.ones((4,len(C.RULES)),bool)
    benefit = np.zeros(passed.shape)
    oo = []
    for k in np.unique(folds):
        use = folds != k
        wk,configs = M.fit(x[use],end[use],pause[use])
        np.testing.assert_array_equal(specs, configs)
        d = V.Calls(x[~use,:,:-2],p[~use],pause[~use],np.zeros(sum(~use)),pause[~use],
                    end[~use].astype(int),groups[~use])
        oo.append((wk,d))
        for j in range(4):
            trial = C.trial(d,j,False,*C.matrix(wk,specs,j,C.RULES))
            bad,gain = C.gains(d,C.base(d,False),trial,False)
            passed[j] &= ~bad
            benefit[j] += gain
    folds_ok = (passed.sum(axis=1)-1).tolist()
    adaptive = V.checked()
    ideal = {name:C.nominal(name) for name in adaptive}
    for live,sets in [(True,adaptive),(False,ideal)]:
        for name,d in sets.items():
            for j in range(4):
                trial = C.trial(d,j,live,*C.matrix(w,specs,j,C.RULES))
                bad,_ = C.gains(d,C.base(d,live),trial,live)
                passed[j] &= ~bad
    # Rank only by out-of-fold time saved on the 360 training conversations.
    selected = [C.RULES[i] for i in np.argmax(np.where(passed,benefit,-np.inf),axis=1)]
    report = dict(source=sha(C.__file__),selector=sha(__file__),model=sha(M.OUT/"solve.npz"),
                  original=sha(V.R.B.SOURCE),selected=selected,trials=len(C.RULES)-1,
                  eligible=(passed.sum(axis=1)-1).tolist(), folds_ok=folds_ok)
    print(selected,report["eligible"],flush=True)
    for live,sets in [(True,adaptive),(False,ideal)]:
        sets = {**sets,"pooled":V.combine(sets)}
        results = {n:C.evaluate(d,live,w,specs,selected) for n,d in sets.items()}
        report["adaptive" if live else "nominal"] = results
        print(results["pooled"],flush=True)
    report["training_folds"] = [C.evaluate(d,False,wk,specs,selected) for wk,d in oo]
    DEST.mkdir(exist_ok=True)
    with (DEST/"credit.json").open("x") as f:
        json.dump(report,f,indent=2)


if __name__ == "__main__":
    main()
