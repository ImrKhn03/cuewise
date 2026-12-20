"""Find a strictly earlier-only weight edit. Both nominal and adaptive clocks
must preserve every decision on unfinished pauses and every unlabelled event
that formerly received no reply. No change to the inference schedule.
"""
import json
from itertools import product
import numpy as np
import turn_value_screen as S
from turn_value_screen import M, V, sha

RULES = [None]+list(product((.1,1.), (400,600,800,1000,1250,1500,2000,3000),
                            (.5,1.,2.), (0.,.1,.2), (64,128,224)))


def nominal(name):
    rows = M.F.P.select(M.F.A.ROOT/"manifests"/name/"val.jsonl")
    d,i,j,x = M.F.extract("val-"+name,rows)
    state = np.full((*d.scores.shape,x.shape[1]),np.nan)
    state[i,j] = x
    return V.Calls(state,d.scores,d.pause*1000,np.zeros(len(rows)),d.pause*1000,
                   d.end.astype(int),d.session)


def base(d, live):
    if live:
        return V.current(d)
    return M.F.deadlines(d.finish,np.zeros_like(d.finish),[M.F.BASE])[:,0].astype(int)


def active(d,j,live):
    ticks = V.TIMES if live else M.CLOCK
    until = (480,800,1200,1500) if live else (500,800,1200,1500)
    ms = ticks[j]
    # The original deadline was assigned by this read and fires before
    # the next read. No later score is used to choose a new deadline.
    current = np.full(len(d.label),1500.)
    for i in range(j+1):
        p = d.finish[:,i].astype(float)
        due = np.ceil((V.logit(.81)-V.logit(p))*1000/3)
        seen = np.isfinite(p) & (current>(until[i-1] if i else 0))
        current = np.where(seen,np.clip(due,ticks[i],1500),current)
    return seen & (current>ms) & (current<=until[j]), current


def matrix(w, specs, j, rules):
    result = np.zeros((w.shape[1],len(rules)))
    radius = np.zeros(len(rules))
    for i,r in enumerate(rules):
        if r is not None:
            reg,cost,gain,offset,radius[i] = r
            result[:,i] = S.parameters(w,specs,(reg,cost,gain))[j]
            result[-1,i] -= offset
    return result.astype(np.float32),radius


def trial(d, j, live, weights, radius):
    old = base(d,live)
    eligible, raw = active(d,j,live)
    now = V.TIMES[j] if live else M.CLOCK[j]
    quantum = 32 if live else 1
    assert np.array_equal(old[eligible], np.ceil(raw[eligible]/quantum)*quantum)
    x = M.features(d.x[eligible,j],d.finish[eligible,j].astype(float)).astype(np.float32)
    step = np.maximum(0,x@weights[:-1]+weights[-1])
    # Round projected gains to 4 ms before scheduling for numerical stability.
    advance = 4*np.rint(step*250)
    new = np.maximum(now,raw[eligible,None]-advance)
    new = np.where(raw[eligible,None] <= now+radius, new, raw[eligible,None])
    result = np.broadcast_to(old[:,None],(len(old),len(radius))).copy()
    result[eligible] = (np.ceil(new/quantum)*quantum).astype(int)
    return result


def gains(d, old, new, live):
    limit = np.minimum(d.until, d.limit-d.offset)
    sent = new < limit[:,None]
    extra = sent & (old>=limit)[:,None]
    valid = (d.label==1)[:,None] & sent
    wrong = np.any((extra & (d.label!=1)[:,None]) | (valid & (new+d.offset[:,None]<0)),axis=0)
    delay = np.where(sent,new+d.offset[:,None],1504 if live else 1500)
    before = np.where(old<limit,old+d.offset,1504 if live else 1500)
    benefit = (before[:,None]-delay)[d.label==1].sum(axis=0)
    return wrong,benefit


def candidate(w, specs, adaptive, ideal):
    selected, counts = [], []
    for j in range(4):
        matrix_j, radius = matrix(w,specs,j,RULES)
        passed = np.ones(len(RULES),bool)
        total = np.zeros(len(RULES))
        for live,sets in [(True,adaptive),(False,ideal)]:
            for d in sets.values():
                new = trial(d,j,live,matrix_j,radius)
                wrong, benefit = gains(d,base(d,live),new,live)
                total += benefit
                passed &= ~wrong & (benefit>=0)
        index = np.argmax(np.where(passed,total,-np.inf))
        selected.append(RULES[index])
        counts.append(int(passed.sum()-1))
    return selected,counts


def evaluate(d,live,w,specs,selected):
    old = base(d,live)
    edited = old.copy()
    changes = []
    for j,r in enumerate(selected):
        new = trial(d,j,live,*matrix(w,specs,j,[r]))[:,0]
        changes.append(int(np.sum((new<old)&(d.label==1)&(new<d.until)&(new+d.offset<d.limit))))
        edited = np.minimum(edited,new)
    if gains(d,old,edited[:,None],live)[0][0]:
        raise ValueError("new premature decision")
    if live:
        metric = lambda t: V.metrics(d,t)
    else:
        data = M.F.Replay(d.limit/1000,d.label==1,d.finish,d.calls)
        metric = lambda t: M.F.T.measurement(data,t)
    return dict(before=metric(old),after=metric(edited),advanced=changes)


def main():
    w,specs = S.inputs()
    adaptive = V.checked()
    ideal = {name:nominal(name) for name in adaptive}
    selected,counts = candidate(w,specs,adaptive,ideal)
    print(selected,counts,flush=True)
    report = dict(source=sha(__file__), model=sha(M.OUT/"solve.npz"), original=sha(V.R.B.SOURCE),
                  selected=selected,trials=len(RULES)-1,eligible=counts)
    for live,sets in [(True,adaptive),(False,ideal)]:
        sets = {**sets,"pooled":V.combine(sets)}
        results = {n:evaluate(d,live,w,specs,selected) for n,d in sets.items()}
        report["adaptive" if live else "nominal"] = results
        print(results["pooled"],flush=True)
    with (M.OUT/"credit.json").open("x") as f:
        json.dump(report,f,indent=2)


if __name__=="__main__":
    main()
