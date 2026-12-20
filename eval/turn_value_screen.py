"""Screen bounded weight updates within each interval of the Full reply clock.

For the first two reads, move a deadline within its existing interval. A
decision before the second read cannot be changed by the second projection.
This makes the changes additive and keeps late timeouts identical.
"""
from itertools import product
import json
import numpy as np
from model import turn_value as M
from model.integrity import sha
import turn_value as V

RULES = [None]+list(product([.1,1.], [400,600,800,1000,1250,1500,2000,3000], [.25,.5,1.,2.]))


def parameters(w, specs, rule):
    if rule is None:
        return np.zeros(w.shape[:2])
    reg,cost,gain = rule
    i, = np.flatnonzero(np.all(specs==[cost,0,reg],axis=1))
    return gain*w[:,:,i]


def edit(ms, step, index, ticks, cutoff):
    # Move existing deadlines only. Preserve eligibility for every later read.
    # Silence endpoints are absolute times, independent of wall clock time.
    return np.where(ms<=cutoff[index],np.clip(np.ceil(ms-1000*step),ticks[index],cutoff[index]),ms)


def times(p, step, ticks=V.TIMES, packet=32):
    cutoff = [ticks[1],ticks[2],1200,1500]
    original = np.ceil(1000*(V.logit(.81)-V.logit(p.astype(float)))/3)
    at = np.full((len(p),step.shape[-1]),1500.)
    for j,t in enumerate(ticks):
        due = original[:,j,None]
        if j<2:
            due = edit(due,step[:,j],j,ticks,cutoff)
        live = np.isfinite(p[:,j,None]) & (at>(cutoff[j-1] if j else 0))
        at = np.where(live,np.clip(due,t,1500),at)
    return np.ceil(at/packet).astype(int)*packet


def measure(d, ts):
    sent = ts<d.until[:,None]
    ms = ts+d.offset[:,None]
    end = d.label==1
    before = sent & (ms < d.limit[:,None])
    ok = before[end] & (ms[end]>=0)
    wait = np.where(ok,ms[end],1504)
    return np.stack([before[d.label==0].sum(0), (~ok).sum(0), sent[d.label<0].sum(0),
                     -(wait<=500).sum(0), wait.sum(0), -(ok & (ts[end]==224)).sum(0)],axis=1)


def screen(calls,w,specs):
    # All denominators and the upper tail stay fixed or are rechecked exactly.
    changes = []
    rules = np.stack([parameters(w,specs,r) for r in RULES],axis=-1)
    for d in calls.values():
        step = M.margins(M.features(d.x,d.finish.astype(float)),rules)
        first, second = step.copy(), step.copy()
        first[:,1] = 0
        second[:,0] = 0
        a = measure(d, times(d.finish,first))
        b = measure(d, times(d.finish,second))
        delta = (a-a[0])[:,None] + (b-b[0])[None,:]
        changes.append(delta)
    return np.array(changes)


def results(calls,w,specs,pair):
    matrix = np.stack([parameters(w,specs,RULES[i])[j] for j,i in enumerate(pair)])
    out = {}
    for n,d in calls.items():
        x = M.features(d.x,d.finish.astype(float))
        delta = M.margins(x[:,:2],matrix[:,:,None])
        at = times(d.finish,delta)[:,0]
        out[n] = V.metrics(d,at)
    return matrix,out


def inputs():
    meta = json.loads((M.OUT/"solve.json").read_text())
    if meta["source"] != sha(M.__file__) or meta["weights"] != sha(M.OUT/"solve.npz"):
        raise ValueError("solver or weights changed")
    with np.load(M.OUT/"solve.npz",allow_pickle=False) as f:
        return f["w"],f["specs"]


def main():
    calls = V.checked()
    w,specs = inputs()
    changes = screen(calls,w,specs)
    for k in ([0,1,2,3,4,5],[0,1,2,3,4],[0,1,3,4]):
        ok = np.all(changes[:,:,:,k] <= 0,axis=(0,3))
        gain = changes.sum(axis=0)
        best = np.unravel_index(np.argmin(np.where(ok,gain[:,:,4],np.inf)),ok.shape)
        print(k,ok.sum(),[RULES[i] for i in best],gain[best])
        print(results(calls,w,specs,best)[1])
    print("best pooled", np.min(np.where(np.all(gain[:,:,1:5]<=0,axis=-1),gain[:,:,0],np.inf)))


if __name__ == "__main__":
    main()
