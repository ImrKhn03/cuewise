"""Find a shared operating point for each read on the retired development sets.

Every corpus must keep at least its previous number of catches and no more
false stops for each scheduled read and their union. Independent confirmation
is still necessary after this search.
"""
from model.overlap_transport import *
from itertools import product
import time
def feasible(ms,train,old,dev):
    start=time.time()
    styles=STYLES['parent']+STYLES['fixed']+STYLES['timed']
    z=np.column_stack([learn(train,ms,x)*9 for x in styles])
    coeff=[];desc=[]
    for a,b in product((0,.5,.8,1.,1.25,1.6,2.,3.),(0.,.15,.4,.7,1.,1.3,1.7)):
        for i,j in ((7,15),(8,15),(9,16),(10,15)):
            if b==0. and i!=7:continue
            for gain in ([0.,.15,.35] if b>0. else [0.]):
                v=z.copy()
                v[0]+=a
                v[i]+=b
                v[j]+=gain
                coeff.append(v)
                desc.extend([dict(style=s,base=a,donor=b,voice=gain,ij=[i,j]) for s in styles])
    V=np.hstack(coeff).astype("f")
    mind=np.full(V.shape[1],-np.inf)
    maxd=np.full(V.shape[1],np.inf)
    for k,g in dev.items():
        ix=g.at(ms)
        base=original(old[k])
        raw=g.x[ix]@V[:-1]+V[-1]
        prediction=np.where(g.veto[ix,None],-1e5,np.where(g.active[ix,None],raw,np.where(g.prior[ix,None],1e5,-1e5)))
        positive=prediction[g.y[ix]]
        negative=prediction[~g.y[ix]]
        pos=base[2 if ms==500 else 4]
        neg=base[3 if ms==500 else 5]
        if pos:
            maxd=np.minimum(maxd,np.partition(positive,-pos,axis=0)[-pos])
        if len(negative)>neg:
            mind=np.maximum(mind,np.partition(negative,-neg-1,axis=0)[-neg-1])
    choices=np.flatnonzero((maxd-mind)>.04)
    print(ms,len(desc),len(choices),np.max(maxd-mind),round(time.time()-start,2),flush=True)
    if not len(choices):
        idx=np.argsort(mind-maxd)[:12]
        for t in idx[:3]:print(desc[t],mind[t],maxd[t])
        return None
    cuts=(mind[choices]+maxd[choices])*.5
    w=V[:,choices].copy();w[-1]-=cuts
    return w,[dict(desc[j],cut=float(v),margin=float(maxd[j]-mind[j])) for j,v in zip(choices,cuts)]

def select():
    train=calibration("fixed")
    old,dev=evaluation("fixed")
    early=feasible(500,train,old,dev)
    late=feasible(800,train,old,dev)
    if not early or not late:
        raise ValueError("no stable intercept")
    options=choose("fixed",early,late,old,dev)
    chosen=options[0]
    i,j=chosen["index"]
    w=np.column_stack((early[0][:,i],late[0][:,j]))
    results={}
    for k,d in dev.items():
        parent=original(old[k])
        proposed=actual(d,w)
        if np.any(proposed[::2]<parent[::2]) or np.any(proposed[1::2]>parent[1::2]):
            raise ValueError("unexpected development regression "+k)
        results[k]=dict(parent=parent.tolist(),selected=proposed.tolist())
    path=OUT/"fixed.npz"
    files=[__file__,"training/model/overlap_transport.py",F.__file__,T.__file__,str(S.PATH),str(S.PATH.with_suffix(".json"))]
    with path.open("xb") as f:
        np.savez(f,w=w)
    with path.with_suffix(".json").open("x") as f:
        json.dump(dict(weights=sha(path),code={str(p):sha(p) for p in files},results=results,choice=chosen,
            order=["both_caught","both_false","early_caught","early_false","late_caught","late_false"]),f,indent=2)
    print(chosen,flush=True)


if __name__=="__main__":
    select()
