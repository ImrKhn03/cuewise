"""Classify the output block from time-pooled features on the frozen encoder."""
import json
import numpy as np
from . import digit_context as C
from .integrity import sha

ROOT = C.ROOT
WEIGHTS = ROOT/"temporal.npz"
BANDS = ((14,22),(10,26),(6,30),(12,28))
# Compare the center of the outgoing block with adjacent speech.
LOCAL = ((4,14),(14,22),(22,30))
LAYERS = ((0,1,2,3),(1,2),(2,3))


def pool(x,lo,hi):
    y = x[:,lo:hi]
    a = y.mean(1)
    return a,abs(y-a[:,None]).mean(1)


def blocks(x,lo,hi):
    return np.stack([*pool(x,lo,hi),*(x[:,i:j].mean(1) for i,j in LOCAL)],axis=1)


def solve(x,y,weight):
    mass = weight/weight.sum()
    center = mass@x
    z = x-center
    inv = 1./np.maximum(.005,np.sqrt(mass@(z*z)))
    z *= inv
    bias = mass@y
    # Select the smaller of two equivalent covariance systems.
    size = min(z.shape)
    u = z*np.sqrt(mass[:,None])
    v = (y-bias)*np.sqrt(mass[:,None])
    dual = z.shape[0]<z.shape[1]
    mat = u@u.T if dual else u.T@u
    rhs = v if dual else u.T@v
    for reg in (.1,1.,10.,100.):
        system = mat.copy()
        system.flat[::size+1] += reg
        sol = np.linalg.solve(system,rhs)
        a = (u.T@sol if dual else sol)*inv[:,None]
        yield reg,a.astype("f"),(bias-center@a).astype("f")


def screen(val,values):
    if not np.isfinite(values).all():
        raise ValueError("invalid scores")
    cuts = np.arange(.10,.71,.01)
    allow = values[:,None] < cuts
    exposed = val["pos"]@allow/val["pos"].sum()
    lost = val["neg"]@(~allow)/val["neg"].sum()
    ids = np.unique(val["seq"][val["seq"]>0])
    leak = np.stack([allow[(val["seq"]==i)&(val["pos"]>0)].any(0) for i in ids]).mean(0)
    # Require a useful conversation as well as low digit exposure.
    # Compare neighboring cutoffs to avoid picking an isolated threshold.
    loss = 5.*exposed+.35*leak+lost+3*np.maximum(0,lost-.32)
    smooth = np.convolve(loss,[.15,.7,.15],"valid")
    best = int(np.argmin(smooth))+1
    return dict(threshold=float(cuts[best]),loss=float(smooth[best-1]),exposed=float(exposed[best]),
                false_mute=float(lost[best]),leaked_runs=int(round(leak[best]*len(ids))),runs=len(ids))


def inputs():
    base = C.read("base")
    extra = C.read("extra")
    # Only 'base' and 'extra' come from the fitting phrases. Never derive
    # normalization, class balance or regression targets from the other splits.
    train = {k:np.concatenate([base[k],extra[k]]) for k in ("x","y","lang","pos","neg")}
    return train,C.read("calibrate")


def run():
    d,val = inputs()
    mass = np.zeros(len(d["y"]))
    for lang in np.unique(d["lang"]):
        sel = d["lang"]==lang
        mass[sel] = 1./sel.sum()**.6
    y = np.column_stack([d["pos"]>0,(d["y"][:,14:22]==1).mean(1),(d["y"][:,10:26]==1).mean(1)])
    winners = []
    for lo,hi in BANDS:
        train = blocks(d["x"],lo,hi)
        check = blocks(val["x"],lo,hi)
        for layers in LAYERS:
            ids = np.concatenate([np.arange(i*384,(i+1)*384) for i in layers])
            for kind in ("local","motion","combined"):
                fields = {"local":[0],"motion":[0,1],"combined":[0,1,2,3,4]}[kind]
                if kind=="combined" and (len(layers)>2 or (lo,hi)!=(10,26)):
                    continue
                def encode(x):
                    return x[:,fields,:][:,:,ids].reshape(len(x),-1)
                for reg,a,b in solve(encode(train),y,mass):
                    estimates = encode(check)@a+b
                    for j,values in enumerate(estimates.T):
                        measure = screen(val,values)
                        spec = dict(lo=lo,hi=hi,layers=layers,fields=fields,ridge=reg,target=j,**measure)
                        winners.append((spec,a[:,j].copy(),b[j]))
        print(lo,hi,min(winners,key=lambda r:r[0]["loss"])[0],flush=True)
    spec,a,b = min(winners,key=lambda r:r[0]["loss"])
    with WEIGHTS.open("xb") as f:
        np.savez(f,a=a,b=b)
    info = dict(settings=spec,code=sha(__file__),weights=sha(WEIGHTS),capture=sha(C.__file__),
                sources={k:sha(ROOT/(k+".npz")) for k in C.PARTS},parent=C.F.PARENT_SHA)
    with WEIGHTS.with_suffix(".json").open("x") as f:
        json.dump(info,f,indent=2,allow_nan=False)
    print("selected",spec,flush=True)


if __name__=="__main__":
    run()
