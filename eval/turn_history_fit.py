"""Closed-form timing projection using speech activity history from the same audio."""
import numpy as np
import json
from model import turn_value as M, turn_history as H
from model.integrity import sha, dataset_key
import turn_history as R
import turn_value as V


def extract(name,rows):
    with np.load(H.OUT/(name+".npz"),allow_pickle=False) as f:
        if f["code"]!=sha(H.__file__) or f["key"]!=dataset_key(rows,H.A.ROOT):
            raise ValueError("stale activity features")
        extra = H.history(f["frames"])
    d, ids, j, x = M.F.extract(name,rows)
    frames = np.full((*d.scores.shape, x.shape[1]+extra.shape[1]),np.nan)
    frames[ids,j] = np.column_stack((x,extra))
    return fr_features(frames,d.scores),d.end, d.pause*1000,d.session


def fr_features(frames,p):
    return M.features(frames,p)


def run():
    train = [extract(name,rows) for name,rows in H.A.splits().items() if name.startswith("train-")]
    x,end,pause,sessions = (np.concatenate(a) for a in zip(*train))
    print(x.shape,flush=True)
    calls = V.checked()
    states = {}
    for name,d in calls.items():
        states[name] = fr_features(np.concatenate([d.x,R.extract(name,d)],axis=-1),d.finish.astype(float))
    w,specs = M.fit(x,end,pause)
    with (H.OUT/"model.npz").open("xb") as f:
        np.savez(f,weights=w,specs=specs,**states)
    d = V.combine(calls)
    m = M.margins(np.concatenate(list(states.values())),w)
    table = [V.metrics(d,t) for t in M.decide(m,V.TIMES,1504).T]
    for i in [1,2,3,14,15,16,27,28,29,40,41,42,53,54,55]:
        print(specs[i], table[i],flush=True)
    (H.OUT/"result.json").write_text(json.dumps(dict(trials=table,specs=specs.tolist(),code=sha(__file__),
          model=sha(H.OUT/"model.npz"), solver=sha(M.__file__), history=sha(H.__file__)),indent=2))


if __name__ == "__main__":
    run()
