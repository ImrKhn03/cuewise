"""Recheck both onset routes and protected outputs of the paired development graph."""
from dataclasses import replace
import json
import numpy as np
import onnxruntime as ort

import wide_validation as W
from model import paired_build as B
from model.integrity import sha

V, D = W.V, B.D


def compare(name, echo, before, after):
    _,old,_ = D.I.data(name, D.M.echo())
    _,new,_ = D.I.data(name, echo)
    out = {}
    expected = json.loads(D.OUT.with_suffix(".json").read_text())["counts"]
    for k,d in new.items():
        def count(g,w):
            return D.M.counts(replace(g,x=g.x[:,:D.I.T.LENGTH]),w).tolist()
        prior = count(old[k],before)
        result = count(d,after)
        if name == "live":
            if expected[k] != dict(before=prior,after=result):
                raise ValueError("interaction with echo "+k)
        elif result != prior:
            raise ValueError("fixed decision changed "+k)
        out[k] = dict(before=prior,after=result,veto_changes=int(np.count_nonzero(old[k].veto!=d.veto)))
    return out


def fixed(model,name,w,echo):
    d,g,_ = V.F.load("dev","hive-"+name)
    scores = V.p(V.T.projection(d,w))
    values = V.O.E.predict(g,echo[0],**echo[1])
    parent = D.M.echo()
    old = V.O.E.predict(g,parent[0],**parent[1])
    ids = set(range(8)) | set(map(int,np.flatnonzero((values>=.5)!=(old>=.5))//2))
    _,rows = V.load()
    errors = []
    for i in sorted(ids):
        x,y,_ = V.mix(rows[i],name)
        for j,(ms,stop) in enumerate(((500,len(x)-4800),(800,len(x)))):
            idx = 2*i+j
            result = model.predict(x[stop-128000:stop],agent_audio=y[stop-128000:stop],
                                   agent_speaking=True,overlap_ms=ms)
            errors.append([abs(result.barge_in-scores[idx]),abs(result.echo-values[idx])])
            if (result.action=="interrupt") != (scores[idx]>=.5 and values[idx]<.5):
                raise ValueError("fixed action changed")
    if not np.isfinite(errors).all() or np.max(errors)>1e-4:
        raise ValueError("fixed output discrepancy")
    return dict(cases=len(ids),reads=len(errors),max_error=np.max(errors,axis=0).tolist())


def run():
    ort.set_default_logger_severity(3)
    if B.assemble().SerializeToString()!=B.MODEL.read_bytes():
        raise ValueError("graph is not reproducible")
    lang, expected, echo = B.weights()
    original, prior, new = [V.projection(p) for p in (B.B.S.PARENT,B.B.MODEL,B.MODEL)]
    np.testing.assert_array_equal(prior[:,:2],new[:,:2])
    np.testing.assert_array_equal(expected,new[:,2:])
    model = V.Cuewise.load(B.MODEL,threads=2)
    report = dict(graph=sha(B.MODEL),code=sha(__file__),checks=sha(W.__file__),live={},fixed={},counts={})
    for name,sl in (("live",slice(2,4)),("fixed",slice(0,2))):
        report["counts"][name] = compare(name,echo,prior[:,sl],new[:,sl])
    print("cached replays verified",flush=True)
    for name in ("synthetic","partner"):
        report["fixed"][name] = fixed(model,name,new[:,:2],echo)
        print(name,report["fixed"][name],flush=True)
    pause = []
    for name in V.T.VALID:
        # Include every potential change relative to v0.9.7 and the first ten cases.
        row = W.stream(model,name,original[:,2:],new[:,2:],echo,pause)
        report["live"][name] = row
        print(name,row,flush=True)
    a,b = [B.B.S.sessions(path,2) for path in (B.B.MODEL,B.MODEL)]
    err,changes = zip(*(W.check_pause(a,b,lang,pcm) for pcm in pause))
    report["pause"] = dict(checks=len(pause),changed_labels=sum(changes),max_error=max(err))
    report["indic"] = V.indic(model,12)
    print(report["pause"],report["indic"])
    B.B.publish(B.OUT/"numeric.json",json.dumps(report,indent=2,allow_nan=False).encode())


if __name__=="__main__":
    run()
