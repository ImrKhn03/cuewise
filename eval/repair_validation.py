"""Validate all device events and the unchanged outputs of the repaired Full graph."""
from collections import Counter
import json

import numpy as np
import onnxruntime as ort

import live_validation as V
from paired_device import outcome
from model import wide_repair as R
from model.integrity import sha
from wide_fast_probe import inputs


def parity(engine):
    prior = V.Cuewise.load(R.X.MODEL,threads=4)
    if prior._outputs!=engine._outputs or len(engine._outputs)!=13:
        raise ValueError("unexpected output signature")
    changed = 0
    for feed in inputs(32):
        if len(feed["input_features"])==1:
            feed["privacy_pcm"] = np.arange(2560,dtype=np.int32).reshape(1,-1)
        a,b = [net._session.run(None,feed) for net in (prior,engine)]
        old,new = [values[engine._outputs.index("barge_in")] for values in (a,b)]
        for name,x,y in zip(engine._outputs,a,b,strict=True):
            if name=="barge_in" and feed.get("live_request",False):
                changed += int(not np.array_equal(x,y))
            elif name=="backchannel" and feed.get("live_request",False):
                # The graph preserves the conditional share of acknowledgments
                # within the probability remaining after the interruption.
                np.testing.assert_allclose(x*(1-new),y*(1-old),rtol=0,atol=1e-6)
            elif x.shape!=y.shape or x.dtype!=y.dtype or x.tobytes()!=y.tobytes():
                raise ValueError("unexpected change "+name)
    if not changed:
        raise ValueError("did not exercise live branch")
    return dict(windows=32,live_changes=changed)


def replay(engine,w,echo,expected):
    data = V.T.activation("device")
    acoustic = V.O.E.read("live-device")
    with np.load(V.T.FOLDER/"device.npz") as vals:
        index = vals["index"]
    scores = V.p(V.T.projection(data,w))
    veto = V.O.E.predict(acoustic,echo[0],**echo[1])
    errors,delays,c = [],[],Counter()
    for i,ex in enumerate(V.cases("device")):
        if ex.target not in ("ack","take") or ex.onset is None:
            raise ValueError("missing label")
        stream = engine.live()
        if ex.warm:
            stream.prime(ex.mic[:2*ex.warm],ex.ref[:2*ex.warm])
        reads = []
        for mic,ref in ex.packets():
            reads.extend(r for r in stream.push(mic,ref,agent_speaking=True) if "read_ms" in r)
        onset = ex.onset/16
        lo,hi = np.searchsorted(data.group,[i,i+1])
        stop = None
        for j,r in enumerate(reads,start=lo):
            timing = [round(r[k]*16)-ex.onset for k in ("at_ms","onset_ms")]
            if stop or j>=hi or [i,*timing,r["read_ms"]]!=list(index[j,:4]):
                raise ValueError(f"unexpected read {i}/{j}")
            errors.append([abs(r["cue"]["barge_in"]-scores[j]),abs(r["cue"]["echo"]-veto[j])])
            if (r["action"]=="interrupt")!=bool(scores[j]>=.5 and veto[j]<.5):
                raise ValueError(f"wrong action {i}/{j}")
            if r["action"]=="interrupt":
                stop = r
        if not stop and len(reads)!=hi-lo:
            raise ValueError(f"missing read {i}")
        aligned = any(-150<=r["onset_ms"]-onset<=350 and 0<=r["at_ms"]-onset<=1000 for r in reads)
        kind = outcome(ex.target=="take",aligned,onset,stop)
        c.update([kind,ex.target,"cases"])
        c["reads"] += len(reads)
        c["no_read"] += int(not reads)
        if kind=="timely":
            delays.append(stop["at_ms"]-onset)
        if stop:
            c["pre"] += int(stop["at_ms"]<onset)
            if stop["read_ms"]==500:
                c[kind+"_500"] += 1
        if (i+1)%100==0:
            print(i+1,c["reads"],flush=True)
    keys = ("timely","false","mistimed","pre","timely_500","false_500")
    if (c["take"]!=120 or c["ack"]!=310 or [c[k] for k in keys]!=expected or
            not np.isfinite(errors).all() or np.max(errors)>1e-4):
        raise ValueError(f"device replay diverged {c}")
    return dict(counts=dict(c),timely_delay_ms=np.percentile(delays,[50,95]).tolist(),
                max_error=np.max(errors,axis=0).tolist())


def run():
    ort.set_default_logger_severity(3)
    build = json.loads((R.OUT/"build.json").read_text())
    if build["graph"]!=sha(R.MODEL) or build["code"]!=sha(R.__file__):
        raise ValueError("changed graph or source")
    _,old,echo = R.B.weights()
    new = V.projection(R.MODEL)[:,2:]
    if R.assemble(old,new).SerializeToString()!=R.MODEL.read_bytes():
        raise ValueError("unexpected graph edit")
    engine = V.Cuewise.load(R.MODEL,threads=4)
    report = dict(graph=sha(R.MODEL),code=sha(__file__),parity=parity(engine))
    print(report,flush=True)
    report.update(replay(engine,new,echo,build["counts"]["device"]["after"]))
    print(report)
    R.B.B.publish(R.OUT/"device.json",json.dumps(report,indent=2).encode())


if __name__=="__main__":
    run()
