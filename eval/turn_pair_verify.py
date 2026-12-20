"""Replay the exported 480 ms adjustment on the exact development windows."""
import json
import numpy as np
import onnx
import onnxruntime as ort
import soundfile as sf

from cuewise import Cuewise, runtime
from model import turn_pair_build as B
from model.integrity import sha
import turn_pair_check as T

V = T.V


def decision_head(graph):
    def value(name,shape):
        return onnx.helper.make_tensor_value_info(name,onnx.TensorProto.FLOAT,shape)
    nodes = [n for n in graph.node if n.name.startswith("pair.") or n.name in (B.STATE,B.SHIFT)]
    params = [w for w in graph.initializer if w.name.startswith("pair.")]
    inputs = [value("end_of_turn",[None]),value(B.B.P.POOL,[None,384]),
              value(B.B.P.FINISH_HIDDEN,[None,64]),value(B.PREVIOUS,[None,450])]
    part = onnx.helper.make_graph(nodes,"pair",inputs,list(graph.output[-2:]),params)
    net = onnx.helper.make_model(part,opset_imports=[onnx.helper.make_opsetid("",17)])
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    return ort.InferenceSession(net.SerializeToString(),opts,providers=["CPUExecutionProvider"])


def evaluate(head,p,x):
    def step(j,previous):
        return head.run(None,{"end_of_turn":p[:,j],B.B.P.POOL:x[:,j,:384],
                              B.B.P.FINISH_HIDDEN:x[:,j,384:],B.PREVIOUS:previous})
    prior,neutral = step(0,np.zeros((len(p),450),"f"))
    if neutral.any():
        raise ValueError("unexpected first-read output")
    return step(1,prior)[1][:,0]


def check_pcm(model,baseline,pcm,end,shift):
    previous = None
    for ms in (224,480):
        stop = (end+ms)*16
        x = pcm[max(0,stop-128000):stop].astype("f")/32768.
        feed = {"input_features":runtime.features(x),"agent_features":runtime.features(np.zeros(0,"f"))}
        old = baseline._session.run(None,feed)
        if previous is not None:
            feed[B.PREVIOUS] = previous
        current = model._session.run(None,feed)
        if any(y.shape!=z.shape or y.dtype!=z.dtype or y.tobytes()!=z.tobytes()
               for y,z in zip(current[:-2],old,strict=True)):
            raise ValueError("changed protected output")
        if current[-1].item()!=(0 if previous is None else shift):
            raise ValueError("different decision from PCM")
        previous = current[-2]


def main():
    ort.set_default_logger_severity(3)
    info = json.loads((B.P.OUT/"build.json").read_text())
    if sha(B.MODEL)!=info["graph"] or B.build().SerializeToString()!=B.MODEL.read_bytes():
        raise ValueError("wrong build")
    m = Cuewise.load(B.MODEL,threads=3)
    b = Cuewise.load(B.B.SOURCE,threads=3)
    report = json.loads((B.P.OUT/"result.json").read_text())
    rules = report["rule"]
    f = T.load()
    limits = T.calibration(f)
    rule = T.changes(np.zeros((1,len(T.HEADS))),np.array([500]),*limits,True)[0].tolist()
    a,c = (rule.index(r) for r in rules)
    head = decision_head(onnx.load(B.MODEL).graph)
    verified = dict(graph=info["graph"],source=sha(__file__),pairs=0,changed_windows=0,sets={})
    for name,d in V.checked().items():
        old,expected = T.apply(d,True,f["w"],limits,a,c)
        ids = T.subset(d,True)
        shift = np.zeros(len(d.label))
        shift[ids] = evaluate(head,d.finish[ids,:2],d.x[ids,:2])
        changed = np.clip(old[ids]+shift[ids],480,800)
        at = old.copy()
        at[ids] = changed
        np.testing.assert_array_equal(at,expected)
        if V.metrics(d,at)!=report["adaptive"][name]["after"]:
            raise ValueError("decision summary changed")
        limit = np.minimum(d.until,d.limit-d.offset)
        counts = {}
        for label,kind in ((0,"unfinished"),(1,"endings"),(-1,"unmatched")):
            mask = d.label==label
            counts[kind] = dict(earlier=int((mask&(at<old)&(at<limit)).sum()),
                                later=int((mask&(at>old)&(old<limit)).sum()),
                                introduced=int((mask&(at<limit)&(old>=limit)).sum()),
                                removed=int((mask&(at>=limit)&(old<limit)).sum()))
        verified["sets"][name] = counts
        verified["pairs"] += len(ids)
        first = 0
        for i,(path,rows) in enumerate(V.R.tracks(name).items()):
            events,_ = V.R.read(name,i,path)
            last = first+len(events)
            pcm,sr = sf.read(path,dtype="int16")
            if sr!=16000:
                raise ValueError("invalid audio")
            for j in np.flatnonzero(at[first:last]!=old[first:last]):
                check_pcm(m,b,pcm,int(events[j,0]),shift[first+j])
                verified["changed_windows"] += 2
            matches = V.V.match([r["decision_time"]*1000 for r in rows],events[:,0])
            first = last+len(rows)-len(matches)
        if first!=len(d.label):
            raise ValueError("misaligned observations")
    print(verified)
    (B.P.OUT/"verified.json").write_text(json.dumps(verified,indent=2))


if __name__=="__main__":
    main()
