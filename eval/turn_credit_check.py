"""Verify the exported ONNX branch on all cached VAD observations, then
re-run the complete Full graph from PCM on each changed decision window.
"""
import json
import numpy as np
import onnx
import onnxruntime as ort
import soundfile as sf
from cuewise import Cuewise
from model import turn_credit_build as B
from model.integrity import sha
from turn_credit import V, M, matrix, S, trial, base
from turn_finish_reads import tracks, read


def branch():
    graph = onnx.load(B.MODEL)
    nodes = [n for n in graph.graph.node if n.name.startswith("advance.") or n.name==B.OUTPUT]
    initializers = [a for a in graph.graph.initializer if a.name.startswith("advance.")]
    inputs = [onnx.helper.make_tensor_value_info(k,onnx.TensorProto.FLOAT,shape)
              for k,shape in [("end_of_turn",[None]),(B.B.P.POOL,[None,384]),(B.B.P.FINISH_HIDDEN,[None,64])]]
    out = graph.graph.output[-1]
    part = onnx.helper.make_graph(nodes,"early",inputs,[out],initializers)
    model = onnx.helper.make_model(part,opset_imports=list(graph.opset_import),ir_version=graph.ir_version)
    options = ort.SessionOptions()
    options.intra_op_num_threads=1
    return ort.InferenceSession(model.SerializeToString(),options,providers=["CPUExecutionProvider"])


def replay(head,x,p):
    advance = np.zeros(p.shape)
    for j in range(4):
        keep = np.isfinite(p[:,j])
        out, = head.run(None,{"end_of_turn":p[keep,j],B.B.P.POOL:x[keep,j,:384],
                              B.B.P.FINISH_HIDDEN:x[keep,j,384:]})
        advance[keep,j] = out[:,j]
    raw = np.ceil((V.logit(.81)-V.logit(p.astype(float)))*1000/3)
    due = np.full(len(x),1500.)
    changed = np.zeros_like(p,dtype=bool)
    for j,now in enumerate(V.TIMES):
        active = (due>(200,480,800,1200)[j]) & np.isfinite(p[:,j])
        adjusted = np.clip(raw[:,j]-advance[:,j],now,1500)
        changed[:,j] = active & (np.ceil(adjusted/32) < np.ceil(np.clip(raw[:,j],now,1500)/32))
        due = np.where(active,adjusted,due)
    return np.ceil(due/32)*32,changed,advance


def main():
    ort.set_default_logger_severity(3)
    info = json.loads((B.DEST/"build.json").read_text())
    if (info["model"]!=sha(B.MODEL) or info["builder"]!=sha(B.__file__) or
            info["source"]!=sha(B.SOURCE) or B.MODEL.read_bytes()!=B.build().SerializeToString()):
        raise ValueError("changed export")
    model = Cuewise.load(B.MODEL,threads=3)
    original = Cuewise.load(B.B.SOURCE,threads=3)
    head = branch()
    recipe = json.loads(B.SOURCE.read_text())
    w,specs = S.inputs()
    calls = V.checked()
    count, verified = 0,0
    for name,d in calls.items():
        at,_,_ = replay(head,d.x,d.finish)
        expected = base(d,True)
        for j,rule in enumerate(recipe["selected"]):
            edited = trial(d,j,True,*matrix(w,specs,j,[rule]))[:,0]
            expected = np.minimum(expected,edited)
        np.testing.assert_array_equal(at,expected)
        if V.metrics(d,at)!=recipe["adaptive"][name]["after"]:
            raise ValueError("summary mismatch")
        count += int(np.isfinite(d.finish).sum())
        for i,path in enumerate(tracks(name)):
            events,values = read(name,i,path)
            ordered = values[:,[0,4,2,3]]
            _,changed,advance = replay(head,ordered[:,:,2:],ordered[:,:,0])
            if not changed.any():
                continue
            pcm,rate = sf.read(path,dtype="int16")
            for row,j in zip(*np.where(changed)):
                stop = (events[row,0]+V.TIMES[j])*16
                audio = pcm[max(0,stop-128000):stop].astype(np.float32)/32768.
                y = model._run(audio,None)
                old = original._run(audio,None)
                if y[B.OUTPUT][0,j] != advance[row,j] or any(y[k].tobytes()!=v.tobytes() for k,v in old.items()):
                    raise ValueError("different result on full inference")
                verified += 1
    out = dict(model=info["model"],source=sha(__file__),cached_reads=count,full_pcm_windows=verified)
    (B.DEST/"verified.json").write_text(json.dumps(out,indent=2))
    print(out)


if __name__=="__main__":
    main()
