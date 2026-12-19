"""Append a frame-level classifier to the existing ONNX model without a second encoder."""
import json
import numpy as np
import torch
import onnx
from onnx import helper as h, numpy_helper as nh

from .activity import WORK, PLAN, FINAL, DILATIONS, network
from .integrity import sha


def load_activity():
    info = json.loads((WORK/"activity.json").read_text())
    path = WORK/"activity.npz"
    if sha(path)!=info["weights"] or sha(PLAN)!=info["plan"]:
        raise ValueError("activity weights changed")
    net=network()
    with np.load(path,allow_pickle=False) as f:
        net.load_state_dict({k:torch.from_numpy(f[k]) for k in f.files})
    return net.eval()


class Branch:
    def __init__(self,graph):
        self.graph=graph

    def const(self,key,value,dtype=np.float32):
        key="speech."+key
        value=np.asarray(value,dtype=dtype)
        if not np.isfinite(value).all():
            raise ValueError("invalid parameter")
        self.graph.initializer.append(nh.from_array(value,key))
        return key

    def op(self,key,kind,*inputs,**kwargs):
        dest="speech."+key
        self.graph.node.append(h.make_node(kind,list(inputs),[dest],**kwargs))
        return dest


def add_activity(m,net):
    g=m.graph
    if any(o.name=="voice_activity" for o in g.output):
        raise ValueError("already installed")
    branch=Branch(g)
    const,op=branch.const,branch.op
    # Keep 100 mel frames, omitting the last reflected STFT frame.
    x=op("recent","Slice","input_features",const("start",[699],np.int64),
         const("end",[799],np.int64),const("time",[2],np.int64))
    for i,d in enumerate((*DILATIONS,1)):
        conv=net[3*i]
        if i<len(DILATIONS):
            conv=torch.nn.utils.fusion.fuse_conv_bn_eval(conv,net[3*i+1])
        x=op(f"conv{i}","Conv",x,const(f"W{i}",conv.weight.detach().numpy()),
             const(f"b{i}",conv.bias.detach().numpy()),dilations=[d])
        if i<len(DILATIONS):
            x=op(f"swish{i}","Mul",x,op(f"s{i}","Sigmoid",x))
    curve=op("curve","Sigmoid",op("logits","Squeeze",x,const("channel",[1],np.int64)))
    g.node.append(h.make_node("Gather",[curve,const("last",-1,np.int64)],["voice_activity"],axis=1))
    g.output.append(h.make_tensor_value_info("voice_activity",onnx.TensorProto.FLOAT,["batch"]))
    props={k.key:k.value for k in m.metadata_props}
    props.update({"cuewise.experimental":"full-v0.9.3", "cuewise.vad":"mic_v1"})
    h.set_model_props(m,props)
    onnx.checker.check_model(m,full_check=True)


def base_model():
    if sha(FINAL)!=json.loads(PLAN.read_text())["parent"]:
        raise ValueError("changed parent")
    m=onnx.load(FINAL)
    add_activity(m,load_activity())
    return m


def main():
    import time
    import onnxruntime as ort
    torch.set_num_threads(1)
    m=base_model()
    path=WORK/"probe.onnx"
    with path.open("xb") as f:
        f.write(m.SerializeToString())
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=2
    s=ort.InferenceSession(str(path),opts,providers=["CPUExecutionProvider"])
    inputs={x.name:np.random.default_rng(i).normal(0,.4,(1,80,800)).astype("f") for i,x in enumerate(s.get_inputs())}
    net=load_activity()
    y=net(torch.tensor(inputs["input_features"][:,:,699:799])).sigmoid()[0,0,-1].item()
    for fast in [True,False]:
        ro=ort.RunOptions()
        ro.only_execute_path_to_fetches=fast
        times=[]
        for i in range(20):
            t=time.perf_counter()
            pred=s.run(["voice_activity"], inputs, ro)[0].item()
            times.append(1000*(time.perf_counter()-t))
            if abs(pred-y)>1e-5:
                raise ValueError("export mismatch")
        print("only fetched",fast,"ms",np.median(times),pred,y,flush=True)


if __name__=="__main__":
    main()
