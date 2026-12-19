"""Causal Full encoder captures for 160 ms speech blocks with 160 ms lookahead."""
import json
import sys
import numpy as np
import onnx

from . import digit_frames as F
from .integrity import sha
import digit_more as more

ROOT = more.ROOT
STEP = 2560
LEFT = F.ROWS-2*(STEP//F.FRAME)
PARTS = ("base","extra","calibrate")


def source(part):
    if part=="extra":
        return more.tapes("fit")
    if part not in PARTS:
        raise ValueError("unknown development split")
    return F.fixtures("fit" if part=="base" else "calibrate")


def provenance(part):
    return {str(p):sha(p) for p in [__file__,F.__file__,F.PARENT,more.__file__,
            (ROOT if part=="extra" else more.ORIGINAL)/"fixtures.json"]}


def capture(net,names,part):
    quiet = F.runtime.features(np.zeros(0,"f"))
    x,labels,langs,groups,ids,pos,neg = [],[],[],[],[],[],[]
    for i,(lang,raw,y) in enumerate(source(part)):
        a = raw.astype("f")/32768
        starts = np.r_[True,y[:-1]!=1] & (y==1)
        sequence = np.cumsum(starts)
        for begin in range(0,len(y),STEP):
            stop = begin+2*STEP
            clip = np.pad(a[max(0,stop-128000):stop],(0,max(0,stop-len(y))))
            feeds = dict(input_features=F.runtime.features(clip),agent_features=quiet)
            x.append(np.concatenate(net.run(names,feeds),axis=-1)[0])
            ix = stop+np.arange(-F.ROWS,0)*F.FRAME
            labels.append(np.where((ix>=0)&(ix<len(y)),y[np.clip(ix,0,len(y)-1)],-1))
            langs.append(lang)
            groups.append(i)
            span = slice(begin,begin+STEP)
            word = y[span]
            track = np.unique(sequence[span][word==1])
            if len(track)>1:
                raise ValueError("two sequences in one block")
            ids.append(i*10+int(track[0]) if len(track) else 0)
            pos.append(np.count_nonzero((word==1)&(raw[span]!=0)))
            neg.append(np.count_nonzero((word==0)&(raw[span]!=0)))
        if (i+1)%10==0:
            print(part,i+1,len(x),flush=True)
    path = ROOT/(part+".npz")
    with path.open("xb") as f:
        np.savez(f,x=np.stack(x),y=np.stack(labels),lang=langs,group=groups,seq=ids,pos=pos,neg=neg)
    with path.with_suffix(".json").open("x") as f:
        json.dump(dict(hash=sha(path),inputs=provenance(part)),f,indent=2)
    print(part,len(x),flush=True)


def read(part):
    if part not in PARTS:
        raise ValueError("only development activations")
    path = ROOT/(part+".npz")
    rec = json.loads(path.with_suffix(".json").read_text())
    if rec!=dict(hash=sha(path),inputs=provenance(part)):
        raise ValueError("changed captures")
    with np.load(path) as f:
        return dict(f)


if __name__=="__main__":
    model = F.base()
    names = F.taps(model,range(len(F.LAYERS)))
    model.graph.output.extend(onnx.helper.make_tensor_value_info(n,onnx.TensorProto.FLOAT,["batch",F.ROWS,384])
                              for n in names)
    net = F.session(model)
    for part in sys.argv[1:]:
        capture(net,names,part)
