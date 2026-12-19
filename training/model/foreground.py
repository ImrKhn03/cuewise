"""Fit a speech-presence readout on caller gain changes and competing sounds.

The encoder, onset detector and existing spectral filter are frozen. The fit
is a closed-form regression on causal measurements from the browser itself.
"""
import json
from pathlib import Path
import subprocess
import numpy as np
import onnx
from onnx import helper as h,numpy_helper as nh

import foreground_cases as C
import foreground_probe as P
from . import noise_skill as N
from .integrity import sha

SOURCE = Path("examples/mic_console/static/foreground.js")
OUT = N.OUT.parent/"foreground-periodic"
MODEL = OUT/"cuewise-full.onnx"
WIDTH = 40
NODE = """
import fs from 'node:fs';
import {PacketEvidence,WIDTH} from './examples/mic_console/static/foreground.js';
import {RoomGuard} from './examples/mic_console/static/realtime.js';
const length = Number(process.argv[1]), bytes = fs.readFileSync(0), stride = WIDTH+1;
const n = bytes.length/1024, output = new Float32Array(n*stride);
for(let i=0;i<n;i+=length) {
  const g=new RoomGuard(), meter=new PacketEvidence();
  for(let j=i;j<i+length;j++) {
    const mic = new Int16Array(bytes.buffer, bytes.byteOffset+1024*j,512);
    output.set(meter.step(mic),j*stride);
    const packet = {mic,playing:false};
    g.filter(packet);
    output[j*stride+WIDTH] = Number(packet.near);
  }
}
process.stdout.write(Buffer.from(output.buffer));
"""


def provenance():
    return {str(p):sha(p) for p in [C.INDEX,C.__file__,SOURCE,P.BROWSER,N.MODEL]}


def capture(part):
    if part not in ("fit","select"):
        raise ValueError("training and selection only")
    C.ROOT.mkdir(parents=True,exist_ok=True)
    path = C.ROOT/(part+"-periodic.npz")
    meta = path.with_suffix(".json")
    before = dict(sources=provenance(),capture="packet_evidence_v2")
    if path.is_file() and meta.is_file():
        if json.loads(meta.read_text())!=dict(before,digest=sha(path)):
            raise ValueError("stale measurements")
        with np.load(path,allow_pickle=False) as vals:
            return dict(vals)
    keys,x = [],[]
    for i,(code,items) in enumerate(C.batches(part)):
        pcm = b"".join(r.pcm.tobytes() for r in items)
        raw = subprocess.check_output(["node","--no-warnings","--input-type=module","-e",NODE,str(C.LENGTH)],input=pcm)
        values = np.frombuffer(raw,"<f4").reshape(len(items),C.LENGTH,WIDTH+1)
        if not np.isfinite(values).all():
            raise ValueError("invalid measurement")
        x.append(values)
        keys.extend((code,str(t.number),t.kind) for t in items)
        if (i+1)%12==0:
            print(part,i+1,flush=True)
    out = dict(values=np.concatenate(x),labels=np.asarray(keys))
    with path.open("xb") as f:
        np.savez(f,**out)
    meta.write_text(json.dumps(dict(before,digest=sha(path)),indent=2))
    return out


def features(x,center,inv):
    z = np.clip((x-center)*inv,-3.,3.)
    return np.concatenate((z,np.abs(z),z*z),axis=-1)


def examples(fit):
    x,k = fit["values"],fit["labels"][:,2]
    # Learn the energetic parts of each utterance only. The gate is already
    # preceded by the level check. Include some quiet context as a safeguard.
    rows = []
    for kind in (*C.KINDS,"anchor"):
        anchor = kind=="anchor"
        start,stop = (0,C.PREFIX) if anchor else (C.SECOND,C.SECOND+C.ACTIVE)
        use = (k=="near") if anchor else (k==kind)
        active = x[use,start:stop]
        level = active[:,:,0]
        target = kind in C.SPEECH or anchor
        if target:
            # Positive labels only for speech-dominated frames. Drop pauses
            # along with silent tails following short fragments.
            good = level>level.max(1,keepdims=True)-16.
            if kind=="short":
                good[:,10:] = False
        else:
            good = np.ones(level.shape,bool)
        weight = np.where(active[:,:,-1]>0,1.,.06)*good
        weight /= np.maximum(1e-10,weight.sum(1,keepdims=True))
        sel = weight>0
        rows.append((active[sel,:WIDTH],np.full(sel.sum(),float(target)),weight[sel],np.repeat(kind,sel.sum())))
    return [np.concatenate(a) for a in zip(*rows,strict=True)]


def bank(fit):
    x,y,w,kind = examples(fit)
    center = np.average(x,weights=w,axis=0)
    inv = 1/np.maximum(np.sqrt(np.average((x-center)**2,weights=w,axis=0)),.01)
    z = features(x,center,inv)
    coefs,specs = [],[]
    for soft,fan,ambient in ((1.,1.,1.),(4.,2.,1.),(2.,.3,4.),(6.,4.,2.)):
        mass = w*np.where(kind=="soft",soft,1.)*np.where(kind=="fan",fan,1.)
        mass *= np.where(np.isin(kind,["far","room"]),ambient,1.)
        mass /= mass.sum()
        mu = mass@z
        d = z-mu
        gram = (d.T*mass)@d
        rhs = d.T@(mass*y)
        bias = mass@y
        for size in (WIDTH,2*WIDTH,3*WIDTH):
            for ridge in (.0003,.003,.03,.3):
                coef = np.zeros(3*WIDTH)
                coef[:size] = np.linalg.solve(gram[:size,:size]+ridge*np.eye(size),rhs[:size])
                coefs.append(np.r_[coef,bias-mu@coef])
                specs.append(dict(soft=soft,fan=fan,ambient=ambient,size=size,ridge=ridge))
    return center,inv,np.column_stack(coefs),specs


def encode(center,inv,weights):
    linear,absolute,square = np.split(weights[:-1],3)
    return dict(layout="foreground_v2",center=center.astype("f").tolist(),inv=inv.astype("f").tolist(),
                linear=linear.astype("f").tolist(),abs=absolute.astype("f").tolist(),
                square=square.astype("f").tolist(),bias=float(np.float32(weights[-1])))


def select(fit,dev):
    center,inv,coefs,specs = bank(fit)
    rec = json.loads((C.ROOT/"select-before.json").read_text())
    if (rec["part"]!="select" or rec["graph"]!=P.EXPECTED or rec["source"]!=sha(C.__file__) or
            rec["control"]!=sha(P.CONTROL)):
        raise ValueError("wrong control replay")
    np.testing.assert_array_equal(dev["labels"],[[r["lang"],str(r["group"]),r["kind"]] for r in rec["rows"]])
    keys = dev["labels"][:,2]
    before = np.array([r["control"]["eligible"] for r in rec["rows"]],bool)
    # The fourth best admissible packet decides whether the turn can be
    # sent to transcription. Guard every eligible speech trial and anchor.
    def fourth(x):
        matrix = features(x[:,:,:WIDTH],center,inv)@coefs[:-1]+coefs[-1]
        return np.partition(np.where(x[:,:,-1,None]>0,matrix,-np.inf),-4,axis=1)[:,-4]
    pre = fourth(dev["values"][:,0:C.PREFIX])
    value = fourth(dev["values"][:,C.SECOND:])
    pos = np.isin(keys,C.SPEECH)
    edge = np.minimum(value[pos & before].min(0),pre[np.isfinite(pre[:,0])].min(0))
    # Keep a margin to reduce sensitivity to microphone-level variation.
    cuts = np.floor((edge-.02)*40)/40
    eligible = before[:,None] & (value>=cuts)
    if not (eligible[pos & before].all()):
        raise ValueError("caller eligibility lost")
    counts = {k:eligible[keys==k].sum(0) for k in C.KINDS}
    score = 2*counts["room"]+2*counts["far"]+counts["fan"]+counts["knock"]+counts["quiet"]
    j = int(score.argmin())
    chosen = coefs[:,j].copy()
    chosen[-1] -= cuts[j]
    return encode(center,inv,chosen),dict(**specs[j],cut=float(cuts[j]),
        counts={k:dict(before=int(before[keys==k].sum()),after=int(v[j])) for k,v in counts.items()})


def assemble(params):
    if sha(N.MODEL)!=P.EXPECTED:
        raise ValueError("changed parent")
    m = onnx.load(N.MODEL)
    g = m.graph
    def add(name,data):
        v = np.asarray(data,dtype="f")
        if not np.isfinite(v).all():
            raise ValueError("invalid tensor")
        g.initializer.append(nh.from_array(v,name))
        return name
    def op(name,kind,*args,**options):
        g.node.append(h.make_node(kind,list(args),[name],**options))
        return name
    name = "foreground_input"
    g.input.append(h.make_tensor_value_info(name,onnx.TensorProto.FLOAT,[1,WIDTH]))
    add(name,np.zeros((1,WIDTH)))
    diff = op("fg.delta","Sub",name,add("fg.center",params["center"]))
    normal = op("fg.standard","Mul",diff,add("fg.inv",params["inv"]))
    z = op("fg.z","Clip",normal,add("fg.lo",-3.),add("fg.hi",3.))
    joined = op("fg.basis","Concat",z,op("fg.abs","Abs",z),op("fg.square","Mul",z,z),axis=1)
    w = np.r_[params["linear"],params["abs"],params["square"]]
    op("foreground_score","Gemm",joined,add("fg.weight",w[:,None]),add("fg.bias",[params["bias"]]))
    g.output.append(h.make_tensor_value_info("foreground_score",onnx.TensorProto.FLOAT,[1,1]))
    meta = {v.key:v.value for v in m.metadata_props}
    meta.update({"cuewise.experimental":"full-v0.9.8-foreground","cuewise.foreground":json.dumps(params,allow_nan=False)})
    h.set_model_props(m,meta)
    onnx.checker.check_model(m,full_check=True)
    return m


def run():
    fit,dev = [capture(k) for k in ("fit","select")]
    params,chosen = select(fit,dev)
    print(chosen,flush=True)
    m = assemble(params)
    OUT.mkdir(exist_ok=True,parents=True)
    publish = N.R.B.B.publish
    publish(MODEL,m.SerializeToString())
    publish(OUT/"params.json",json.dumps(params,indent=2).encode())
    report = dict(graph=sha(MODEL),parent=sha(N.MODEL),code=sha(__file__),params=sha(OUT/"params.json"),
                  sources=provenance(),settings=chosen,control=sha(C.ROOT/"select-before.json"))
    publish(OUT/"build.json",json.dumps(report,indent=2,allow_nan=False).encode())
    print(MODEL,report["graph"])


if __name__=="__main__":
    run()
