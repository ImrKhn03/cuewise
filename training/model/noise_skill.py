"""Fit a bounded 16 kHz spectral gain projection without changing any existing head."""
import json
from pathlib import Path
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh
import soundfile as sf

from cuewise import suppression as S
from . import noise_teacher as T, wide_repair as R
from .integrity import sha

OUT = R.OUT.parent/"room-filter"
MODEL = OUT/"cuewise-full.onnx"
PARENT = "33b9fcc48c2fb4391d45edd3ef36b898abc367be6d6936353fbf03552c9aee9a"
DATA = Path("training/data")
TRAIN = DATA/"manifests/open_yap/train.jsonl"
CLIP = 512*125
BINS = 129
BASIS = S.BASIS
KERNEL = np.eye(BINS,dtype="f")
KERNEL += .5*(np.eye(BINS,k=1)+np.eye(BINS,k=-1))
KERNEL /= KERNEL.sum(0)


def signals(split):
    # Keep all tracks from a conversation group in one partition.
    with TRAIN.open() as f:
        tracks = {(e["session"],e["speaker"]):e for e in map(json.loads,f)}
    groups = sorted({e["group"] for e in tracks.values()})
    ids = {k:{e["speaker_global"] for e in tracks.values() if e["group"]==k} for k in groups}
    if len(groups)!=3 or sum(map(len,ids.values()))!=len(set.union(*ids.values())):
        raise ValueError("overlapping voices or unexpected group count")
    target = groups[("fit","calibrate","check").index(split)]
    for key,e in sorted(tracks.items()):
        if e["group"]!=target:
            continue
        if e["split"]!="train" or e["audio_kind"]!="own_track":
            raise ValueError("unexpected speech source")
        words = json.loads((DATA/"open_yap/sessions"/(key[0]+".json")).read_text())[
            "transcripts"][key[1].lower()]["words"]
        for t in range(90,min(int(sf.info(DATA/e["audio_path"]).duration)-4,600),4):
            if sum(t<=v["start"]<t+4 for v in words)<5:
                continue
            x,sr = sf.read(DATA/e["audio_path"],start=16000*t,frames=CLIP,dtype="float32")
            if sr!=16000 or x.shape!=(CLIP,):
                raise ValueError("expected mono 16 kHz speech")
            if np.sqrt(np.mean(x*x))>.002 and np.mean(abs(x)>.999)<.01:
                yield x/np.sqrt(np.mean(x*x))
                break
        else:
            raise ValueError("no usable speech")


def mixes(split):
    rng = np.random.default_rng({"fit":307,"calibrate":308,"check":309}[split])
    t = np.arange(CLIP)/16000
    for i,x in enumerate(signals(split)):
        for name in ("fan","hiss","motor","clean"):
            n = rng.normal(size=CLIP)
            if name=="fan":
                n = np.fft.irfft(np.fft.rfft(n)/(1+(np.fft.rfftfreq(CLIP,1/16000)/700)**2))
            if name=="motor":
                f = rng.uniform(90,225)
                n = .3*n+np.sin(2*np.pi*f*t)+.4*np.sin(4*np.pi*f*t)
            db = (0,5,10)[i%3]
            n *= 10**(-db/20)/np.sqrt(np.mean(n*n))
            if name=="clean":
                n.fill(0)
            amp = min(10**((-24 if i%2 else -39)/20),.95/np.max(abs(x+n)))
            yield name,(amp*x).astype("f"),(amp*n).astype("f")


def analysis(x):
    s = S.Spectrum()
    spec,power,floor = zip(*(s.step(p) for p in x.reshape(-1,S.PACKET)))
    return np.vstack(spec),np.vstack(power),np.repeat(floor,4,axis=0)


def solve():
    teacher = T.Teacher()
    gram = np.zeros((10,10))
    rhs = np.zeros((10,2))
    n = 0
    for name,x,noise in mixes("fit"):
        _,power,floor = analysis(x+noise)
        _,a,_ = analysis(x)
        _,b,_ = analysis(noise)
        gain = np.sqrt(a/(a+b+1e-12))
        ref = teacher.predict(x+noise)
        if name=="clean":
            gain.fill(1.)
            ref.fill(1.)
        target = np.stack((gain,ref),axis=-1).reshape(-1,2)
        z = S.features(power,floor).reshape(-1,9).astype("d")
        z = np.column_stack((z,np.ones(len(z))))
        weight = np.sqrt(power.ravel()+1e-10)
        weight /= weight.sum()
        gram += (z.T*weight)@z
        rhs += (z.T*weight)@target
        n += 1
    reg = np.eye(10)*.0002*n
    reg[-1,-1] = 0
    weights = np.linalg.solve(gram+reg,rhs)
    return weights,n


def synth(spec,gain):
    rows = np.fft.irfft(spec*gain)*S.WINDOW
    return (rows[1:,:128]+rows[:-1,128:]).ravel()


def select(weights):
    # Same projection size for direct supervision and all teacher blends.
    choices = (0.,.15,.35,.6,1.)
    candidates = weights@np.array([[1-c,c] for c in choices]).T
    results = {k:[] for k in ("fan","hiss","motor","clean")}
    for name,x,n in mixes("calibrate"):
        spec,p,f = analysis(x+n)
        g = np.clip(S.features(p,f)@candidates[:-1]+candidates[-1],.12,1)
        err = [np.mean((synth(spec,v)-x[:-128])**2)/np.mean(x[:-128]**2) for v in g.transpose(2,0,1)]
        results[name].append(err)
    metrics = {k:np.mean(v,axis=0) for k,v in results.items()}
    cost = sum(metrics[k] for k in ("fan","hiss","motor"))/3+2*metrics["clean"]
    j = int(cost.argmin())
    return candidates[:,j].astype("f"),dict(blends=choices,cost=cost.tolist(),chosen=choices[j],
                                             error={k:v.tolist() for k,v in metrics.items()})


def assemble(w):
    if sha(R.MODEL)!=PARENT or w.shape!=(10,) or not np.isfinite(w).all():
        raise ValueError("unexpected parent or weights")
    model = onnx.load(R.MODEL)
    g = model.graph
    def const(key,x):
        g.initializer.append(nh.from_array(np.asarray(x,dtype="f"),key))
        return key
    def op(key,kind,*args,**kwargs):
        g.node.append(h.make_node(kind,list(args),[key],**kwargs))
        return key
    for key,shape in (("noise_power",(4,BINS)),("noise_floor",(BINS,))):
        g.input.append(h.make_tensor_value_info(key,onnx.TensorProto.FLOAT,shape))
        const(key,np.zeros(shape))
    floor = op("ns.floor","Add","noise_floor",const("ns.eps",1e-9))
    ratio = op("ns.ratio","Div","noise_power",floor)
    feats = []
    for i,c in enumerate(BASIS):
        den = op(f"ns.den{i}","Add",ratio,const(f"ns.c{i}",c))
        feats.append(op(f"ns.r{i}","Div",ratio,den))
    local = feats[1]
    frame = op("ns.frame","ReduceMean",local,axes=[1],keepdims=1)
    feats.extend([op("ns.local","MatMul",local,const("ns.kernel",KERNEL)),frame,
                  op("ns.context","Mul",local,frame)])
    energy = op("ns.energy","ReduceMean","noise_power",axes=[1],keepdims=1)
    noise = op("ns.noise","ReduceMean","noise_floor",axes=[0],keepdims=1)
    offset = op("ns.offset","Mul",noise,const("ns.factor",6.))
    den = op("ns.total","Add",op("ns.mix","Add",energy,offset),"ns.eps")
    broadband = op("ns.broad","Div",energy,den)
    feats.extend([broadband,op("ns.adjust","Mul",local,broadband)])
    value = const("ns.bias",w[-1])
    for i,feat in enumerate(feats):
        delta = op(f"ns.term{i}","Mul",feat,const(f"ns.w{i}",w[i]))
        value = op(f"ns.sum{i}","Add",value,delta)
    op("noise_gain","Clip",value,const("ns.min",.12),const("ns.max",1.))
    g.output.append(h.make_tensor_value_info("noise_gain",onnx.TensorProto.FLOAT,[4,BINS]))
    meta = {p.key:p.value for p in model.metadata_props}
    meta.update({"cuewise.suppression":S.LAYOUT,"cuewise.noise_weights":json.dumps(w.tolist()),
                 "cuewise.experimental":"full-v0.9.8-room-filter"})
    h.set_model_props(model,meta)
    onnx.checker.check_model(model,full_check=True)
    return model


def run():
    w,count = solve()
    coeff,cal = select(w)
    model = assemble(coeff)
    OUT.mkdir(parents=True,exist_ok=True)
    R.B.B.publish(MODEL,model.SerializeToString())
    report = dict(parent=PARENT,graph=sha(MODEL),fit=count,coeff=coeff.tolist(),calibration=cal,
                  code=sha(__file__),runtime=sha(S.__file__),teacher=sha(T.__file__),source=T.HASH,train=sha(TRAIN))
    R.B.B.publish(OUT/"build.json",json.dumps(report,indent=2,allow_nan=False).encode())
    print(report["graph"],count,cal["chosen"],cal["cost"])


if __name__=="__main__":
    run()
