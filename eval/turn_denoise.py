"""Development-only test of turn evidence after noise reduction.

Use one 8 s caller window ending at the first read, zero padding and no
future speech. DeepFilterNet3 is an offline probe, never a runtime dependency.
Refer to the pinned upstream DeepFilterNet/df/deepfilternet3.py and
multiframe.py for the five complex taps and high band mask.
"""
from collections import defaultdict
from hashlib import sha256
import json
import tarfile
import time
import numpy as np
import onnxruntime as ort
import soundfile as sf

from cuewise import Cuewise, runtime
from cuewise.suppression import NoiseSuppression
from model import noise_teacher as T, turn_release_build as B
from model.integrity import sha
import turn_value as V

OUT = V.R.OUT.parent/"denoise"
NOISE = ("fan","hiss","motor")


def taps(spec, coefficients):
    """Filter the original low frequencies. The central tap aligns to this frame."""
    if coefficients.shape!=(len(spec),96,10):
        raise ValueError("unexpected coefficient layout")
    z = coefficients[...,::2]+1j*coefficients[...,1::2]
    context = np.lib.stride_tricks.sliding_window_view(np.pad(spec[:,:96],((2,2),(0,0))),5,axis=0)
    return (context*z).sum(axis=-1)


def synthesis(spec, window):
    frames = np.fft.irfft(spec,n=960)*960*window
    return (frames[:-1,480:]+frames[1:,:480]).reshape(-1)


class DeepFilter(T.Teacher):
    def __init__(self):
        super().__init__()
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 1
        opt.inter_op_num_threads = 1
        opt.log_severity_level = 3
        with tarfile.open(T.ARCHIVE) as archive:
            data = archive.extractfile("tmp/export/df_dec.onnx").read()
        self.filter = ort.InferenceSession(data,opt,providers=["CPUExecutionProvider"])

    def enhance(self, pcm):
        if pcm.ndim!=1 or not len(pcm) or not np.isfinite(pcm).all():
            raise ValueError("expected finite mono speech")
        # Offline conversion of this completed prefix. Include a half-frame
        # on the left for overlap-add and two frames of zeros for lookahead.
        pad = 160+(-len(pcm))%160
        x = np.pad(pcm,(160,pad))
        freq = np.fft.rfft(x)
        freq[-1] *= .5
        hi = np.fft.irfft(freq,n=3*len(x))*3
        frames = np.lib.stride_tricks.sliding_window_view(hi,960)[::480]
        spec = np.fft.rfft(frames*self.window)/960
        idx = np.r_[0,np.cumsum(self.widths)[:-1]]
        erb = 10*np.log10(np.add.reduceat(abs(spec)**2,idx,axis=1)/self.widths+1e-10)
        low = spec[:,:96].copy()
        mean = np.linspace(-60,-90,32)
        norm = np.linspace(.001,.0001,96)
        for row,z in zip(erb,low,strict=True):
            mean = .99*mean+.01*row
            norm = .99*norm+.01*abs(z)
            row[:] = (row-mean)/40
            z /= np.sqrt(norm)
        def shifted(x):
            return np.pad(x[2:],((0,2),(0,0))).astype("f")
        features = dict(feat_erb=shifted(erb)[None,None],
                        feat_spec=np.stack([shifted(low.real),shifted(low.imag)])[None])
        encoded = dict(zip([o.name for o in self.encoder.get_outputs()],
                           self.encoder.run(None,features),strict=True))
        def decode(net):
            return net.run(None,{k.name:encoded[k.name] for k in net.get_inputs()})[0][0]
        mask = decode(self.decoder)[0]
        filtered = spec*mask[:,self.band]
        filtered[:,:96] = taps(spec,decode(self.filter))
        enhanced = synthesis(filtered,self.window)
        # Band limit to the 16 kHz destination before decimating.
        n = len(enhanced)//3
        z = np.fft.rfft(enhanced)[:n//2+1]/3
        z[-1] = 2*z[-1].real
        result = np.fft.irfft(z,n=n)[:len(pcm)].astype("f")
        if len(result)!=len(pcm) or not np.isfinite(result).all():
            raise ValueError("invalid reconstruction")
        return result


def suppress(model,x):
    stream = NoiseSuppression(model)
    pcm = np.clip(np.rint(x*32768),-32768,32767).astype("<i2")
    aligned = np.pad(pcm,(0,(-len(x))%512))
    out = b"".join(stream.push(frame.tobytes())[0] for frame in aligned.reshape(-1,512))
    return np.frombuffer(out+stream.finish(),"<i2")[128:128+len(x)].astype("f")/32768.


def mix(x,kind,rng):
    t = np.arange(len(x))/16000
    y = rng.normal(size=len(x))
    if kind=="fan":
        y = np.fft.irfft(np.fft.rfft(y)/(1+(np.fft.rfftfreq(len(x),1/16000)/700)**2))
    elif kind=="motor":
        f = rng.uniform(90,225)
        y = .3*y+np.sin(2*np.pi*f*t)+.4*np.sin(4*np.pi*f*t)
    elif kind!="hiss":
        raise ValueError(kind)
    y *= 10**(-5/20)*np.linalg.norm(x)/np.linalg.norm(y)
    return (x+y).astype("f")


def samples(name):
    # Reference endpoints from the adaptive clock. Balance both labels and
    # assign noise independently of model scores. No selection by correctness.
    groups = defaultdict(list)
    for i,(path,rows) in enumerate(V.R.tracks(name).items()):
        events,_ = V.R.read(name,i,path)
        times = [r["decision_time"]*1000 for r in rows]
        for k,j in V.V.match(times,events[:,0]).items():
            stop = int(events[j,0])+224
            ms = stop-times[k]
            pause = rows[k].get("pause_s")
            if stop<8000 or ms<0 or (pause is not None and ms>=1000*pause):
                continue
            digest = sha256(str(rows[k]["id"]).encode()).hexdigest()
            groups[rows[k]["end_of_turn"]].append((digest,path,stop))
    for label in (False,True):
        if len(groups[label])<24:
            raise ValueError("not enough development calls")
        for i,(key,path,stop) in enumerate(sorted(groups[label])[:24]):
            x,rate = sf.read(path,start=stop*16-128000,frames=128000,dtype="int16")
            if rate!=16000 or x.shape!=(128000,):
                raise ValueError("wrong track")
            yield key,x.astype("f")/32768.,label,NOISE[i%3]


def summary(rows):
    table = {}
    end = np.array([r["end"] for r in rows])
    for k in rows[0]["finish"]:
        score = np.array([r["finish"][k] for r in rows])
        decision = V.logit(score)+.224*3 >= V.logit(.81)
        table[k] = dict(correct=int(((score>=.5)==end).sum()),
                        finishes=int((decision&end).sum()),cuts=int((decision&~end).sum()),
                        auroc=round(float(V.P.auroc(score,end)),4))
    return table


def run():
    ort.set_default_logger_severity(3)
    if sha(B.SOURCE)!=B.PARENT:
        raise ValueError("changed baseline")
    model = Cuewise.load(B.SOURCE,threads=3)
    net = DeepFilter()
    OUT.mkdir(exist_ok=True)
    allrows = []
    info = dict(source=sha(__file__),model=B.PARENT,teacher=T.HASH,revision=T.REV,sets={})
    for name in V.P.FIT:
        rows = []
        for key,x,label,kind in samples(name):
            noisy = mix(x,kind,np.random.default_rng(int(key[:16],16)))
            signals = {}
            for prefix,v in [("clean",x),("noisy",noisy)]:
                signals[prefix] = v
                signals[prefix+"_full"] = suppress(model,v)
                signals[prefix+"_df3"] = net.enhance(v)
            scores = {k:model.probabilities(y)["end_of_turn"] for k,y in signals.items()}
            gains = {k:float(20*np.log10(np.linalg.norm(noisy-x)/np.linalg.norm(signals["noisy_"+k]-x)))
                     for k in ("full","df3")}
            rows.append(dict(id=key,end=label,noise=kind,finish=scores,gain=gains))
            if len(rows)%12==0:
                print(name,len(rows),flush=True)
        info["sets"][name] = summary(rows)
        allrows.extend(rows)
    info["pooled"] = summary(allrows)
    info["median_gain_db"] = {kind:{k:float(np.median([r["gain"][k] for r in allrows if r["noise"]==kind]))
                                   for k in ("full","df3")} for kind in NOISE}
    print(info["pooled"],info["median_gain_db"])
    with (OUT/"result.json").open("x") as file:
        json.dump(dict(**info,rows=allrows),file,indent=2,allow_nan=False)


if __name__=="__main__":
    run()
