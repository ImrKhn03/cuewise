"""Replay the exported suppression branch on separate Open Yap training speakers."""
import json
import time
from collections import defaultdict

import numpy as np
import onnxruntime as ort

from cuewise import Cuewise,runtime
from model import noise_skill as N
from model.integrity import sha
from wide_fast_probe import inputs

S = N.S


def parity(engine, coeff):
    parent = Cuewise.load(N.R.MODEL,threads=2)
    if engine._outputs!=parent._outputs+["noise_gain"]:
        raise ValueError("signature mismatch")
    rng = np.random.default_rng(20261219)
    error = 0
    for i,feed in enumerate(inputs(24)):
        before = parent._session.run(None,feed)
        p = rng.lognormal(-5,2,(4,129)).astype("f")
        floor = rng.lognormal(-6,2,129).astype("f")
        after = engine._session.run(None,dict(feed,noise_power=p,noise_floor=floor))
        for key,x,y in zip(parent._outputs,before,after[:-1],strict=True):
            if x.shape!=y.shape or x.dtype!=y.dtype or x.tobytes()!=y.tobytes():
                raise ValueError("changed "+key)
        expected = np.clip(S.features(p,floor)@coeff[:-1]+coeff[-1],.12,1)
        np.testing.assert_allclose(after[-1],expected,rtol=0,atol=2e-6)
        error = max(error,float(abs(after[-1]-expected).max()))
    return dict(windows=i+1,max_gain_error=error)


def pcm(raw):
    return np.clip(np.rint(raw*32768),-32768,32767).astype("<i2").tobytes()


def replay(engine,raw):
    stream = S.NoiseSuppression(engine)
    times,parts,refs = [],[],[]
    packet = pcm(raw)
    for i in range(0,len(packet),1024):
        block = packet[i:i+1024]
        start = time.perf_counter()
        out,ref = stream.push(block,block)
        times.append((time.perf_counter()-start)*1000)
        parts.append(out)
        refs.append(ref)
    if b"".join(refs)!=bytes(256)+packet[:-256]:
        raise ValueError("reference misaligned")
    y = b"".join(parts)+stream.finish()
    if any(y[:256]) or len(y)!=len(packet)+256:
        raise ValueError("bad tail")
    return runtime.to_float(y[256:]),times


def run():
    ort.set_default_logger_severity(3)
    build = json.loads((N.OUT/"build.json").read_text())
    coeff = np.array(build["coeff"],"f")
    if (sha(N.MODEL)!=build["graph"] or build["code"]!=sha(N.__file__) or
            build["runtime"]!=sha(S.__file__) or N.assemble(coeff).SerializeToString()!=N.MODEL.read_bytes()):
        raise ValueError("unverified graph")
    model = Cuewise.load(N.MODEL,threads=2)
    np.testing.assert_array_equal(coeff,S.NoiseSuppression(model).weights)
    checks = parity(model,coeff)
    groups = defaultdict(list)
    times = []
    for name,x,n in N.mixes("check"):
        y,t = replay(model,x+n)
        times.extend(t)
        ref = np.mean(n*n) if name!="clean" else np.mean(x*x)
        improvement = 10*np.log10(ref/max(1e-15,np.mean((x-y)**2)))
        groups[name].append(float(improvement))
    levels = {k:dict(n=len(v),median_db=float(np.median(v)),minimum_db=min(v),
                     metric="signal_to_distortion" if k=="clean" else "snr_gain",
                     improved=None if k=="clean" else sum(x>0 for x in v)) for k,v in groups.items()}
    report = dict(model=build["graph"],code=sha(__file__),parity=checks,levels=levels,
                  delay_ms=8,packets=len(times),processing_ms=np.percentile(times,[50,95,99]).tolist())
    print(report)
    with (N.OUT/"noise-check.json").open("w") as f:
        json.dump(report,f,indent=2,allow_nan=False)


if __name__=="__main__":
    run()
