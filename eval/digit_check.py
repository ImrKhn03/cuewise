"""Untuned synthetic probe of outgoing samples, plus parity of the other 11 outputs."""
from collections import Counter
import json
import time
import numpy as np
import onnxruntime as ort
from cuewise import Cuewise,privacy
from model import digit_mask as M
from model.integrity import sha
from wide_fast_probe import inputs

F = M.F


def parity(engine):
    old = F.session(F.base())
    outputs = [o.name for o in old.get_outputs()]
    if engine._outputs!=outputs+["spoken_digit_score","masked_pcm"] or len(outputs)!=11:
        raise ValueError("graph signature changed")
    counts = 0
    for feed in inputs(32):
        a = old.run(None,feed)
        b = engine._session.run(None,feed)
        for name,x,y in zip(outputs,a,b[:11],strict=True):
            if x.shape!=y.shape or x.dtype!=y.dtype or x.tobytes()!=y.tobytes():
                raise ValueError("changed "+name)
        if b[12].any() or not np.isfinite(b[11]).all():
            raise ValueError("invalid default result")
        counts += 1
    return counts


def transmit(engine,x,force):
    # Simulate a sink receiving only output buffers. Add enough trailing
    # silence to exercise even the final speech block, without scoring the tail.
    stream = privacy.DigitPreview(engine)
    pcm = x.tobytes()+bytes(2*privacy.SIZE)
    sent = []
    elapsed = []
    for i in range(0,len(pcm),1024):
        start = time.perf_counter()
        packet = stream.push(pcm[i:i+1024],force_mute=force)
        if packet:
            elapsed.append((time.perf_counter()-start)*1000)
            sent.append(packet)
    payload = b"".join(sent)
    tail = stream.finish()
    if len(payload)<x.nbytes or len(payload)+len(tail)!=len(pcm) or any(tail):
        raise ValueError("incomplete masking or exposed tail")
    return np.frombuffer(payload,"<i2")[:len(x)],elapsed


def assess(x,y,out):
    if len(x)!=len(out) or np.any((out!=0)&(out!=x)):
        raise ValueError("misaligned output")
    # All non-zero samples inside each trimmed spoken-number utterance
    # must be removed for a whole sequence to count as suppressed.
    digits = y==1
    words = y==0
    starts = np.flatnonzero(np.diff(np.r_[False,digits,False].astype(int)))
    spans = starts.reshape(-1,2)
    return Counter(digit_runs=len(spans),fully_muted=sum(not out[i:j].any() for i,j in spans),
                   digit_samples=int((digits&(x!=0)).sum()),exposed=int((digits&(out!=0)).sum()),
                   speech_samples=int((words&(x!=0)).sum()),false_mutes=int((words&(x!=0)&(out==0)).sum()))


def run():
    ort.set_default_logger_severity(3)
    if M.assemble().SerializeToString()!=M.MODEL.read_bytes():
        raise ValueError("different build")
    model = Cuewise.load(M.MODEL,threads=4)
    count = parity(model)
    print("protected",count,flush=True)
    all_scores = Counter()
    result = {}
    times = []
    for lang,x,y in F.fixtures("probe"):
        out,elapsed = transmit(model,x,False)
        c = assess(x,y,out)
        if c["digit_runs"]!=2:
            raise ValueError("expected two sequences")
        all_scores.update(c)
        result[lang] = dict(c)
        times.extend(elapsed)
        print(lang,c["fully_muted"],"/2",round(c["exposed"]/c["digit_samples"],3),
              round(c["false_mutes"]/c["speech_samples"],3),flush=True)
    forced,_ = transmit(model,np.full(20160,772,"<i2"),True)
    if forced.any():
        raise ValueError("private packet exposed")
    summary = dict(graph=sha(M.MODEL),parent=F.PARENT_SHA,code=sha(__file__),builder=sha(M.__file__),
                   stream=sha(privacy.__file__),fixtures=sha(F.ROOT/"fixtures.json"),
                   parity=count,by_language=result,summary=dict(all_scores),forced_samples=len(forced),
                   reads=len(times),processing_ms=np.percentile(times,[50,95]).tolist())
    print(all_scores,len(times),summary["processing_ms"],flush=True)
    with (M.OUT/"probe.json").open("x") as f:
        json.dump(summary,f,indent=2)


if __name__=="__main__":
    run()
