"""Local wall-clock check for the audio filter. No microphone, provider or network."""
import json
import time
import numpy as np
import onnxruntime as ort

from cuewise import Cuewise,privacy
from model.digit_export import MODEL
from model.integrity import sha
from digit_more import ROOT,tapes

RATE = 16000
SAMPLES = 512


def paced(engine,pcm):
    stream = privacy.DigitPreview(engine)
    block = stream.block_samples
    assert block%SAMPLES==0
    step = 2*SAMPLES
    elapsed,delay,backlog,arrivals = [],[],[],[]
    sent = 0
    t0 = time.perf_counter()
    for k in range(0,len(pcm),step):
        part = pcm[k:k+step]
        deadline = t0+(k+len(part))/(2*RATE)
        wait = deadline-time.perf_counter()
        if wait>0:
            time.sleep(wait)
        t = time.perf_counter()
        out = stream.push(part)
        end = time.perf_counter()
        backlog.append(max(0.,t-deadline)*1000)
        if out:
            if len(out)!=block*2:
                raise ValueError("unexpected buffer length")
            # Time from the last captured sample of this output block until
            # its matching filtered packet reached a simulated local sink.
            sent += len(out)
            elapsed.append((end-t)*1000)
            delay.append((end-t0-sent/(2*RATE))*1000)
            arrivals.append((end-t0)*1000)
    tail = stream.finish()
    if sent+len(tail)!=len(pcm) or any(tail):
        raise ValueError("tail error")
    def stats(values):
        return dict(zip(("median","p95","max"),np.percentile(values,[50,95,100]).round(3).tolist()))
    return dict(seconds=len(pcm)/(RATE*2),blocks=len(arrivals),first_ms=round(arrivals[0],3),
                processing_ms=stats(elapsed),queue_ms=stats(backlog),last_sample_to_output_ms=stats(delay),
                over_budget=int(np.sum(np.array(elapsed)>block/RATE*1000)))


def run():
    ort.set_default_logger_severity(3)
    # Use fitting voices solely for timing. No probe labels inform runtime settings.
    x = np.concatenate([pcm for _,pcm,_ in tapes("fit")])[:SAMPLES*375].tobytes()
    report = dict(graph=sha(MODEL),code=sha(__file__),stream=sha(privacy.__file__),results={})
    for threads in (4,1,2):
        model = Cuewise.load(MODEL,threads=threads)
        warm = privacy.DigitPreview(model)
        warm.push(x[:warm.block_bytes*3])
        warm.close()
        row = paced(model,x)
        print(threads,row,flush=True)
        report["results"][str(threads)] = row
        del warm,model
    with (ROOT/"paced.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)


if __name__=="__main__":
    run()
