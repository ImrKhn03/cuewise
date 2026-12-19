"""Compare both ONNX filters once on matched fresh tapes, including speech-only controls."""
from collections import Counter,defaultdict
import json
import numpy as np
import onnxruntime as ort

from cuewise import Cuewise,privacy
from model import digit_export as E
from model.integrity import sha
import digit_check as V
import digit_more as A

OUT = A.ROOT/"comparison.json"


def controls():
    # The same ordinary phrases, in isolation. Do not count them as new speakers.
    phrases = defaultdict(list)
    for row,x in A.load("probe"):
        if not row["positive"]:
            phrases[row["lang"]].append(x)
    for lang,rows in phrases.items():
        x = np.concatenate([np.pad(r,(0,1600)) for r in rows])
        yield lang,x,np.zeros(len(x),"i1")


def summary(c):
    measures = {}
    for value,total in (("fully_muted","digit_runs"),("exposed","digit_samples"),("false_mutes","speech_samples")):
        if c[total]:
            measures[value] = round(c[value]/c[total],6)
    return measures


def evaluate():
    if OUT.exists():
        raise FileExistsError(OUT)
    ort.set_default_logger_severity(3)
    parent = json.loads((V.M.OUT/"probe.json").read_text())
    new = json.loads((A.ROOT/"build.json").read_text())
    paths = {"v1":V.M.MODEL,"v2":E.MODEL}
    hashes = {k:sha(p) for k,p in paths.items()}
    if hashes!={"v1":parent["graph"],"v2":new["graph"]} or E.assemble().SerializeToString()!=E.MODEL.read_bytes():
        raise ValueError("models changed")
    models = {k:Cuewise.load(p,threads=4) for k,p in paths.items()}
    parity = V.parity(models["v2"])
    print("original output parity",parity,flush=True)
    report = dict(models=hashes,code=sha(__file__),client=sha(privacy.__file__),checks=sha(V.__file__),
                  fixtures=sha(A.ROOT/"fixtures.json"),parity=parity,sets={})
    times = defaultdict(list)
    for name,tapes in (("mixed",A.tapes("probe")),("speech_only",controls())):
        lang_scores = {k:defaultdict(Counter) for k in models}
        sums = {k:Counter() for k in models}
        for i,(lang,x,y) in enumerate(tapes):
            for k in list(models)[::(-1 if i%2 else 1)]:
                output,ms = V.transmit(models[k],x,False)
                times[k].extend(ms)
                c = V.assess(x,y,output)
                if c["digit_runs"]!=(2 if name=="mixed" else 0):
                    raise ValueError("wrong segment count")
                lang_scores[k][lang].update(c)
                sums[k].update(c)
            if i%5==4:
                print(name,i+1,flush=True)
        report["sets"][name] = {k:dict(counts=sums[k],rates=summary(sums[k]),languages=lang_scores[k])
                                for k in models}
        print(name,{k:(sums[k]["fully_muted"],summary(sums[k])) for k in models},flush=True)
    report["timing"] = {}
    for k,model in models.items():
        stream = privacy.DigitPreview(model)
        pcm = np.arange(32000,dtype="<i2")
        forced,_ = V.transmit(model,pcm,True)
        if forced.any():
            raise ValueError("forced mute failed")
        report["timing"][k] = dict(first_input_ms=stream.block_samples/8,reads=len(times[k]),
                                   processing_ms=np.percentile(times[k],[50,95]).tolist())
    print(report["timing"])
    with OUT.open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)


if __name__=="__main__":
    evaluate()
