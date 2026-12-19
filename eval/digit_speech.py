"""Evaluate the outgoing PCM on human speech without fitting or saving recordings."""
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

import numpy as np
import onnxruntime as ort
import soundfile as sf

from cuewise import Cuewise
import digit_check as V
from model import wide_repair as R
from model.integrity import sha

ROOT = R.OUT.parent/"speech-check"
ARCHIVE = ROOT/"fsdd.zip"
REV = "26eb9aaf76e81b692f806f9140c2d2777410d7a1"
DIGEST = "beaca4fb849cad13103b2cffba913b3d7fdb5f15222da4ddd07187b3c38a757a"
DATA = Path("training/data")
TRAIN = DATA/"manifests/open_yap/train.jsonl"
NUMBERS = set(("zero oh one two three four five six seven eight nine ten eleven twelve thirteen "
               "fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty "
               "sixty seventy eighty ninety hundred thousand million billion").split())


def digits():
    # Four independent runs per voice. No speaker changes inside a run.
    if sha(ARCHIVE)!=DIGEST:
        raise ValueError("unexpected Free Spoken Digit Dataset archive")
    rng = np.random.default_rng(20261219)
    prefix = f"free-spoken-digit-dataset-{REV}/recordings/"
    with zipfile.ZipFile(ARCHIVE) as z:
        names = [n[len(prefix):] for n in z.namelist() if n.startswith(prefix) and n.endswith(".wav")]
        voices = sorted({n.split("_")[1] for n in names})
        if len(names)!=3000 or len(voices)!=6:
            raise ValueError("unexpected digit corpus")
        for v,voice in enumerate(voices):
            for r,length in enumerate((4,6,4,6)):
                lead = 512*(r+1)
                samples = [np.zeros(lead,"<i2")]
                for i,digit in enumerate(rng.choice(10,length,replace=False)):
                    if i:
                        samples.append(np.zeros(800+320*r,"<i2"))
                    path = prefix+f"{digit}_{voice}_{r*10+i}.wav"
                    x,hz = sf.read(io.BytesIO(z.read(path)),dtype="int16")
                    if hz!=8000 or x.ndim!=1 or not x.any():
                        raise ValueError("bad isolated digit")
                    up = np.interp(np.arange(2*len(x))/2,np.arange(len(x)),x)
                    samples.append(np.rint(up).astype("<i2"))
                raw = np.concatenate(samples)
                labels = np.ones(len(raw),np.int8)
                labels[:lead] = -1
                yield v,raw,labels


def numeric(word):
    return bool(re.search(r"\d",word) or NUMBERS.intersection(re.findall("[a-z]+",word.lower())))


def controls():
    # One four-second window per train track. Choose by transcript before
    # looking at any scores. Only timed words contribute nonzero samples.
    with TRAIN.open() as f:
        tracks = {(e["session"],e["speaker"]):e for e in map(json.loads,f)}
    if len(tracks)!=30:
        raise ValueError("changed training set")
    voices = {}
    for (session,speaker),e in sorted(tracks.items()):
        if e["split"]!="train" or e["audio_kind"]!="own_track":
            raise ValueError("unexpected conversation split")
        data = json.loads((DATA/"open_yap/sessions"/(session+".json")).read_text())
        words = data["transcripts"][speaker.lower()]["words"]
        path = DATA/e["audio_path"]
        for t in range(2,int(sf.info(path).duration)-4,4):
            near = [w for w in words if w["end"]>t-.7 and w["start"]<t+4.7]
            inside = [w for w in near if w["start"]>=t and w["end"]<=t+4 and w["type"]=="word"]
            if len(inside)<8 or any(numeric(w["word"]) for w in near):
                continue
            x,hz = sf.read(path,start=t*16000,frames=64000,dtype="int16")
            if hz!=16000 or x.shape!=(64000,):
                raise ValueError("unexpected audio")
            labels = np.full(len(x),-1,np.int8)
            for w in inside:
                i,j = [round(16000*(w[k]-t)) for k in ("start","end")]
                labels[i:j] = 0
            if np.count_nonzero((labels==0)&(x!=0))<16000:
                continue
            yield voices.setdefault(e["speaker_global"],len(voices)),x,labels
            break
        else:
            raise ValueError("missing ordinary speech window")


def measure(engine, clips):
    digest = hashlib.sha256()
    total = Counter()
    voices = {}
    for v,x,y in clips:
        digest.update(x.tobytes())
        digest.update(y.tobytes())
        out,_ = V.transmit(engine,x,False)
        c = V.assess(x,y,out)
        c["clips"] = 1
        c["affected"] = int(c["false_mutes"]>0)
        total.update(c)
        voices.setdefault(v,Counter()).update(c)
    print(total,flush=True)
    return dict(total=dict(total),by_voice=voices,inputs=digest.hexdigest())


def run():
    ort.set_default_logger_severity(3)
    model = Cuewise.load(R.MODEL,threads=4)
    result = dict(graph=sha(R.MODEL),code=sha(__file__),archive=DIGEST,train=sha(TRAIN),
                  digits=measure(model,digits()),ordinary=measure(model,controls()))
    R.B.B.publish(R.OUT/"speech.json",json.dumps(result,indent=2).encode())


if __name__=="__main__":
    run()
