"""Development-only regional readouts. Keep all verification splits sealed."""
import argparse
import hashlib
import json
import numpy as np
import soundfile as sf
from cuewise import runtime
from language_dev import BASE, FOLDER, NAMES, sha, model, variants
from regional_sources import DATA,CODES,verify,read


def rows(name):
    if name=="regional":
        for r in read("regional-dev"):
            folder=DATA/"regional-dev"
            verify(folder,r)
            x=sf.read(folder/r["file"],dtype="float32")[0]
            for kind,a in variants(x,int(r["sha"][:10],16),r["subset"]=="calibrate"):
                yield r["lang"],r["subset"],kind,a,"",-1
    elif name=="indic":
        folder=DATA/"indic-dev"
        for r in read("indic-dev"):
            if r["source_split"]!="train":
                raise ValueError("unexpected phone source")
            verify(folder,r)
            x=sf.read(folder/r["file"],dtype="float32")[0]
            group="dev" if int(r["voice"][:6],16)%5==0 else "calibrate"
            yield r["lang"],group,"phone",x,r["voice"],r["endpoint"]
    else:
        raise ValueError("unknown development source")


def generate(name,net):
    out=FOLDER/(name+".npz")
    if out.exists():
        raise FileExistsError(out)
    silence=runtime.features(np.zeros(0,"f"))
    features=[]
    index=[]
    for code,group,kind,x,voice,y in rows(name):
        result=net.run([*NAMES,"end_of_turn","will_continue","sentence_complete","phone_line","noise","speaking_rate"],
                       {"input_features":runtime.features(x),"agent_features":silence})
        features.append([a.reshape(-1) for a in result[:3]]+
                        [v.reshape(-1) for layer in result[3:len(NAMES)] for v in (layer.mean(1),layer.std(1))])
        index.append([list(CODES).index(code),group,kind,hashlib.sha256(x.tobytes()).hexdigest(),voice,y,
                      *[o.item() for o in result[len(NAMES):]]])
        if len(index)%512==0:
            print(name,len(index),flush=True)
    data={f"x{i}":np.stack(v) for i,v in enumerate(zip(*features))}
    if any(not np.isfinite(v).all() for v in data.values()):
        raise ValueError("invalid features")
    code,group,kind,digest,voice,labels,*side=zip(*index)
    with out.open("xb") as f:
        np.savez_compressed(f,y=code,kind=kind,hash=digest,group=group,voice=voice,endpoint=labels,side=side,**data)
    with out.with_suffix(".json").open("x") as f:
        json.dump(dict(base=sha(BASE),features=sha(out),rows=len(index),code=sha(__file__),
                  source=sha("eval/language_dev.py"),names=NAMES),f,indent=2)
    print("complete",name,len(index),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("names",nargs="+",choices=("regional","indic"))
    net=model()
    for name in p.parse_args().names:
        generate(name,net)
