"""Recheck frozen donor on echo-suppressed microphone signals and a known onset."""
import json
import numpy as np
import onnxruntime as ort
from cuewise._intent import residual
from intent_screen import groups, mixes
from model.intent_copy import WORK, donor, window, sha
from model.integrity import dataset_key
from model.full_records import ROOT


def main():
    info=json.loads((WORK/"screen.json").read_text())
    if sha(WORK/"intent.npz")!=info["cache"] or sha("eval/intent_screen.py")!=info["code"]:
        raise ValueError("stale audio")
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=1
    net=ort.InferenceSession(donor().SerializeToString(),opts,providers=["CPUExecutionProvider"])
    variants={"filtered":{}, "onset":{}, "both":{}}
    with np.load(WORK/"intent.npz",allow_pickle=False) as base:
        for name,rows in groups().items():
            if dataset_key(rows,ROOT,paired=name!="play")!=info["inputs"][name]:
                raise ValueError("changed recordings")
            for kind in (("room",) if name=="play" else ("partner","dev")):
                key=name+"_"+kind
                old=base[key]
                for d in variants.values():
                    d[key]=old.copy()
                for i,(mic,ref,y) in enumerate(mixes(rows,kind)):
                    if y!=old[i,0]:
                        raise ValueError("changed event")
                    filtered=residual(mic,ref)
                    for d,a in zip(variants.values(),(filtered,mic[-8000:],filtered[-8000:])):
                        d[key][i,6:]=net.run(None,{"chunk":window(a)})[0].reshape(-1)
                print(key,flush=True)
    result=dict(code=sha(__file__),filter=sha("python/cuewise/_intent.py"),screen=sha(WORK/"screen.json"),files={})
    for name,d in variants.items():
        path=WORK/(name+".npz")
        with path.open("xb") as f:
            np.savez(f,**d)
        result["files"][name]=sha(path)
    with (WORK/"clean.json").open("x") as f:
        json.dump(result,f,indent=2)


if __name__=="__main__":
    main()
