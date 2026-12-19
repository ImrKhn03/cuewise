"""One experimental Full graph with conservative language, intent and echo edits."""
import json
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper as nh

from . import wide_accent as A, wide_deadlines as D, wide_pairs as P, wide_build as B
from .integrity import sha

OUT = B.OUT.parent/"paired-development"
MODEL = OUT/"cuewise-full.onnx"
BASE = "2be4dc0d5dfe0546cd846fe084a4a1ee2a172c7222e7e232b29370c859627cf1"


def weights():
    if sha(B.MODEL) != BASE:
        raise ValueError("wrong development parent")
    plan = D.I.PLAN
    lang = B.fitted(A.OUT, code=A.__file__, parent=A.G.PATH, plan=plan)
    live = B.fitted(D.OUT, code=D.__file__, parent=D.M.OUTPUT, plan=plan, echo=D.M.ECHO)["w"]
    acoustic = B.fitted(P.OUT, code=P.__file__, parent=D.M.ECHO, plan=plan)
    cfg = json.loads(P.OUT.with_suffix(".json").read_text())["settings"]
    return lang,live,(acoustic,cfg)


def project(graph, previous, updated):
    if updated.shape != previous.shape or updated.shape != (D.I.T.LENGTH+1,2):
        raise ValueError("wrong projection dimensions")
    for key,row in (("weight",slice(None,-1)), ("bias",-1)):
        name = "overlap.scores."+key
        fixed = nh.to_array(next(v for v in graph.initializer if v.name==name))[...,:2]
        B.replace(graph,name,np.concatenate((fixed,previous[row]),axis=-1),
                  np.concatenate((fixed,updated[row]),axis=-1))


def assemble():
    lang,live,(acoustic,cfg) = weights()
    model = onnx.load(B.MODEL)
    g = model.graph
    with np.load(A.G.PATH) as f:
        n = B.S.shipped()["A"].shape[1]
        for key in ("A","b"):
            np.testing.assert_array_equal(f[key][..., :n],lang[key][..., :n])
        if float(lang["prior"]) or not np.array_equal(lang["order"],f["order"]):
            raise ValueError("different label layout")
        for key,name in B.S.NAMES.items():
            B.replace(g,name,f[key],lang[key])

    with np.load(D.M.OUTPUT) as f:
        project(B.branch(g,"overlap.select"),f["w"],live)
    old,prev = D.M.echo()
    arm = B.branch(g,"echo.choose")
    for key in old:
        B.replace(arm,"wave."+key,old[key],acoustic[key])
    for key,suffix in B.CONFIG.items():
        B.replace(arm,"acoustic."+suffix,prev[key],cfg[key])
    meta = {v.key:v.value for v in model.metadata_props}
    meta["cuewise.experimental"] = "full-v0.9.8-paired-development"
    onnx.helper.set_model_props(model,meta)
    onnx.checker.check_model(model,full_check=True)
    return model


def build():
    m = assemble()
    OUT.mkdir(parents=True,exist_ok=True)
    B.publish(MODEL,m.SerializeToString())
    manifest = dict(parent=BASE,graph=sha(MODEL),builder=sha(__file__),
                    weights={str(p):sha(p) for p in (A.OUT,D.OUT,P.OUT)},
                    outputs=[v.name for v in m.graph.output])
    B.publish(OUT/"build.json",json.dumps(manifest,indent=2).encode())
    print(MODEL,manifest["graph"])


if __name__=="__main__":
    build()
