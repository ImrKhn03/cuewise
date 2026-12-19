"""Assemble the single-file Full voice model from the recorded readouts."""
from pathlib import Path
import json
import onnx
import numpy as np

from . import (live_build,live_choice,live_fast,live_ops,indic_build,indic_select,
               echo_select,regional_build as B,overlap_transport as overlap)
from .integrity import sha

WORK=overlap.T.WORK
TRANSFER=WORK/"transfer"
OUT=WORK/"candidate"
MODEL=OUT/"cuewise-full.onnx"
FIXED=TRANSFER/"fixed.npz"


def build(*,fast=True,strided=True):
    B.verified()
    m=onnx.load(B.STAGE,load_external_data=False)
    if fast:
        live_fast.optimize(m,strided=strided)
    indic_build.attach(m,indic_select.read())
    live=live_choice.read()
    fixed=live_choice.read(FIXED)
    with np.load(WORK/"live/room.npz") as f:
        room=dict(f)
    live_build.attach(m,room,*echo_select.read(),fixed,live)
    parent=onnx.load(B.R.BASE,load_external_data=False)
    names=lambda graph:[k.name for k in graph.graph.output]
    if names(parent)!=names(m) or len(names(m))!=11 or len(B.CODES)!=48:
        raise ValueError("unexpected outputs")
    meta={v.key:v.value for v in m.metadata_props}
    if meta.get("cuewise.window_seconds")!="8" or meta.get("cuewise.languages")!=",".join(B.CODES):
        raise ValueError("changed context or language order")
    return m


def export():
    m=build()
    OUT.mkdir(exist_ok=True)
    files=[__file__,B.__file__,live_build.__file__,live_ops.__file__,indic_build.__file__,live_fast.__file__,
           B.STAGE,B.MANIFEST,B.CHOICE,WORK/"live/room.npz",
           *[TRANSFER/(key+"."+ext) for key in ("fixed","live","indic","echo") for ext in ("npz","json")]]
    with MODEL.open("xb") as f:
        f.write(m.SerializeToString())
    record=dict(model=sha(MODEL),parent=sha(B.R.BASE),stage=sha(B.STAGE),size=MODEL.stat().st_size,
                inputs={str(f):sha(f) for f in files},heads=[o.name for o in m.graph.output],codes=list(B.CODES))
    with (OUT/"build.json").open("x") as f:
        json.dump(record,f,indent=2)
    print("built",MODEL,record["model"],record["size"])


if __name__=="__main__":
    export()
