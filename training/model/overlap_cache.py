"""Extract causal features from the v0.9.2 graph at caller onsets. No test access."""
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from cuewise import runtime
from .activity import EXTRA, FINAL, PLAN, WORK
from .full_records import records, ROOT, sample, guard, FLOOR
from .full_skills import clips
from .integrity import sha, dataset_key, fingerprint, SplitGuard

SIZES = {"duplex.features":166, "duplex.floor_logits":3, "history.skip":1}
NAMES = [*SIZES,"echo","barge_in"]


def eligible(rows):
    result = [r for r in rows if r.get("overlap_class") in ("backchannel","barge_in")
              and r.get("reaction_s",.5)==.5]
    if len(result) != len({(r["session"],r["speaker"],r["onset"]) for r in result}):
        raise ValueError("duplicate onset")
    if any(abs(r["onset"]+.5-r["audio_end"]) > .001 for r in result):
        raise ValueError("wrong window")
    return result


def groups():
    extra = eligible([json.loads(s) for s in EXTRA.read_text().splitlines()])
    g = {"train":sample(eligible(records("otospeech_280h","train")),1600),
         "extra":[r for s in sorted({r["session"] for r in extra})
                  for r in sample([v for v in extra if v["session"]==s],48)]}
    for n in FLOOR:
        g["train"] += sample(eligible(records(n,"train")),600)
        g[n] = sample(eligible(records(n)),10000)
    # Pure playback negatives discourage treating agent speech as an interruption.
    for split in ("train","val"):
        g["play_"+split] = sample([r for r in records("echo",split) if r["kind"]=="agent_alone"],400)
    return g


def model():
    if sha(FINAL) != json.loads(PLAN.read_text())["parent"]:
        raise ValueError("changed model")
    m = onnx.load(FINAL)
    for name, dim in SIZES.items():
        kind = onnx.TensorProto.BOOL if name == "history.skip" else onnx.TensorProto.FLOAT
        m.graph.output.append(onnx.helper.make_tensor_value_info(name,kind,["batch",dim]))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    return ort.InferenceSession(m.SerializeToString(),opts,providers=["CPUExecutionProvider"])


def identity(name,rows):
    files = [Path(__file__).with_name(k+".py") for k in ("full_skills","data","echo_data","echoed","augment")]
    return fingerprint(sha(FINAL),sha(PLAN),sha(__file__),sha(runtime.__file__),ort.__version__,
                       sha(runtime.compute_whisper_log_mel_features.__code__.co_filename),[sha(f) for f in files],
                       name,dataset_key(rows,ROOT,paired=not name.startswith("play_")))


def read(name,rows):
    p=WORK/(name+".npz")
    if sha(p)!=p.with_suffix(".sha256").read_text():
        raise ValueError("changed cache")
    with np.load(p,allow_pickle=False) as f:
        if f["key"].item()!=identity(name,rows):
            raise ValueError("stale overlap data")
        return {k:f[k] for k in f.files if k!="key"}


def main():
    data = groups()
    dev = [r for n,g in data.items() if n not in ("train","play_train") for r in g]
    held = eligible(records("otospeech_280h"))
    guard(dev + held).check_rows(data["train"]+data["play_train"])
    SplitGuard(held).check_rows(dev)
    net = model()
    for name,rows in data.items():
        p=WORK/(name+".npz")
        if p.exists():
            read(name,rows)
            continue
        print(name,len(rows),flush=True)
        playback = name.startswith("play_")
        results=[]
        for i,(mic,ref,y) in enumerate(clips("echo" if playback else "floor_dense_mixed",rows)):
            x = runtime.features(mic)
            d,z,skip,e,b = net.run(NAMES,{"input_features":x,"agent_features":runtime.features(ref)})
            results.append([d[0],z[0],skip.item(),e.item(),b.item(),bool(y and not playback),x[0,:,-101:-1]])
            if (i+1)%400==0:
                print(name,i+1,flush=True)
        arrays = {k:np.stack(v) for k,v in zip(("features","z","skip","echo","barge","y","mel"),zip(*results))}
        with p.open("xb") as f:
            np.savez(f,key=identity(name,rows),**arrays)
        p.with_suffix(".sha256").write_text(sha(p))


if __name__ == "__main__":
    main()
