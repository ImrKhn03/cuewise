"""Screen a frozen donor on known development calls, with real and unrelated playback."""
import json
import numpy as np
import onnxruntime as ort

from cuewise import Cuewise, runtime
from model.full_records import records, sample, ROOT, guard, FLOOR
from model.integrity import sha, dataset_key, SplitGuard
from model.activity import EXTRA
from model.overlap_cache import eligible
from model.full_skills import clips
from model.data import read_window
from model.echoed import with_echo
from model.intent_copy import donor, window, compare, WORK, PARENT, plan
from voice_check import OUT, trimmed


def signals():
    files = [OUT/"elevenlabs"/f"{v}-{i}.wav" for i in range(8) for v in range(2)]
    saved = json.loads((OUT/"elevenlabs.json").read_text())["wav_sha256"]
    if any(saved[p.name] != sha(p) for p in files):
        raise ValueError("playback changed")
    return [trimmed(p) for p in files]


def mixes(rows,kind):
    if kind == "room":
        for mic,ref,_ in clips("echo",rows):
            yield mic,ref,False
    elif kind == "partner":
        yield from clips("floor_dense_mixed",rows)
    else:
        waves = signals()
        for i,r in enumerate(rows):
            x = read_window(ROOT/r["audio_path"],r["audio_start"],r["audio_end"])
            seed,cut,offset = {"dev":(875,.65,7),"tts":(411,.75,0),"shift":(1984,.9,3)}[kind]
            audio = waves[(i+offset)%len(waves)]
            ref = audio[:int(len(audio)*cut)]
            ref = np.pad(ref,(max(0,len(x)-len(ref)),0))[-len(x):]
            yield with_echo(x,ref,np.random.default_rng((seed,i))),ref,r["overlap_class"]=="barge_in"


def groups():
    data = [json.loads(s) for s in EXTRA.read_text().splitlines()]
    extra = [r for s in sorted({r["session"] for r in data})
             for r in sample([v for v in eligible(data) if v["session"]==s],48)]
    groups = {n:sample(eligible(records(n)),10000) for n in FLOOR}
    groups["extra"] = extra
    groups["play"] = sample([r for r in records("echo") if r["kind"]=="agent_alone"],400)
    flat = sum(groups.values(),[])
    guard(flat)
    SplitGuard(eligible(records("otospeech_280h"))).check_rows(flat)
    return groups


def main():
    config = plan()
    groups_ = groups()
    report = dict(plan=sha(WORK/"plan.json"),code=sha(__file__),copy=sha("training/model/intent_copy.py"),
                  inputs={},parity=compare(),donor=config["sha256"],parent=sha(PARENT))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    net = ort.InferenceSession(donor().SerializeToString(),opts,providers=["CPUExecutionProvider"])
    model = Cuewise.load(PARENT,threads=4)
    data = {}
    for name,rows in groups_.items():
        report["inputs"][name] = dataset_key(rows,ROOT,paired=name!="play")
        for kind in (("room",) if name=="play" else ("partner","dev")):
            values = []
            for mic,ref,y in mixes(rows,kind):
                cue = model.predict(mic,agent_audio=ref,agent_speaking=True,overlap_ms=500)
                z = net.run(None,{"chunk":window(mic)})[0][0]
                # Match the graph's history and reference guards.
                prefix = runtime.features(mic)[0,:,:498]
                active = (np.ptp(prefix,axis=1).max()>=1e-5 and np.any(ref)
                          and np.ptp(runtime.features(ref))>=1e-5)
                values.append(np.r_[y,cue.action=="interrupt",cue.barge_in,cue.echo,active,
                                    bool(np.any(ref)),z.reshape(-1)])
            key = name+"_"+kind
            data[key] = np.stack(values)
            print(key,len(values),data[key][:,:2].sum(0),flush=True)
    with (WORK/"intent.npz").open("xb") as f:
        np.savez(f,**data)
    report["cache"] = sha(WORK/"intent.npz")
    with (WORK/"screen.json").open("x") as f:
        json.dump(report,f,indent=2)


if __name__ == "__main__":
    main()
