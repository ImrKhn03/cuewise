"""Opt-in 500 ms readout in the same graph. All other times retain the validated policy."""
import json
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh
from cuewise import Cuewise
from model.pack_full import WORK, BASE
from model.integrity import sha,dataset_key
from model.full_records import records,sample,ROOT,guard
from model.overlap_cache import eligible
from model.full_skills import clips
from model.data import read_window
from model.echoed import with_echo
from voice_check import OUT,trimmed
from pack_check import PATH

FINAL=WORK/"timed/cuewise-full.onnx"


def add_readout(m,weights):
    if weights.shape!=(167,2) or not np.isfinite(weights).all():
        raise ValueError("invalid overlap weights")
    g=m.graph
    switch="overlap_at_500ms"
    node,=[n for n in g.node if n.op_type=="If" and "echo" in n.output]
    inner,=[a.g for a in node.attribute if a.name=="then_branch"]
    params={t.name:nh.to_array(t) for t in inner.initializer}
    g.input.append(h.make_tensor_value_info(switch,onnx.TensorProto.BOOL,[]))
    g.initializer.append(nh.from_array(np.asarray(False),switch))
    for name,candidate in (("duplex.weight",weights[:-1]),("duplex.bias",weights[-1])):
        if not np.array_equal(candidate[...,0],params[name][...,0]):
            raise ValueError("unexpected echo change")
        extra=name+".500"
        inner.initializer.append(nh.from_array(candidate,extra))
    # Keep both matrices constant so ORT can prepack them. Dynamically
    # selecting weights before MatMul changed even the default rounding.
    barge,=[n for n in inner.node if "duplex.barge.active" in n.output]
    barge.output[0]="duplex.barge.default"
    inner.node.extend([
        h.make_node("MatMul",["duplex.features","duplex.weight.500"],["duplex.z.500"]),
        h.make_node("Add",["duplex.z.500","duplex.bias.500"],["duplex.delta.500"]),
        h.make_node("Gather",["duplex.delta.500","duplex.one"],["duplex.barge.500"],axis=1),
        h.make_node("Where",[switch,"duplex.barge.500","duplex.barge.default"],["duplex.barge.active"]),
    ])
    props={v.key:v.value for v in m.metadata_props}
    props["cuewise.overlap_read_ms"]="500"
    h.set_model_props(m,props)
    onnx.checker.check_model(m,full_check=True)


def main():
    selection=json.loads((WORK/"selection.json").read_text())
    original=json.loads((PATH.parent/"package.json").read_text())
    late=json.loads((WORK/"late.json").read_text())["stats"]
    summary=json.loads((WORK/"confirm.json").read_text())["data"]
    if (selection["weights"]!=sha(WORK/"weights.npy") or sha(PATH)!=original["sha256"]
            or original["choice"]!="echo" or FINAL.exists()):
        raise ValueError("unverified source")
    if (late["both"]["caught"]<=late["parent"]["caught"] or
            any(late["both"][k]>late["parent"][k] for k in ("stops","false_echo"))):
        raise ValueError("stress check failed")
    m=onnx.load(PATH)
    add_readout(m,np.load(WORK/"weights.npy",allow_pickle=False))
    FINAL.parent.mkdir(exist_ok=True)
    tmp=FINAL.parent/"check.onnx"
    with tmp.open("xb") as f:
        f.write(m.SerializeToString())
    model=Cuewise.load(tmp,threads=4)
    rows=sample(eligible(records("otospeech_280h")),1505)
    guard(rows)
    inputs=dataset_key(rows,ROOT,paired=True)
    if inputs!=json.loads(open("docs/full-v093.json").read())["confirm"]["inputs"]:
        raise ValueError("different onsets")
    paths=[OUT/"elevenlabs"/f"{v}-{i}.wav" for i in range(8) for v in range(2)]
    saved=json.loads((OUT/"elevenlabs.json").read_text())["wav_sha256"]
    if any(saved[p.name]!=sha(p) for p in paths):
        raise ValueError("changed playback")
    signals=[trimmed(p) for p in paths]
    results={k:dict(caught=0,stops=0,false_echo=0) for k in ("partner","tts")}
    for i,(x,r,y) in enumerate(clips("floor_dense_mixed",rows)):
        row=rows[i]
        clean=read_window(ROOT/row["audio_path"],row["audio_start"],row["audio_end"])
        signal=signals[i%len(signals)]
        ref=signal[:int(.75*len(signal))]
        ref=np.pad(ref,(max(0,len(clean)-len(ref)),0))[-len(clean):]
        mic=with_echo(clean,ref,np.random.default_rng((411,i)))
        for key,caller,agent in (("partner",x,r),("tts",mic,ref)):
            a=model.predict(caller,agent_audio=agent,agent_speaking=True,overlap_ms=500)
            results[key]["caught" if y else "stops"]+=int(a.action=="interrupt")
            results[key]["false_echo"]+=int(a.echo>=.5)
        if (i+1)%250==0:
            print(i+1,flush=True)
    if results["tts"]!=late["both"] or any(results["partner"][k]!=summary["both"]["500"][k] for k in ("caught","stops")):
        raise ValueError(f"untested changes {results}")
    tmp.rename(FINAL)
    report=dict(results=results,sha256=sha(FINAL),source=sha(PATH),code=sha(__file__),bytes=FINAL.stat().st_size,
                inputs=inputs,weights=selection["weights"],outputs=model._outputs,defaults=vars(model.policy))
    with (FINAL.parent/"package.json").open("x") as f:
        json.dump(report,f,indent=2)
    print(report)


if __name__=="__main__":
    main()
