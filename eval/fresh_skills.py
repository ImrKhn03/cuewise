"""Measure frozen candidate against v0.9.1 at one 500ms decision per fresh overlap."""
import argparse
import json
import numpy as np
import onnx
import onnxruntime as ort
from cuewise import runtime
from fresh_turns import checked
from model.full_records import ROOT, OUT, sample, records
from model.duplex_build import WORK, DEST, SOURCE
from model.full_skills import clips
from model.integrity import sha, dataset_key
from prepare_derived import echo_rows
from prepare_duplex import Silero


def instrument(path):
    """Expose the source pre-correction logits in the candidate for paired scoring."""
    graph = onnx.load(path)
    for name, shape in [("/Div_output_0", ["batch",3]), ("/Sub_output_0", ["batch"]), ("short.direct", ["batch"])]:
        graph.graph.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    return ort.InferenceSession(graph.SerializeToString(), options, providers=["CPUExecutionProvider"])


def evaluate(model, mic, ref):
    values = model.run(["barge_in", "echo", "/Div_output_0", "/Sub_output_0", "short.direct"],
                       {"input_features": runtime.features(mic), "agent_features": runtime.features(
                           ref if ref is not None else np.zeros(0, np.float32))})
    p, e, z, raw, direct = values
    old = np.exp(z[0] - np.max(z))
    old_barge = float(old[1] / old.sum())
    old_echo = raw.item() >= 0 or direct.item() > .5
    return [(old_barge, old_echo), (p.item(), e.item() >= .5)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guarded", action="store_true")
    from model.duplex_guard import FINAL
    path = FINAL if parser.parse_args().guarded else DEST
    target = path.parent / "fresh-skills.json"
    if target.exists():
        raise FileExistsError(target)
    info = json.loads((path.parent / "package.json").read_text())
    if info["sha256"] != sha(path) or info["parent"] != sha(SOURCE):
        raise ValueError("unexpected graph")
    data = checked()
    model, vad = instrument(path), Silero()
    floor, echoes = [], []
    for session in sorted({r["session"] for r in data}):
        group = [r for r in data if r["session"] == session]
        eligible = [r for r in group if r["event"] == "overlap" and r["overlap_class"] in ("barge_in", "backchannel")]
        if any(abs(r["audio_end"] - r["onset"] - .5) > .001 for r in eligible):
            raise ValueError("wrong reaction horizon")
        selected = [{**r, "reaction_s": .5} for r in sample(eligible, 48)]
        floor.extend(selected)
        echoes.extend(echo_rows(group, selected, ROOT, vad, dict(agent_alone=30, double_talk=48, caller_alone=8)))
    if len({(r["session"], r["speaker"],r["onset"]) for r in floor}) != len(floor):
        raise ValueError("repeated overlap")
    print("fresh onsets",len(floor),"echo examples",len(echoes),flush=True)
    report = dict(source=sha(SOURCE), candidate=sha(path), code=sha(__file__),
                  floor_inputs=dataset_key(floor, ROOT, paired=True), echo_inputs=dataset_key(echoes, ROOT),
                  sessions=len({r["session"] for r in data}), threshold=.5, reaction_ms=500)
    # The 640-window check used by the earlier review begins after the original
    # 512, 384 and 512 rows. Restore its exact ordering and noise/echo seed.
    historical = sample(records("echo"),2048)[1408:]
    expected = json.loads((OUT / "voice/validation.json").read_text())["inputs"]["echo_extra"]
    if dataset_key(historical, ROOT) != expected:
        raise ValueError("historical rows changed")
    report["historical_inputs"] = expected
    for name in ("historical","floor_dense","floor_dense_mixed","echo"):
        rows = historical if name == "historical" else echoes if name == "echo" else floor
        is_echo = name in ("historical","echo")
        out = report[name] = {}
        for row, (mic, ref, y) in zip(rows, clips("echo" if is_echo else name,rows)):
            pred = evaluate(model, mic, ref)
            kind = ("positive" if y else row["kind"]) if is_echo else row["overlap_class"]
            stats = out.setdefault(kind, dict(n=0, interrupts=[0,0], echo_flags=[0,0], changed=0))
            stats["n"] += 1
            live = ref is not None and np.any(ref)
            actions = []
            for j, (barge, echo) in enumerate(pred):
                act = int(barge >= .5 and not (live and echo))
                actions.append(act)
                stats["interrupts"][j] += act
                stats["echo_flags"][j] += int(echo)
            stats["changed"] += int(actions[0] != actions[1])
        print(name, out, flush=True)
        if name == "historical" and (out["positive"]["echo_flags"][0],out["double_talk"]["echo_flags"][0]) != (203,5):
            raise ValueError("original echo scores did not reproduce")
    with target.open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)


if __name__ == "__main__":
    main()
