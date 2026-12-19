"""Unmodified eight-second buffers and identical buffers with a muted prefix."""
import json
import numpy as np
import onnx
import onnxruntime as ort
from cuewise import runtime
from model.augment import noise
from model.data import PauseDataset
from model.full_records import ROOT, guard, sample, records
from model.duplex_features import SOURCE, WORK
from model.integrity import dataset_key, sha


def main():
    output = WORK / "muted.json"
    if output.exists():
        raise FileExistsError(output)
    if sha(SOURCE) != json.loads((WORK / "plan.json").read_text())["source"]:
        raise ValueError("wrong graph")
    pool = [r for r in records("otospeech_280h_silence") if r["event"] == "pause" and r["audio_end"] > 8]
    rows = [sample([r for r in pool if r["session"] == s], 4)[-1] for s in sorted({r["session"] for r in pool})]
    guard(rows)
    src = PauseDataset.__new__(PauseDataset)
    src.data_dir = ROOT
    model = onnx.load(SOURCE)
    for name, dtype in (("short.padded", onnx.TensorProto.BOOL), ("short.previous.noise", onnx.TensorProto.FLOAT)):
        model.graph.output.append(onnx.helper.make_tensor_value_info(name, dtype, ["batch"]))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
    opts = ort.RunOptions()
    opts.only_execute_path_to_fetches = True
    blank = runtime.features(np.zeros(0,np.float32))
    stats = {m: dict(n=0, switched=0, clean_flags=0, noisy_flags=0, long_clean=0, long_noisy=0) for m in (0,50,200,1000)}
    for i,r in enumerate(rows):
        clean = src.audio(r)[-128000:]
        if len(clean) != 128000:
            raise ValueError("expected eight seconds")
        rng = np.random.default_rng([20261214,i])
        for noisy, wave in enumerate((clean, noise(clean,rng,(0.,15.)))):
            for ms, counts in stats.items():
                x = wave.copy()
                x[:ms*16] = 0
                new, switched, old = session.run(["noise","short.padded","short.previous.noise"],
                            {"input_features":runtime.features(x),"agent_features":blank}, opts)
                counts["n"] += 1
                counts["switched"] += int(switched.item())
                counts["noisy_flags" if noisy else "clean_flags"] += int(new.item() >= .5)
                counts["long_noisy" if noisy else "long_clean"] += int(old.item() >= .5)
    report = dict(model=sha(SOURCE), examples=dataset_key(rows,ROOT), code=sha(__file__), pairs=len(rows), prefixes_ms=stats)
    with output.open("x") as f:
        json.dump(report,f,indent=2)
    print(report)


if __name__ == "__main__":
    main()
