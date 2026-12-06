"""Export a trained checkpoint to ONNX (fp32 and int8) with the runtime's named outputs.

    PYTHONPATH=training:python .venv-train/bin/python -m model.export --checkpoint runs/v0/best.pt \
        --calibration runs/v0/calibration.json --out runs/v0/cuewise-en-v0

Input `input_features` [batch, 80, 800]; outputs (probabilities, [batch]): end_of_turn, will_continue,
backchannel, barge_in. Calibration temperatures are folded into the graph. Writes <out>.onnx (fp32),
<out>.int8.onnx and <out>.export.json (sizes, parity and CPU latency).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch import nn

from .network import FLOOR_CLASSES, N_FRAMES, N_MELS, CuewiseNet

OUTPUTS = ("end_of_turn", "will_continue", "backchannel", "barge_in")


class Exported(nn.Module):
    def __init__(self, model: CuewiseNet, temperatures: dict[str, float] | None = None):
        super().__init__()
        self.model = model.eval()
        t = temperatures or {}
        self.register_buffer("t_end", torch.tensor(float(t.get("end_of_turn", 1.0))))
        self.register_buffer("t_continue", torch.tensor(float(t.get("will_continue", 1.0))))
        self.register_buffer("t_floor", torch.tensor(float(t.get("floor", 1.0))))

    def forward(self, input_features: torch.Tensor):
        o = self.model(input_features)
        floor = torch.softmax(o["floor"] / self.t_floor, dim=-1)
        return (torch.sigmoid(o["end_of_turn"] / self.t_end), torch.sigmoid(o["will_continue"] / self.t_continue),
                floor[:, FLOOR_CLASSES.index("backchannel")], floor[:, FLOOR_CLASSES.index("barge_in")])


def session(path: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = 1, 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def export(model: CuewiseNet, out: Path, temperatures: dict[str, float] | None = None, opset: int = 17) -> dict:
    out.parent.mkdir(parents=True, exist_ok=True)
    wrapper = Exported(model.cpu(), temperatures).eval()
    fp32, int8 = out.with_suffix(".onnx"), out.with_suffix(".int8.onnx")
    example = torch.randn(1, N_MELS, N_FRAMES)
    torch.onnx.export(wrapper, (example,), str(fp32), input_names=["input_features"], output_names=list(OUTPUTS),
                      dynamic_axes={"input_features": {0: "batch"}, **{name: {0: "batch"} for name in OUTPUTS}},
                      opset_version=opset, dynamo=False)
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8, per_channel=True)

    probe = torch.randn(4, N_MELS, N_FRAMES)
    with torch.no_grad():
        reference = np.stack([t.numpy() for t in wrapper(probe)])
    report = {"outputs": list(OUTPUTS), "temperatures": temperatures or {}}
    for label, path in (("fp32", fp32), ("int8", int8)):
        s = session(path)
        got = np.stack(s.run(list(OUTPUTS), {"input_features": probe.numpy()}))
        single = probe[:1].numpy()
        s.run(None, {"input_features": single})
        timings = []
        for _ in range(15):
            started = time.perf_counter(); s.run(None, {"input_features": single}); timings.append((time.perf_counter() - started) * 1000)
        report[label] = {"path": str(path), "megabytes": round(path.stat().st_size / 1e6, 2),
                         "max_abs_diff_vs_torch": float(np.abs(got - reference).max()),
                         "cpu_ms_median_1_thread": round(float(np.median(timings)), 2)}
    out.with_suffix(".export.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--calibration", default=None)
    args = parser.parse_args()
    model = CuewiseNet()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))
    temperatures = json.loads(Path(args.calibration).read_text())["temperatures"] if args.calibration else None
    print(json.dumps(export(model, Path(args.out), temperatures), indent=2))


if __name__ == "__main__":
    main()
