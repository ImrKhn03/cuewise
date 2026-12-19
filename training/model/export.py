"""Export a trained checkpoint to ONNX (fp32 and int8) with the runtime's named outputs.

    PYTHONPATH=training:python .venv-train/bin/python -m model.export --checkpoint runs/v0/best.pt \
        --calibration runs/v0/calibration.json --out runs/v0/cuewise-en-v0

Input `input_features` [batch, 80, 800]; outputs (probabilities, [batch]): end_of_turn, will_continue,
backchannel, barge_in. Calibration temperatures are folded into the graph. Writes <out>.onnx (fp32),
<out>.int8.onnx and <out>.export.json (sizes, parity and CPU latency).

The small file (<out>.int8.onnx) stores every weight in 8 bits and computes in 8 bits, except the layers in EXACT:
on real clips, 8-bit arithmetic in the second wide layer of encoder blocks 2 and 3 moved 3.8% of end-of-turn
decisions and changed the language answer on 8% of clips, while 8-bit storage alone moved under 1%. Those layers
compute in float and only store their weights in 8 bits. `--silence-slope b` writes the reply rule's slope
(`Policy.silence_slope`, measured by `model.replay` on this checkpoint's scores) into the files' metadata, and
`--reply-level a` the level that goes with it (`Policy.end_of_turn_threshold`): the pair `model.live_rule` prints as
raw_level and raw_slope, the fastest that cuts in no more often than Smart Turn on the validation calls. That pair
is for a host that asks again as a pause goes on. `--one-read LEVEL SLOPE` adds the pair for a host that asks once
at each pause and then waits, as Pipecat does (measured by `eval/pipecat_run.py`); there the silence has to do more
of the deciding, so its slope is steeper.

`--window-seconds N` cuts the model's window first (`model.weightspace.cut_window`): the files still take 8 s of
features and read only the last N seconds, which costs about N/8 of the time. The turn heads keep their accuracy
down to about 4 s (measure it). A side skill fitted on the whole window does not fit a cut model: fit it again on
the cut model's body and keep it only if it scores as well there (at 4 s noise and "sentence complete" do; language,
phone line and speaking rate need the whole window).

`--skills <skills.pt>` (from `model.skills`) adds the side skills that were fitted on this model's body, each one
more output read from the same summary of the clip, so they cost almost no time: `language` [batch, languages]
(probabilities; the language codes are in the file's metadata under `cuewise.languages` and in the export
report), `phone_line`, `noise` and `sentence_complete` (probabilities, [batch]) and `speaking_rate` (syllables a
second, [batch]).

`--echo <best.pt>` (from `model.echo`) adds the echo skill: a second input `agent_features` [batch, 80, 800], the
same features of what the agent said over the same 8 s (of silence when it said nothing), and the output `echo`
(probability, [batch]) that the sound in the caller's microphone is only the agent's own voice coming back.
`--echo-cutoff` is the network's cut-off from its report (where at most 1% of real interruptions are called an
echo); the output is shifted so that this cut-off sits at 0.5, the runtime's default threshold.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import onnx
import onnx.helper
import onnx.numpy_helper
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch import nn

from .echo import EchoNet
from .echo_data import HEARD
from .headfit import body_id
from .network import FLOOR_CLASSES, N_FRAMES, N_MELS, CuewiseNet, head, load_checkpoint, net_for
from .weightspace import cut_window

OUTPUTS = ("end_of_turn", "will_continue", "backchannel", "barge_in")
SKILL_OUTPUTS = {"language": "language", "phone_line": "phone_line", "noise": "noise", "rate": "speaking_rate",
                 "complete": "sentence_complete", "request_stable": "request_stable"}  # skill: output
LANGUAGES_KEY = "cuewise.languages"
SLOPE_KEY = "cuewise.silence_slope"  # the runtime reads the policy's default silence_slope from here
THRESHOLD_KEY = "cuewise.end_of_turn_threshold"  # and its default end_of_turn_threshold, measured with that slope
WINDOW_KEY = "cuewise.window_seconds"  # how much of the 8 s input the model reads
ONE_READ = "cuewise.one_read."  # prefix of the same two reply settings, measured for a host that asks once at each pause


class Exported(nn.Module):
    def __init__(self, model: CuewiseNet, temperatures: dict[str, float] | None = None, skills: dict | None = None,
                 echo: dict | None = None, echo_cutoff: float = 0.5):
        super().__init__()
        self.model = model.eval()
        self.echo = None
        if not 0.0 < echo_cutoff < 1.0:
            raise ValueError(f"the echo cut-off must lie between 0 and 1, got {echo_cutoff}")
        self.echo_shift = math.log(echo_cutoff / (1.0 - echo_cutoff))
        if echo is not None:
            self.echo = EchoNet()
            self.echo.load_state_dict(echo)
            self.echo.eval()
        t = temperatures or {}
        self.register_buffer("t_end", torch.tensor(float(t.get("end_of_turn", 1.0))))
        self.register_buffer("t_continue", torch.tensor(float(t.get("will_continue", 1.0))))
        self.register_buffer("t_floor", torch.tensor(float(t.get("floor", 1.0))))
        self.skills = tuple(name for name in SKILL_OUTPUTS if name in (skills or {}))
        self.kinds = {name: skills[name]["kind"] for name in self.skills}
        self.languages = tuple(skills["language"]["classes"]) if "language" in self.skills else ()
        self.skill_heads = nn.ModuleDict()
        body = body_id(model) if self.skills else ""
        for name in self.skills:
            entry = skills[name]
            if entry["body"] != body:
                cut = f" (this model's window is cut to {model.window_seconds:g} s)" if model.frames < N_FRAMES else ""
                raise ValueError(f"The {name} skill was fitted on body {entry['body']}, not on this model's ({body}){cut}: fit it again")
            self.skill_heads[name] = head(model.pool_attention[0].in_features, max(1, len(entry["classes"])))
            self.skill_heads[name].load_state_dict(entry["state"])
            self.register_buffer(f"mean_{name}", torch.tensor(float(entry["mean"])))
            self.register_buffer(f"std_{name}", torch.tensor(float(entry["std"])))
        self.skill_heads.eval()

    @property
    def outputs(self) -> tuple[str, ...]:
        return OUTPUTS + tuple(SKILL_OUTPUTS[name] for name in self.skills) + (("echo",) if self.echo is not None else ())

    @property
    def inputs(self) -> tuple[str, ...]:
        return ("input_features",) + (("agent_features",) if self.echo is not None else ())

    def forward(self, input_features: torch.Tensor, agent_features: torch.Tensor | None = None):
        summary = self.model.pooled(input_features)  # read once; every head below is a few small layers on it
        floor = torch.softmax(self.model.floor_head(summary) / self.t_floor, dim=-1)
        out = [torch.sigmoid(self.model.classifier(summary).squeeze(-1) / self.t_end),
               torch.sigmoid(self.model.continue_head(summary).squeeze(-1) / self.t_continue),
               floor[:, FLOOR_CLASSES.index("backchannel")], floor[:, FLOOR_CLASSES.index("barge_in")]]
        for name in self.skills:
            raw = self.skill_heads[name](summary)
            if self.kinds[name] == "classes":
                out.append(torch.softmax(raw, dim=-1))
            elif self.kinds[name] == "binary":
                out.append(torch.sigmoid(raw.squeeze(-1)))
            else:
                out.append(raw.squeeze(-1) * getattr(self, f"std_{name}") + getattr(self, f"mean_{name}"))
        if self.echo is not None:  # the last 3 s of both sides
            out.append(torch.sigmoid(self.echo(input_features[:, :, -HEARD:], agent_features[:, :, -HEARD:]) - self.echo_shift))
        return tuple(out)


def session(path: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = 1, 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


EXACT = ("/encoder/layers.2/fc2/", "/encoder/layers.3/fc2/")  # layers that lose accuracy with 8-bit arithmetic


def store_small(path: Path) -> None:
    """Store the weights that are still float in 8 bits (one scale for each output channel); they are turned back to
    float when the file loads, so the arithmetic of those layers stays exact."""
    model = onnx.load(str(path))
    graph = model.graph
    stored = {i.name: i for i in graph.initializer}
    done, front = set(), []
    for node in graph.node:
        if node.op_type not in ("MatMul", "Gemm", "Conv"):
            continue
        for name in node.input[:2]:
            if name not in stored or name in done:
                continue
            w = onnx.numpy_helper.to_array(stored[name])
            if w.ndim < 2 or w.dtype != np.float32:
                continue
            axis = 1 if node.op_type == "MatMul" else 0  # the output channel
            others = tuple(a for a in range(w.ndim) if a != axis)
            scale = np.maximum(np.abs(w).max(axis=others), 1e-8) / 127.0
            q = np.clip(np.round(w / scale.reshape([-1 if a == axis else 1 for a in range(w.ndim)])), -127, 127).astype(np.int8)
            graph.initializer.remove(stored[name])
            graph.initializer.extend([onnx.numpy_helper.from_array(q, name + "_q"),
                                      onnx.numpy_helper.from_array(scale.astype(np.float32), name + "_scale"),
                                      onnx.numpy_helper.from_array(np.zeros(len(scale), np.int8), name + "_zero")])
            front.append(onnx.helper.make_node("DequantizeLinear", [name + "_q", name + "_scale", name + "_zero"], [name], axis=axis))
            done.add(name)
    nodes = front + list(graph.node)
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def small(fp32: Path, int8: Path) -> list[str]:
    """Write the small file; returns the names of the layers left with float arithmetic."""
    exact = [n.name for n in onnx.load(str(fp32)).graph.node if n.op_type in ("MatMul", "Gemm") and any(k in n.name for k in EXACT)]
    if len(exact) != len(EXACT):
        raise RuntimeError(f"expected one layer for each of {EXACT}, found {exact}")
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8, per_channel=True, nodes_to_exclude=exact)
    store_small(int8)
    return exact


def tag(path: Path, key: str, value: str) -> None:
    """Write one entry into the model file's metadata, in place of an earlier entry with the same key."""
    model = onnx.load(str(path))
    kept = [(entry.key, entry.value) for entry in model.metadata_props if entry.key != key]
    del model.metadata_props[:]
    for k, v in (*kept, (key, value)):
        entry = model.metadata_props.add()
        entry.key, entry.value = k, v
    onnx.save(model, str(path))


def tag_languages(path: Path, languages: tuple[str, ...]) -> None:
    """Write the language codes, in the order of the `language` output, into the model file's metadata."""
    tag(path, LANGUAGES_KEY, ",".join(languages))


def beside(out: Path, ending: str) -> Path:
    """<out><ending>. Dots in the name stay (a version such as v0.7); a trailing .onnx is dropped."""
    return out.with_name(out.name.removesuffix(".onnx") + ending)


def export(model: CuewiseNet, out: Path, temperatures: dict[str, float] | None = None, opset: int = 17,
           skills: dict | None = None, echo: dict | None = None, echo_cutoff: float = 0.5,
           silence_slope: float | None = None, reply_level: float | None = None,
           one_read: tuple[float, float] | None = None) -> dict:
    """`silence_slope`: how much a second of silence counts towards replying, as the replay measured it on the
    checkpoint's own scores. The file's scores are divided by the temperature, so the slope is too. `reply_level`: the
    log-odds the checkpoint's score plus the silence must reach; the file gets it as a probability of its own scores.
    `one_read`: a second (level, slope), measured for a host that asks once at each pause and then waits."""
    out.parent.mkdir(parents=True, exist_ok=True)
    wrapper = Exported(model.cpu(), temperatures, skills, echo, echo_cutoff).eval()
    names, inputs = list(wrapper.outputs), list(wrapper.inputs)
    fp32, int8 = beside(out, ".onnx"), beside(out, ".int8.onnx")
    example = tuple(torch.randn(1, N_MELS, N_FRAMES) for _ in inputs)
    torch.onnx.export(wrapper, example, str(fp32), input_names=inputs, output_names=names,
                      dynamic_axes={name: {0: "batch"} for name in (*inputs, *names)}, opset_version=opset, dynamo=False)
    exact = small(fp32, int8)
    if wrapper.languages:
        for path in (fp32, int8):
            tag_languages(path, wrapper.languages)

    t_end = float((temperatures or {}).get("end_of_turn", 1.0))
    slope = None if silence_slope is None else round(silence_slope / t_end, 4)
    as_probability = lambda level: round(1.0 / (1.0 + math.exp(-level / t_end)), 4)
    threshold = None if reply_level is None else as_probability(reply_level)
    once = None if one_read is None else {"end_of_turn_threshold": as_probability(one_read[0]), "silence_slope": round(one_read[1] / t_end, 4)}
    for path in (fp32, int8):
        tag(path, WINDOW_KEY, f"{model.window_seconds:g}")
        if slope is not None:
            tag(path, SLOPE_KEY, str(slope))
        if threshold is not None:
            tag(path, THRESHOLD_KEY, str(threshold))
        for key, value in (once or {}).items():
            tag(path, ONE_READ + key, str(value))

    probe = tuple(torch.randn(4, N_MELS, N_FRAMES) for _ in inputs)
    with torch.no_grad():
        reference = [t.numpy() for t in wrapper(*probe)]
    report = {"inputs": inputs, "outputs": names, "temperatures": temperatures or {}, "languages": list(wrapper.languages),
              "silence_slope": slope, "end_of_turn_threshold": threshold, "one_read": once, "window_seconds": model.window_seconds,
              "float_layers_in_small_file": exact}
    for label, path in (("fp32", fp32), ("int8", int8)):
        s = session(path)
        got = s.run(names, {name: x.numpy() for name, x in zip(inputs, probe)})
        single = {name: x[:1].numpy() for name, x in zip(inputs, probe)}
        s.run(None, single)
        timings = []
        for _ in range(15):
            started = time.perf_counter(); s.run(None, single); timings.append((time.perf_counter() - started) * 1000)
        report[label] = {"path": str(path), "megabytes": round(path.stat().st_size / 1e6, 2),
                         "max_abs_diff_vs_torch": float(max(np.abs(g - r).max() for g, r in zip(got[:len(OUTPUTS)], reference))),
                         "max_abs_diff_by_output": {name: float(np.abs(g - r).max()) for name, g, r in zip(names, got, reference)},
                         "cpu_ms_median_1_thread": round(float(np.median(timings)), 2)}
    beside(out, ".export.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--calibration", default=None)
    parser.add_argument("--skills", default=None, help="skills.pt from model.skills, fitted on this checkpoint's body")
    parser.add_argument("--echo", default=None, help="best.pt from model.echo")
    parser.add_argument("--echo-cutoff", type=float, default=0.5, help="the echo network's cut-off, from its report")
    parser.add_argument("--silence-slope", type=float, default=None,
                        help="the reply rule's slope measured by the replay on this checkpoint's scores (per second of silence)")
    parser.add_argument("--reply-level", type=float, default=None,
                        help="the log-odds level that goes with the slope (model.live_rule's raw_level)")
    parser.add_argument("--one-read", type=float, nargs=2, default=None, metavar=("LEVEL", "SLOPE"),
                        help="the level and slope measured for a host that asks once at each pause (eval/pipecat_run.py)")
    parser.add_argument("--window-seconds", type=float, default=None,
                        help="cut the model's window to its last N seconds before exporting (faster; turn heads only)")
    args = parser.parse_args()
    model = load_checkpoint(args.checkpoint)
    if args.window_seconds is not None:
        state = cut_window(model.state_dict(), args.window_seconds)
        model = net_for(state)
        model.load_state_dict(state)
    temperatures = json.loads(Path(args.calibration).read_text())["temperatures"] if args.calibration else None
    skills = torch.load(args.skills, map_location="cpu") if args.skills else None
    echo = torch.load(args.echo, map_location="cpu") if args.echo else None
    print(json.dumps(export(model, Path(args.out), temperatures, skills=skills, echo=echo, echo_cutoff=args.echo_cutoff,
                            silence_slope=args.silence_slope, reply_level=args.reply_level,
                            one_read=tuple(args.one_read) if args.one_read else None), indent=2))


if __name__ == "__main__":
    main()
