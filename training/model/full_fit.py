"""Screen head transfers with the actual Full graph's frozen, batch-one features."""
import json
from pathlib import Path

import numpy as np
import torch

from .channel_fit import fit
from .full_records import FIT, PARENTS, OUT, OUTPUTS, GRAPH, FLOOR, turn_rows, unpack
from .full_skills import manifest_key, probe_rows, read
from .integrity import sha
from .metrics import auroc
from .network import head
from .warm_start import SMART_TURN_FP32, smart_turn_tensors

SMART = Path.home() / ".cache/cuewise/smart-turn-v3.2-gpu.onnx"
DONORS = ("hf-final-echo", "hf-final-echo1")
POOL = OUTPUTS[-1]
TEMPERATURE = 1.1355044290708773


def logit(x):
    p = np.clip(x.astype(float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def compatible_floor(parent, donor, alpha):
    if not 0 < alpha <= 1 or parent.keys() != donor.keys():
        raise ValueError("invalid scale or signature")
    out = {}
    for k, v in parent.items():
        if k.startswith("floor_head."):
            if v.shape != donor[k].shape or not torch.isfinite(donor[k]).all():
                raise ValueError(f"invalid floor tensor {k}")
            out[k.removeprefix("floor_head.")] = torch.lerp(v, donor[k], alpha)
        elif not torch.equal(v, donor[k]):
            raise ValueError(f"incompatible donor outside floor classifier: {k}")
    return out


def smart_readout(parent):
    if sha(SMART) != SMART_TURN_FP32["sha256"]:
        raise ValueError("wrong Smart Turn donor")
    weights = smart_turn_tensors(SMART)
    if any(k not in parent or parent[k].shape != v.shape for k, v in weights.items()):
        raise ValueError("incompatible donor")
    return {k.removeprefix("classifier."): v for k, v in weights.items() if k.startswith("classifier.")}


@torch.no_grad()
def apply(state, data, size):
    classifier = head(384, size)
    classifier.load_state_dict(state)
    return classifier.eval()(torch.from_numpy(data[POOL])).numpy()


def floor_metrics(data, p):
    target = data["truth"].astype(bool)
    action = (p >= .7) & (data["echo"] < .5)
    return dict(auc=auroc(p, target), recall=float(action[target].mean()),
                false_stop=float(action[~target].mean()), n=len(target))


def floor_fit(parent, data):
    cases = [n + s for n in FLOOR for s in ("", "_mixed")]
    base = {k: floor_metrics(data[k], data[k]["barge_in"]) for k in cases}
    report = {"parent": base}
    selected, best = None, 0.
    for name in DONORS:
        donor = torch.load(Path("runs") / name / "best.pt", map_location="cpu", weights_only=True)
        for alpha in (.25, .5, .75, 1.):
            state = compatible_floor(parent, donor, alpha)
            metrics = {}
            for k in cases:
                logits = apply(state, data[k], 3)
                p = torch.softmax(torch.from_numpy(logits) / TEMPERATURE, -1).numpy()[:, 1]
                metrics[k] = floor_metrics(data[k], p)
            key = f"{name}@{alpha}"
            report[key] = metrics
            clean = [metrics[k]["auc"] - base[k]["auc"] for k in FLOOR]
            mixed = [metrics[k + "_mixed"]["auc"] - base[k + "_mixed"]["auc"] for k in FLOOR]
            gain = np.mean(mixed)
            if min(clean) >= -.01 and min(mixed) >= 0 and gain > best:
                best, selected = gain, key
    return selected, report


def turn_inputs(data, smart):
    return np.column_stack([logit(data[k]) for k in OUTPUTS[:3]] + [apply(smart, data, 1)[:, 0]])


def turn_fit(parent):
    donor = smart_readout(parent)
    data, labels = {}, {}
    for n in ("train", *FIT):
        rows = turn_rows(n)
        data[n] = turn_inputs(unpack(OUT / f"{n}.npz", rows), donor)
        labels[n] = np.array([r["end_of_turn"] for r in rows], dtype=float)
    models = {"parent": (np.array([1., 0., 0., 0.]), 0.)}
    for name, cols in [("cuewise", 3), ("transfer", 4)]:
        w, b = fit(data["train"][:, :cols], labels["train"][:, None], ridge=.001)
        models[name] = (np.pad(w[:, 0], (0, 4 - cols)), b.item())
    report = {}
    for name, (w, b) in models.items():
        metrics = {}
        for n in FIT:
            z = data[n] @ w + b
            metrics[n] = dict(auc=auroc(z, labels[n]), nll=float(np.mean(np.logaddexp(z, 0) - labels[n] * z)))
        report[name] = dict(metrics=metrics, w=w.tolist(), b=b)
    def delta(name, field):
        return np.array([report[name]["metrics"][n][field] - report["parent"]["metrics"][n][field] for n in FIT])
    eligible = [k for k in report if min(delta(k, "auc")) >= -.005 and delta(k, "nll").mean() <= .005]
    selected = max(eligible, key=lambda k: delta(k, "auc").mean())
    return selected, report


def channel_scores(data, w, b, name):
    col = ("phone_line", "noise").index(name)
    sets = ("perit_silence", "otospeech_task_silence")
    variants = ("_g723", "_opus8k") if col == 0 else ("_noise",)
    scores = {}
    for alpha in (0., .25, .5, .75, 1.):
        results = {}
        for n in sets:
            for suffix in variants:
                pair = [data[n], data[n + suffix]]
                original, new = [], []
                for records in pair:
                    original.extend(logit(records[name]))
                    new.extend(records["spectrum"] @ w[:, col] + b[col])
                labels = np.repeat([False, True], len(pair[0][name]))
                z = (1 - alpha) * np.array(original) + alpha * np.array(new)
                results[n + suffix] = dict(accuracy=float(np.mean((z >= 0) == labels)), auc=auroc(z, labels))
        scores[str(alpha)] = results
    base = scores["0.0"]
    eligible = [a for a, results in scores.items()
                if all(v["accuracy"] >= base[k]["accuracy"] - .01 and v["auc"] >= base[k]["auc"] - .01
                       for k, v in results.items())]
    chosen = max(eligible, key=lambda a: np.mean([v["accuracy"] for v in scores[a].values()]))
    return float(chosen), scores


def main():
    torch.set_num_threads(1)
    parent = torch.load(PARENTS["full"], map_location="cpu", weights_only=True)
    paths = {"parent": GRAPH, "checkpoint": PARENTS["full"], "smart": SMART, "channels": OUT / "channels.npz",
             **{k: Path("runs") / k / "best.pt" for k in DONORS}}
    signature = {k: sha(v) for k, v in paths.items()}
    if signature["channels"] != json.loads((OUT / "channels.json").read_text())["sha256"]:
        raise ValueError("channel file changed")
    groups = probe_rows()
    key = manifest_key(groups)
    data = {name: read(name, key) for name in groups}
    selected, results = {}, {}
    selected["turn"], results["turn"] = turn_fit(parent)
    selected["floor"], results["floor"] = floor_fit(parent, data)
    with np.load(paths["channels"]) as z:
        for name in ("phone_line", "noise"):
            selected[name], results[name] = channel_scores(data, z["w"], z["b"], name)
    with (OUT / "selection.json").open("x") as f:
        json.dump(dict(sha256=signature, selected=selected, results=results), f, indent=2, allow_nan=False)
    print(selected, results["turn"])


if __name__ == "__main__":
    main()
