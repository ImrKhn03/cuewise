"""Compress the four-second pause encoder on training calls only.

Select feed-forward channels by estimated output error, copy the incoming
weights and solve a damped least squares correction for the outgoing weights.
Retain the full attention window. No gradient updates or changes to parents.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from .data import PauseDataset
from .endpoint import extract
from .export import export
from .integrity import SplitGuard, dataset_key, record_sources, sha, training_sources
from .network import load_checkpoint
from .record_reads import CHECK, FIT, PARENTS, RELEASE, select


def compress(x, w1, b1, w2, b2, width, damping=.01):
    """Remove columns from W2 and corresponding rows from W1 on CPU."""
    if not 0 < width < len(b1) or damping <= 0 or x.shape[1] != len(b1):
        raise ValueError("invalid hidden width, activation shape or damping")
    x = x.double()
    mean = x.mean(0)
    x -= mean
    gram = x.T @ x
    damp = damping * gram.diag().mean().clamp_min(1e-10)
    gram.diagonal().add_(damp)
    # Estimated error from dropping one channel and compensating with the rest.
    inverse = torch.cholesky_inverse(torch.linalg.cholesky(gram))
    score = w2.double().square().sum(0) / inverse.diag()
    order = torch.argsort(score, descending=True, stable=True)
    keep, drop = order[:width].sort().values, order[width:]
    # Correct the retained channels jointly for all dropped contributions.
    removed = w2[:, drop].double().T
    residual = gram[keep][:, drop] @ removed
    delta = torch.linalg.solve(gram[keep][:, keep], residual)
    new_bias = b2.double() + mean[drop] @ removed - mean[keep] @ delta
    new_weight = w2[:, keep] + delta.T.to(w2)
    if not torch.isfinite(new_weight).all() or not torch.isfinite(new_bias).all():
        raise ValueError("non-finite projection")
    return w1[keep], b1[keep], new_weight.contiguous(), new_bias.to(b2)


def samples(root, per_set):
    held = [r for n in (*FIT, CHECK) for r in select(root / "manifests" / n / "val.jsonl")]
    guard = SplitGuard(held)
    sources = training_sources(PARENTS["fast"])
    files = [root / "manifests" / (n + "_silence") / "train.jsonl"
             for n in (*FIT, "otospeech_280h")]
    guard.check(sources.union(files))
    for path in files:
        dataset = PauseDataset(path, root)
        rows = [r for r in dataset.records if r["event"] == "pause" and r.get("split") == "train"]
        if len(rows) < per_set:
            raise ValueError(f"too few training pauses in {path}")
        dataset.records = sorted(rows, key=lambda r: hashlib.sha256(r["id"].encode()).digest())[:per_set]
        yield dataset, sources.union(files)


@torch.no_grad()
def build(out, root, width, per_set):
    torch.set_num_threads(1)
    torch.manual_seed(17)
    model = load_checkpoint(PARENTS["fast"]).eval()
    if model.window_seconds != 4:
        raise ValueError("expected a four-second parent")
    out.mkdir(parents=True, exist_ok=False)
    state = model.state_dict()
    layers = model.encoder.layers
    stored = [[] for _ in layers]

    def sample(batch, index):
        # Rotate the sampled time positions between clips.
        batch = batch.flatten(0, 1)
        stored[index].append(batch[len(stored[index]) % 5::5].clone())

    hooks = [layer.fc2.register_forward_pre_hook(lambda _, xs, i=i: sample(xs[0], i))
             for i, layer in enumerate(layers)]
    data = []
    for dataset, sources in samples(root, per_set):
        data.extend(dataset.records)
        for i in range(len(dataset)):
            model(dataset[i]["input_features"].unsqueeze(0))
        print("calibration clips", len(data), flush=True)
    for hook in hooks:
        hook.remove()
    candidate = dict(state)
    for i, batches in enumerate(stored):
        names = [f"encoder.layers.{i}.{s}" for s in ("fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias")]
        values = compress(torch.cat(batches), *(state[n] for n in names), width)
        candidate.update(zip(names, values))
        batches.clear()
    path = out / "narrow.pt"
    torch.save(candidate, path)
    record_sources(path, sources)
    report = dict(parent_sha256=sha(PARENTS["fast"]), sha256=sha(path), training_key=dataset_key(data, root),
                  clips=len(data), width=width, before=sum(x.numel() for x in state.values()),
                  after=sum(x.numel() for x in candidate.values()), damping=.01)
    (out / "edit.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)
    config = json.loads((RELEASE / "cuewise-v0.8-fast.export.json").read_text())
    report = export(load_checkpoint(path), out / "narrow", temperatures=config["temperatures"],
                    silence_slope=.5, reply_level=1.2)
    if any(report[k] != config[k] for k in ("end_of_turn_threshold", "silence_slope")):
        raise ValueError("policy mismatch")
    extract(out / "narrow.int8.onnx", out / "pause.int8.onnx")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--root", type=Path, default=Path("training/data"))
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--per-set", type=int, default=48)
    build(**vars(parser.parse_args()))
