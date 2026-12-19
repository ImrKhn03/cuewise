"""What a body knows about a pause, measured the same way for every body: a fixed description, one small fitted head.

    PYTHONPATH=training:python .venv-train/bin/python -m model.bodies --out runs/bodies-x --data-dir training/data \
        --body "cuewise=runs/hf-final/best.pt" --body "whisper-base=training/data/outside/whisper-base/model.safetensors" \
        --train training/data/manifests/perit_silence,training/data/manifests/open_yap_silence \
        --val training/data/manifests/perit_silence,training/data/manifests/open_yap_silence

No body is trained. Each one reads the same clips; its hidden states are averaged over the last 0.5 s, the last 2 s
and the whole 8 s, at its middle and its last layer; the same small head is fitted on those numbers for every body.
The validation scores then compare what the bodies hold, not how well each was tuned. A `.pt` body is one of ours
(speech at the right edge of its window). A `.safetensors` body is an OpenAI Whisper file read as published: the
8 s clip first, then silence up to its 30 s, which is the input it was trained on. For our own bodies the report
also gives the score of the head they shipped with, which shows how much the fixed description leaves unread.
Writes <out>/report.json and one description file per body (delete those when done; they are only a cache).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import WhisperConfig, WhisperFeatureExtractor
from transformers.models.whisper.modeling_whisper import WhisperEncoder

from cuewise._whisper_features import compute_whisper_log_mel_features

from .data import PauseDataset, left_pad
from .metrics import auroc
from .integrity import dataset_key, fingerprint, input_version, sha, SplitGuard
from .network import POSITIONS, CuewiseNet, config_for, load_checkpoint
from .network import head as small_head

SEGMENTS = (25, 100, POSITIONS)
"""Encoder positions (50 a second) counted back from the end of the clip: the last 0.5 s, the last 2 s, all 8 s."""
PREFIX = "model.encoder."


@dataclass
class Body:
    name: str
    encoder: WhisperEncoder
    leading: bool
    """True: the clip sits at the start of a 30 s input (a Whisper file as published). False: at the right edge."""
    native: nn.Module | None = None
    """Our own model around the encoder, when there is one: its shipped head is scored next to the fitted one."""

    @property
    def frames(self) -> int:
        return 2 * self.encoder.config.max_source_positions

    @property
    def parameters(self) -> int:
        return sum(p.numel() for p in self.encoder.parameters())


def open_encoder(path: str | Path) -> WhisperEncoder:
    """The encoder of an OpenAI Whisper file, its size read off the tensors. Only tensors are read."""
    state = {k[len(PREFIX):]: v for k, v in load_file(str(path)).items() if k.startswith(PREFIX)}
    if "conv1.weight" not in state:
        raise ValueError(f"{path}: no Whisper encoder inside")
    width, mels = state["conv1.weight"].shape[:2]
    layers = 1 + max(int(k.split(".")[1]) for k in state if k.startswith("layers."))
    config = WhisperConfig(d_model=width, num_mel_bins=mels, encoder_layers=layers, encoder_attention_heads=width // 64,
                           encoder_ffn_dim=state["layers.0.fc1.weight"].shape[0],
                           max_source_positions=state["embed_positions.weight"].shape[0],
                           decoder_layers=1, decoder_attention_heads=1, decoder_ffn_dim=8)
    encoder = WhisperEncoder(config)
    encoder.load_state_dict(state)
    return encoder


def start_from(path: str | Path, seconds: float, seed: int = 20261213) -> dict[str, torch.Tensor]:
    """Starting weights for a Cuewise model on an open Whisper body: the encoder as published, reading the last
    `seconds` of the clip with the first rows of its position table, under untrained pooling and heads. Save it and
    train from it with `model.train --init <file> --fresh pool_attention,classifier`."""
    encoder = open_encoder(path)
    state = {"encoder." + k: v for k, v in encoder.state_dict().items()}
    state["encoder.embed_positions.weight"] = state["encoder.embed_positions.weight"][: int(round(seconds * 50))].clone()
    torch.manual_seed(seed)
    model = CuewiseNet(config_for(state))
    model.encoder.load_state_dict({k[len("encoder."):]: v for k, v in state.items()})
    return model.state_dict()


def load_body(name: str, path: str | Path) -> Body:
    if str(path).endswith(".safetensors"):
        return Body(name, open_encoder(path).eval(), leading=True)
    model = load_checkpoint(path).eval()
    return Body(name, model.encoder, leading=False, native=model)


def describe(hidden_states: tuple[torch.Tensor, ...], leading: bool) -> torch.Tensor:
    """One row of numbers per clip: the mean over each of SEGMENTS, at the middle layer and at the last one."""
    layers = (hidden_states[len(hidden_states) // 2], hidden_states[-1])
    end = POSITIONS if leading else layers[0].shape[1]   # where the clip ends inside the body's positions
    return torch.cat([layer[:, max(end - span, 0):end].mean(dim=1) for layer in layers for span in SEGMENTS], dim=1)


class BodyClips(Dataset):
    """Each record's clip, laid out the way the body expects it."""
    def __init__(self, records: list[dict], data_dir: Path, body: Body):
        self.source = PauseDataset.__new__(PauseDataset)
        self.source.records, self.source.data_dir = records, Path(data_dir)
        self.records, self.leading, self.frames, self.extractor = records, body.leading, body.frames, None

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> torch.Tensor:
        audio = left_pad(self.source.audio(self.records[index])).astype(np.float32)
        if not self.leading:
            features = compute_whisper_log_mel_features(audio, do_normalize=True)[:, -self.frames:]
        else:
            self.extractor = self.extractor or WhisperFeatureExtractor(feature_size=80)
            features = self.extractor(audio, sampling_rate=16000, return_tensors="np").input_features[0]
        return torch.from_numpy(np.ascontiguousarray(features, dtype=np.float32))


@torch.no_grad()
def read(body: Body, records: list[dict], data_dir: Path, device: torch.device, workers: int = 2,
         batch: int | None = None) -> dict[str, torch.Tensor]:
    """{"x": the description of every clip, "native": our shipped head's answer (log-odds) when the body is ours}."""
    body.encoder.to(device)
    if body.native is not None:
        body.native.to(device)
    xs, native = [], []
    loader = DataLoader(BodyClips(records, data_dir, body), batch_size=batch or (12 if body.leading else 64), num_workers=workers)
    for number, features in enumerate(loader):
        features = features.to(device)
        states = body.encoder(input_features=features, output_hidden_states=True).hidden_states
        xs.append(describe(states, body.leading).float().cpu().half())
        if body.native is not None:
            full = torch.zeros(len(features), features.shape[1], 2 * POSITIONS, device=device)
            full[:, :, -features.shape[2]:] = features   # our model cuts the input itself; give it its own stretch back
            native.append(body.native(full)["end_of_turn"].float().cpu())
        if number % 50 == 0:
            print(f"  {body.name}: {min((number + 1) * loader.batch_size, len(records))}/{len(records)}", flush=True)
    return {"x": torch.cat(xs), **({"native": torch.cat(native)} if native else {})}


def pick(manifest: Path, count: int | None) -> list[dict]:
    """The pauses of a manifest whose answer is known, in an order fixed by their ids, the first `count` of them."""
    with open(manifest) as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    rows = [r for r in rows if r.get("event") == "pause" and r.get("end_of_turn") in (True, False)]
    rows.sort(key=lambda r: hashlib.sha1(str(r["id"]).encode()).hexdigest())
    return rows if count is None else rows[:count]


def fit_head(x: torch.Tensor, y: torch.Tensor, epochs: int = 40, seed: int = 20261213):
    """A small head on the descriptions. One clip in ten is set aside to choose the epoch. Returns a function from
    descriptions to log-odds."""
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(x), generator=generator)
    held, kept = order[: len(x) // 10], order[len(x) // 10:]
    x = x.float()
    mean, std = x[kept].mean(0), x[kept].std(0).clamp_min(1e-6)
    torch.manual_seed(seed)
    net = small_head(x.shape[1], 1)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    loss_of = nn.BCEWithLogitsLoss()
    scale = lambda rows: (rows.float() - mean) / std
    best, best_state = float("inf"), None
    for _ in range(epochs):
        net.train()
        shuffled = kept[torch.randperm(len(kept), generator=generator)]
        for i in range(0, len(shuffled), 256):
            index = shuffled[i:i + 256]
            optimizer.zero_grad()
            loss_of(net(scale(x[index])).squeeze(-1), y[index].float()).backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            check = float(loss_of(net(scale(x[held])).squeeze(-1), y[held].float())) if len(held) else 0.0
        if check < best:
            best, best_state = check, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()

    def answer(rows: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return net(scale(rows)).squeeze(-1)
    return answer


def _standing():
    path = Path(__file__).resolve().parents[2] / "eval" / "eot_bench.py"
    spec = importlib.util.spec_from_file_location("eot_bench", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.standing


def measure(log_odds: torch.Tensor, records: list[dict], standing=None) -> dict:
    """AUROC and, by the public benchmark's rules, the share of mid-turn pauses cut into at a 300 ms average wait."""
    standing = standing or _standing()
    score = torch.sigmoid(log_odds.float()).numpy().astype(np.float64)
    turn_end = np.array([bool(r["end_of_turn"]) for r in records])
    duration = np.array([float(r.get("pause_s") or 0.0) for r in records])
    numbers = standing(score, duration, turn_end)
    return {"clips": len(records), "auroc": auroc(score, turn_end), **numbers}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--body", action="append", required=True, metavar="NAME=FILE")
    parser.add_argument("--train", required=True, help="manifest directories, comma-separated")
    parser.add_argument("--val", required=True, help="manifest directories, comma-separated")
    parser.add_argument("--per-set", type=int, default=2500, help="training pauses taken from each set")
    parser.add_argument("--data-dir", default="training/data")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    out, data_dir, device = Path(args.out), Path(args.data_dir), torch.device(args.device)
    out.mkdir(parents=True, exist_ok=True)
    train = [r for d in args.train.split(",") for r in pick(Path(d) / "train.jsonl", args.per_set)]
    val = {Path(d).name: pick(Path(d) / "val.jsonl", None) for d in args.val.split(",")}
    y = torch.tensor([float(r["end_of_turn"]) for r in train])
    guard = SplitGuard(r for rows in val.values() for r in rows)
    guard.check_rows(train)
    data_key = fingerprint(input_version("bodies"), dataset_key(train, data_dir),
                           {s: dataset_key(rows, data_dir) for s, rows in val.items()})
    report_path = out / "report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    report = {k: v for k, v in report.items() if v.get("data_key") == data_key}
    standing = _standing()
    for spec in args.body:
        name, _, path = spec.partition("=")
        if Path(path).suffix == ".pt" and Path(path).name != "start.pt":
            guard.checkpoint(Path(path))
        body = load_body(name, path)
        digest = sha(Path(path))
        cache = out / f"{name}-{fingerprint(digest, data_key)}.pt"
        if cache.exists():
            reads = torch.load(cache)
        else:
            reads = {"train": read(body, train, data_dir, device, args.workers),
                     **{s: read(body, rows, data_dir, device, args.workers) for s, rows in val.items()}}
            torch.save(reads, cache)
        answer = fit_head(reads["train"]["x"], y)
        entry = {"file": str(path), "sha256": digest, "data_key": data_key, "encoder_parameters": body.parameters, "positions": body.encoder.config.max_source_positions,
                 "width": body.encoder.config.d_model, "train_clips": len(train), "fitted": {}, "shipped_head": {}}
        for s, rows in val.items():
            entry["fitted"][s] = measure(answer(reads[s]["x"]), rows, standing)
            if "native" in reads[s]:
                entry["shipped_head"][s] = measure(reads[s]["native"], rows, standing)
        report[name] = entry
        report_path.write_text(json.dumps(report, indent=1))
        body.encoder.to("cpu")
        print(name, json.dumps({s: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}
                                for s, m in entry["fitted"].items()}), flush=True)


if __name__ == "__main__":
    main()
