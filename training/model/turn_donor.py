"""Step 4. Screen frozen donor features on the first pause only.

PYTHONPATH=training:python .venv-train/bin/python -m model.turn_donor mini
PYTHONPATH=training:python .venv-train/bin/python -m model.turn_donor base

Screen 1.28 s of the available past without adding any lookahead. Measure
the extra CPU time per read. Do not package a donor on a failed screen.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort

from . import turn_prosody as A, turn_compare as compare
from .integrity import sha

SOURCE = A.ROOT / "outside"
FILES = {"mini":SOURCE/"turn-1-mini/turn-1-mini.step.onnx", "base":SOURCE/"whisper-base/model.safetensors"}
FRAMES = 128
SAMPLES = FRAMES * 160


def stream(session, pcm):
    """Reset the whole streaming state between recordings."""
    names = [i.name for i in session.get_inputs()[1:]]
    states = [np.zeros(i.shape, np.float32) for i in session.get_inputs()[1:]]
    for block in A.runtime.window(pcm)[-SAMPLES:].reshape(-1, 2560):
        feeds = dict(zip(names, states, strict=True))
        _, *states = session.run(None, dict(audio=block[None], **feeds))
    hidden = states[-1]
    return np.concatenate([hidden[-k:].mean(0) for k in (8, 25, 60)])


class Mini:
    batch = 1

    def __init__(self):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(FILES["mini"]), opts, providers=["CPUExecutionProvider"])
        names = [x.name for x in self.session.get_outputs()[1:]]
        if names != ["new_" + x.name for x in self.session.get_inputs()[1:]]:
            raise ValueError("unexpected donor states")

    def prepare(self, audio):
        return audio

    def run(self, batch):
        return np.stack([stream(self.session, audio) for audio in batch])


class Base:
    batch = 32

    def __init__(self):
        import torch
        from .bodies import open_encoder
        torch.set_num_threads(4)
        self.torch = torch
        self.net = open_encoder(FILES["base"]).eval()
        # A separate frozen copy of the first 64 positions. No decoder.
        self.net.config.max_source_positions = FRAMES//2
        self.net.embed_positions = torch.nn.Embedding.from_pretrained(
            self.net.embed_positions.weight[:FRAMES//2].detach().clone(), freeze=True)

    def prepare(self, audio):
        return A.runtime.features(audio)[0, :, -FRAMES:]

    def run(self, batch):
        with self.torch.inference_mode():
            hidden = self.net(self.torch.from_numpy(np.stack(batch))).last_hidden_state
            return self.torch.cat([hidden[:, -k:].mean(1) for k in (8, 25, 60)], 1).cpu().numpy()


def measure(net):
    # Warm CPU timings on one read at a time. Exclude the shared feature extractor.
    rng = np.random.default_rng(8)
    times = []
    for _ in range(36):
        data = net.prepare(rng.normal(0, .05, A.runtime.WINDOW).astype(np.float32))
        start = perf_counter()
        net.run([data])
        times.append(1000*(perf_counter() - start))
    return dict(median=float(np.median(times[4:])), p95=float(np.percentile(times[4:], 95)))


def experiment(kind):
    path = FILES[kind]
    expected = {name:digest for digest,name in (r.split() for r in (SOURCE/"SHA256SUMS").read_text().splitlines())}
    if expected[str(path)] != sha(path):
        raise ValueError("changed weights")
    folder = A.POOL.parent / ("donor-" + kind)
    folder.mkdir(exist_ok=True)
    identity = dict(code=sha(__file__), donor=sha(path), reader=sha(A.parent.__file__),
                    runtime=sha(A.runtime.__file__), extractor=sha(A.runtime.compute_whisper_log_mel_features.__code__.co_filename))
    net = Mini() if kind == "mini" else Base()
    cost = measure(net)
    print("incremental CPU ms", cost, flush=True)

    def features(name, rows, info):
        cache = folder / (name+".npz")
        tag = dict(identity, pool=info["npz_sha256"])
        if not cache.exists():
            x, batch = [], []
            for i, row in enumerate(rows):
                ms, audio = next(A.pool.clips(row, A.ROOT))
                if ms != 200:
                    raise ValueError("incorrect first read")
                batch.append(net.prepare(audio))
                if len(batch) == net.batch or i+1 == len(rows):
                    x.append(net.run(batch))
                    batch = []
                if (i+1) % 1000 == 0:
                    print(name, i+1, "/", len(rows), flush=True)
            np.savez(cache, x=np.vstack(x))
            cache.with_suffix(".json").write_text(json.dumps(dict(tag, digest=sha(cache))))
        if json.loads(cache.with_suffix(".json").read_text()) != dict(tag, digest=sha(cache)):
            raise ValueError("stale donor cache")
        print(name, len(rows), flush=True)
        with np.load(cache, allow_pickle=False) as data:
            return data["x"]

    compare.compare(folder, features, dict(identity, added_cpu_ms=cost))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=FILES)
    experiment(parser.parse_args().kind)
