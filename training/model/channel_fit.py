"""Fit narrowband and background-noise corrections on train audio only."""
import json
import numpy as np
import torch

from cuewise import runtime
from .augment import phone_line, noise
from .data import PauseDataset
from .full_records import OUT, ROOT, guard, records, sample
from .full_skills import spectrum
from .integrity import dataset_key, sha


def fit(x, y, ridge=.01):
    x, y = (torch.as_tensor(t, dtype=torch.float64) for t in (x, y))
    center = x.mean(0)
    scale = x.std(0).clamp_min(.01)
    standardized = (x - center) / scale
    w = torch.zeros((x.shape[1], y.shape[1]), dtype=x.dtype, requires_grad=True)
    b = torch.zeros(y.shape[1], dtype=x.dtype, requires_grad=True)
    optimizer = torch.optim.LBFGS([w, b], max_iter=125, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(standardized @ w + b, y)
        loss = loss + ridge * w.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    raw = w.detach() / scale[:, None]
    return raw.float().numpy(), (b.detach() - center @ raw).float().numpy()


def main():
    torch.set_num_threads(1)
    domains = ("perit_silence", "otospeech_task_silence", "open_yap_silence", "otospeech_280h_silence")
    held = guard(r for n in domains for r in records(n))
    rows = [r for n in domains for r in sample([x for x in records(n, "train") if x["event"] == "pause"], 100)]
    held.check_rows(rows)
    if not all(r["split"] == "train" for r in rows):
        raise ValueError("training rows only")
    x, y = [], []
    dataset = PauseDataset.__new__(PauseDataset)
    dataset.data_dir = ROOT
    for i, r in enumerate(rows):
        rng = np.random.default_rng((20261213, i))
        original = dataset.audio(r)
        noisy = noise(original, rng, (0, 15))
        for label, audio in enumerate((original, noisy)):
            for line, clip in enumerate((audio, phone_line(audio, rng))):
                x.append(spectrum(runtime.features(clip))[0])
                y.append([line, label])
    w, b = fit(np.stack(x), np.stack(y))
    path = OUT / "channels.npz"
    with path.open("xb") as f:
        np.savez(f, w=w, b=b)
    report = {"train": len(rows), "features": len(x), "inputs": dataset_key(rows, ROOT),
              "sha256": sha(path)}
    path.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
