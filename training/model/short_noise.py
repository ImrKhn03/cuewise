"""Refit the noise projection for variable amounts of zero padding using train data only."""
import json
import numpy as np
import torch

from cuewise import runtime
from .augment import noise, phone_line
from .channel_fit import fit
from .data import PauseDataset
from .full_records import OUT, ROOT, records, sample, guard
from .full_skills import spectrum
from .integrity import dataset_key, sha

WORK = OUT / "short-audio"
DOMAINS = ("perit_silence", "otospeech_task_silence", "open_yap_silence", "otospeech_280h_silence")


def examples(rows):
    source = PauseDataset.__new__(PauseDataset)
    source.data_dir = ROOT
    for i, row in enumerate(rows):
        rng = np.random.default_rng([8541, i])
        clean = source.audio(row)
        for duration in (rng.uniform(.6, 3.), rng.uniform(3., 7.5)):
            clip = clean[-int(duration * 16000):]
            if np.max(np.abs(clip)) < .002:
                continue
            pad = int(rng.choice([0, 0, 100, 300, 600])) * 16
            line = rng.random() < .3
            for label, x in enumerate((clip, noise(clip, rng, (0., 15.)))):
                if line:
                    x = phone_line(x, rng)
                features = runtime.features(np.pad(x, (0, pad)))
                yield spectrum(features)[0], [label]


def main():
    torch.set_num_threads(1)
    WORK.mkdir(exist_ok=True)
    path = WORK / "short.npz"
    if path.exists():
        raise FileExistsError(path)
    held = guard(r for n in DOMAINS for r in records(n))
    rows = [r for n in DOMAINS for r in sample([x for x in records(n, "train") if x["event"] == "pause"], 180)]
    held.check_rows(rows)
    if any(r["split"] != "train" for r in rows):
        raise ValueError("unexpected split")
    x, y = map(np.stack, zip(*examples(rows)))
    w, b = fit(x, y)
    with path.open("xb") as f:
        np.savez(f, w=w[:, 0], b=b[0])
    report = dict(training_windows=len(rows), features=len(x), inputs=dataset_key(rows, ROOT),
                  source=sha(__file__), sha256=sha(path))
    path.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
