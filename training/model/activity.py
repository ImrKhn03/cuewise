"""Causal near-term speech activity. Offline teacher targets never enter the runtime."""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from cuewise._whisper_features import _MEL_FILTERS, _HANN_WINDOW, _power_spectrogram
from prepare_duplex import SILERO, Silero
from .augment import noise, telephone
from .data import read_window
from .full_records import ROOT, records, sample, guard
from .integrity import sha, dataset_key
from .duplex_guard import FINAL

WORK = Path("runs/full-v093")
PLAN = WORK / "plan.json"
EXTRA = ROOT / "full_v092_val/extended.jsonl"
RATE = 16000
# Five width-three convolutions, receptive field 31 frames, last centre 20 ms ago.
DILATIONS = (1, 1, 2, 4, 7)
WIDTH = 1 + 2 * sum(DILATIONS)


def network():
    layers = []
    for i, dilation in enumerate(DILATIONS):
        layers.extend((nn.Conv1d(80 if i == 0 else 32, 32, 3, dilation=dilation),
                       nn.BatchNorm1d(32), nn.SiLU()))
    return nn.Sequential(*layers, nn.Conv1d(32, 1, 1))


def spectrogram(x):
    power = _power_spectrogram(x, _HANN_WINDOW, 400, 160)
    return (1 + .25*np.log10(np.maximum(1e-10, _MEL_FILTERS.T @ power))).astype('f')


def streams(split):
    if split == "check":
        groups = [([json.loads(r) for r in EXTRA.read_text().splitlines()], 10)]
    else:
        groups = [(records(n, split), cap) for n, cap in
                  ([("perit",18), ("otospeech_task",30), ("open_yap",14), ("otospeech_280h",50)]
                   if split == "train" else [("perit",7), ("otospeech_task",4), ("open_yap",1)])]
    result = []
    for group, cap in groups:
        calls = {}
        for r in sample(group,len(group)):
            if r["split"] != ("train" if split == "train" else "val"):
                raise ValueError("wrong split")
            if r["session"] not in calls and len(calls) >= cap:
                continue
            calls.setdefault(r["session"], {})[r["speaker"]] = r
        for pair in calls.values():
            result.extend(pair.values())
    return result


def extract(rows, teacher, split):
    rng = np.random.default_rng(381)
    audio, probs = [], []
    # Each stream has 2000 steps (40s), teacher output every 32ms.
    for i, row in enumerate(rows):
        x = read_window(ROOT / row["audio_path"], 25., 65.)
        if len(x) != RATE * 40:
            raise ValueError("short stream")
        y = teacher.probabilities(x)
        if split == "train":
            if rng.random() < .25:
                x = telephone(x, rng)
            if rng.random() < .45:
                x = noise(x, rng, (6.,32.))
        # Full and short calls use a fixed scale difference. Train across gains.
        x = x / np.sqrt(x.var()+1e-7)
        mel = spectrogram(x)[:, :4000]
        mel = np.maximum(mel, mel.max() - 2.)
        audio.append(mel)
        probs.append(y)
        if (i+1) % 40 == 0:
            print(split,i+1,flush=True)
    return torch.tensor(np.stack(audio)), torch.tensor(np.stack(probs))


def aligned(model, pair):
    x,y = pair
    # A teacher read ending at 32*k ms maps to the last complete 10ms step.
    times = torch.arange(1,y.shape[1]+1)*32
    indices = times//10 - WIDTH - 1
    valid = times >= 640
    return model(x)[:,0,indices[valid]], y[:,valid]


def stats(pred, truth):
    y, p = truth >= .5, pred >= .5
    tp, fp, fn, tn = [int(v.sum()) for v in (p&y,p&~y,~p&y,~p&~y)]
    return dict(tp=tp,fp=fp,fn=fn,tn=tn, recall=tp/max(tp+fn,1), fpr=fp/max(fp+tn,1),
                f1=2*tp/max(2*tp+fp+fn,1))


def main():
    torch.set_num_threads(2)
    torch.manual_seed(527)
    if sha(FINAL) != json.loads(PLAN.read_text())["parent"] or (WORK/"activity.npz").exists():
        raise ValueError("check graph or output")
    rows = {s:streams(s) for s in ("train","val","check")}
    guard(rows["val"]+rows["check"]).check_rows(rows["train"])
    info = dict(code=sha(__file__),teacher=sha(SILERO),plan=sha(PLAN),
                inputs={k:dataset_key(v,ROOT) for k,v in rows.items()},
                tracks={k:len(v) for k,v in rows.items()},epochs=[])
    print(info,flush=True)
    teacher = Silero()
    dev = extract(rows["val"],teacher,"val")
    train = extract(rows["train"],teacher,"train")
    net = network()
    opt = torch.optim.AdamW(net.parameters(),lr=.003)
    best = -1
    for epoch in range(12):
        net.train()
        if epoch in (7,10):
            opt.param_groups[0]['lr'] *= .3
        # Random short excerpts, with different acoustic gains.
        for _ in range(120):
            b = 24
            idx = torch.randint(len(train[0]), (b,))
            step = torch.randint(0, 110, (b,))
            x = train[0][idx[:,None],:,32*step[:,None]+torch.arange(320)].transpose(1,2)
            y = train[1][idx[:,None],10*step[:,None]+torch.arange(100)]
            z,t = aligned(net, (x+torch.rand(b,1,1)*.6-.25,y))
            loss = nn.functional.binary_cross_entropy_with_logits(z,t)
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            z,y = aligned(net,dev)
            m = stats(z.sigmoid(),y)
            info["epochs"].append(m)
            print(epoch,m,flush=True)
            if m["f1"] > best:
                best = m["f1"]
                info["epoch"] = epoch
                weights = {k:v.detach().numpy().copy() for k,v in net.state_dict().items()}
    with (WORK/"activity.npz").open("xb") as f:
        np.savez(f,**weights)
    info["weights"] = sha(WORK/"activity.npz")
    with (WORK/"activity.json").open("x") as f:
        json.dump(info,f,indent=2)


if __name__ == "__main__":
    main()
