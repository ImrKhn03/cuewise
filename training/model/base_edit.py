"""Exploratory validation after the original Base checkpoint missed the English gate.

Scale only the encoder's training delta against its own starting checkpoint.
Leave all trained heads intact. No test split or automatic promotion.
"""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .base_gate import CALLS, LANGUAGES, gates, score
from .bodies import Body, BodyClips, pick
from .integrity import SplitGuard, sha, training_sources, record_sources
from .network import load_checkpoint, net_for
from .metrics import auroc
from .weightspace import require_compatible


def scale_encoder(start, end, factor):
    require_compatible(start, end)
    if not 0 < factor < 2:
        raise ValueError("expected a positive scale below two")
    return {n: torch.lerp(start[n].float(), v.float(), factor).to(v) if n.startswith("encoder.") else v
            for n, v in end.items()}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--root", type=Path, default=Path("training/data"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    start, end = (Path("runs/base-4s") / name for name in ("start.pt", "last.pt"))
    ref = json.loads(Path("runs/base-4s-validation.json").read_text())
    paths = {n: args.root / "manifests" / n / "val.jsonl" for n in (*LANGUAGES, *CALLS)}
    if ref["sha256"] != {n: sha(p) for n, p in {**paths, "candidate": end, "reference": Path("runs/v0.8/fast.pt")}.items()}:
        raise ValueError("reference changed")
    data = {n: pick(p, None) for n, p in paths.items()}
    sources = training_sources(end)
    SplitGuard(r for rows in data.values() for r in rows).check(sources)
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(start=sha(start), end=sha(end), scales=[.875, .75, 1.125],
                  plan="Evaluate English and Hindi only. Keep the closest passing scale to 1 for a call screen. "
                       "Same thresholds as the original validation gate. No test look. Other 21 languages unmeasured.",
                  results={})
    (args.out / "plan.json").write_text(json.dumps(report, indent=2))
    a, b = [torch.load(p, map_location="cpu", weights_only=True) for p in (start, end)]
    base = load_checkpoint(end).eval()
    body = Body("base", base.encoder, leading=False, native=base)
    clips = {n: list(DataLoader(BodyClips(data[n], args.root, body), batch_size=16, num_workers=0)) for n in LANGUAGES}
    selected = None
    for scale in report["scales"]:
        state = scale_encoder(a, b, scale)
        model = net_for(state)
        model.load_state_dict(state)
        model.eval().to(args.device)
        result = report["results"][str(scale)] = {}
        for n in LANGUAGES:
            logits = torch.cat([model(x.to(args.device))["end_of_turn"].cpu() for x in clips[n]])
            if not torch.isfinite(logits).all():
                raise ValueError("invalid score")
            result[n] = {"auroc": auroc(logits.sigmoid().numpy(), [r["end_of_turn"] for r in data[n]])}
        print(scale, result, flush=True)
        if min(x["auroc"] for x in result.values()) >= .97 and (selected is None or abs(1-scale) < abs(1-selected)):
            selected = scale
    report["selected"] = selected
    path = args.out / "edited.pt"
    # Retain the predefined first edit for inspection even when the screen fails.
    report["saved_scale"] = selected or report["scales"][0]
    torch.save(scale_encoder(a, b, report["saved_scale"]), path)
    record_sources(path, sources)
    report["sha256"] = sha(path)
    if selected:
        result = report["results"][str(selected)]
        result.update(score(path, {n: data[n] for n in CALLS}, args.root, args.device))
        report["checks"] = gates(result, ref["reference"])
    (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print("selected", selected, report.get("checks"))


if __name__ == "__main__":
    main()
