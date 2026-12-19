"""Validation only. Apply the amended base-4s-eot-bench plan in runs/test-ledger.jsonl.
After training: PYTHONPATH=training:python .venv-train/bin/python -m model.base_gate
No test-set loader or automatic promotion.
"""
import argparse
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .bodies import Body, BodyClips, measure, pick
from .integrity import SplitGuard, sha
from .metrics import auroc
from .network import load_checkpoint

CALLS = ("perit_silence", "otospeech_task_silence", "open_yap_silence", "otospeech_280h_silence")
LANGUAGES = ("smart_turn", "smart_turn_hin")


def gates(candidate, reference):
    def improvement(name, minimum):
        a, b = (r[name]["cutoffs_at_300ms"] for r in (candidate, reference))
        return a is not None and b is not None and math.isfinite(a) and math.isfinite(b) and b - a >= minimum - 1e-12

    return {"support": improvement(CALLS[0], .02), "pooled": improvement("pooled", -.01),
            **{name: (candidate[name]["auroc"] or 0.) >= .97 for name in LANGUAGES}}


@torch.inference_mode()
def score(checkpoint, data, root, device):
    model = load_checkpoint(checkpoint).eval().to(device)
    if model.window_seconds != 4:
        raise ValueError("the comparison requires four-second checkpoints")
    body = Body(checkpoint.stem, model.encoder, leading=False, native=model)
    results, all_rows, all_logits = {}, [], []
    for name, rows in data.items():
        loader = DataLoader(BodyClips(rows, root, body), batch_size=16, num_workers=0)
        logits = torch.cat([model(x.to(device))["end_of_turn"].float().cpu() for x in loader])
        if not torch.isfinite(logits).all():
            raise ValueError(f"invalid scores for {name}")
        if name in CALLS:
            results[name] = measure(logits, rows)
            all_rows.extend(rows)
            all_logits.append(logits)
        else:
            results[name] = {"auroc": auroc(logits.sigmoid().numpy(), [r["end_of_turn"] for r in rows]),
                             "clips": len(rows)}
    results["pooled"] = measure(torch.cat(all_logits), all_rows)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, default=Path("runs/base-4s/last.pt"))
    parser.add_argument("--reference", type=Path, default=Path("runs/v0.8/fast.pt"))
    parser.add_argument("--data-dir", type=Path, default=Path("training/data"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=Path("runs/base-4s-validation.json"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a fresh report path")
    torch.set_num_threads(1)
    paths = {n: args.data_dir / "manifests" / n / "val.jsonl" for n in (*CALLS, *LANGUAGES)}
    data = {n: pick(path, None) for n, path in paths.items()}
    guard = SplitGuard(r for rows in data.values() for r in rows)
    files = {"candidate": args.candidate, "reference": args.reference}
    for path in files.values():
        guard.checkpoint(path)
    report = {"plan": "base-4s-eot-bench (amended)", "coverage": "English and Hindi only. 21 other languages unmeasured.",
              "sha256": {k: sha(p) for k, p in {**paths, **files}.items()}}
    for name, path in files.items():
        report[name] = score(path, data, args.data_dir, args.device)
    checks = report["checks"] = gates(report["candidate"], report["reference"])
    report["passed"] = all(checks.values())
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(report["coverage"], checks)
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
