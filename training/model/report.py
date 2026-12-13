"""Training report for one run: what was trained, on what, and whether each epoch beat the starting point.

    PYTHONPATH=training:python .venv-train/bin/python -m model.report runs/v0-ami

Reads <run>/config.json and <run>/metrics.jsonl (plus <run>/start.json, the starting-point evaluation, when the
run did not log epoch 0 itself) and writes <run>/report.json and <run>/report.md. `train.py` calls it at the end
of every run.

The starting point is the model before any training. With a Smart Turn warm start its end-of-turn head *is*
Smart Turn v3.2, so the change from epoch 0 on the same validation set is the improvement over Smart Turn. The new
heads start random, so their epoch-0 numbers are only a chance-level floor.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

HEADS = ("end_of_turn", "will_continue")


def _rows(run: Path) -> tuple[list[dict], dict[int, dict]]:
    steps, epochs = [], {}
    for line in (run / "metrics.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if "val" in row:
            epochs[int(row["epoch"])] = row
        elif "loss" in row:
            steps.append(row)
    start = run / "start.json"
    if 0 not in epochs and start.exists():
        saved = json.loads(start.read_text())
        epochs[0] = {"epoch": 0, "step": 0, "val": saved["val"], **({"val_sets": saved["val_sets"]} if "val_sets" in saved else {})}
    return steps, epochs


def _score(val: dict) -> float | None:
    values = [val[h]["auroc"] for h in HEADS if val.get(h, {}).get("auroc") is not None]
    return statistics.mean(values) if values else None


def _summary(val: dict) -> dict:
    eot, cont, floor = val.get("end_of_turn", {}), val.get("will_continue", {}), val.get("floor", {})
    if eot.get("auroc") is None and (val.get("complete") or {}).get("auroc") is not None:
        eot = val["complete"]  # a "sentence complete" set: its turn-end column shows the complete head
    return {"eot_auroc": eot.get("auroc"), "eot_false_cutoff": eot.get("false_cutoff_rate"), "eot_ece": eot.get("ece"),
            "continue_auroc": cont.get("auroc"), "floor_accuracy": floor.get("accuracy"),
            "recall_backchannel": floor.get("recall_backchannel"), "recall_barge_in": floor.get("recall_barge_in"),
            "recall_other": floor.get("recall_other"), "score": _score(val)}


def build(run: Path) -> dict:
    config = json.loads((run / "config.json").read_text())
    steps, epochs = _rows(run)
    table = {}
    for e, r in sorted(epochs.items()):
        table[e] = _summary(r["val"])
        if r.get("val_sets"):  # several validation sets: the run's score is their mean (train.validate)
            table[e]["score"] = statistics.mean(_score(v) for v in r["val_sets"].values() if _score(v) is not None)
    by_set = {e: {name: _summary(v) for name, v in r["val_sets"].items()} for e, r in sorted(epochs.items()) if r.get("val_sets")}
    trained = {e: s for e, s in table.items() if e > 0 and s["score"] is not None}
    best = max(trained, key=lambda e: trained[e]["score"]) if trained else None
    start = table.get(0)
    compare = run / "compare-test.json"
    report = {"run": run.name, "config": config, "epochs": table, "val_sets": by_set, "best_epoch": best,
              "test_vs_smart_turn": json.loads(compare.read_text()) if compare.exists() else None,
              "planned_epochs": config.get("epochs"), "completed_epochs": len(trained),
              "train_seconds": steps[-1].get("elapsed_s") if steps else None,
              "start_is_smart_turn": bool(config.get("warm_start"))}
    if steps:
        tail = steps[-10:]
        report["loss"] = {"first": {k: steps[0].get(k) for k in ("loss", *HEADS, "floor")},
                          "last10_mean": {k: statistics.mean(r[k] for r in tail if k in r) for k in ("loss", *HEADS, "floor")
                                          if any(k in r for r in tail)}}
    if best is not None and start:
        b = trained[best]
        report["vs_start"] = {k: (b[k] - start[k]) if b[k] is not None and start[k] is not None else None
                              for k in ("eot_auroc", "eot_false_cutoff", "eot_ece", "continue_auroc")}
    if len(trained) >= 2:
        last, previous = sorted(trained)[-1], sorted(trained)[-2]
        report["last_epoch_score_change"] = trained[last]["score"] - trained[previous]["score"]
    return report


def _f(value, digits=3, percent=False, signed=False) -> str:
    if value is None:
        return "–"
    if percent:
        return f"{value * 100:+.1f} pp" if signed else f"{value * 100:.1f}%"
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


def findings(report: dict) -> list[str]:
    """Plain statements computed from the numbers; no judgement beyond what the table shows."""
    lines, best, change = [], report["best_epoch"], report.get("vs_start")
    if report["completed_epochs"] < (report["planned_epochs"] or 0):
        lines.append(f"Incomplete: {report['completed_epochs']} of {report['planned_epochs']} epochs evaluated.")
    if best is None:
        return lines + ["No trained epoch was evaluated."]
    if report["config"].get("merge") and report.get("val_sets", {}).get(0) and report["val_sets"].get(1):
        # a weight-space build: no epochs; say what changed against the base on every validation set
        for name, after in report["val_sets"][1].items():
            before = report["val_sets"][0].get(name, {})
            lines.append(f"Validation set {name}, base → chosen build: end-of-turn AUROC {_f(before.get('eot_auroc'))} → "
                         f"{_f(after['eot_auroc'])}, false cut-offs at 90% of turn ends caught "
                         f"{_f(before.get('eot_false_cutoff'), percent=True)} → {_f(after['eot_false_cutoff'], percent=True)}.")
    elif change is None:
        lines.append("No starting-point evaluation, so improvement over the start is unknown. "
                     "Run `python -m model.evaluate --run <run>` to add it.")
    else:
        who = "Smart Turn v3.2 (the warm start)" if report["start_is_smart_turn"] else "the untrained model"
        if report["config"].get("init"):
            who = "the build it started from"
        cut = change["eot_false_cutoff"]
        lines.append(f"End of turn, best epoch ({best}) vs {who} on the same validation set: AUROC "
                     f"{_f(change['eot_auroc'], signed=True)}, false cut-offs at 90% of turn ends caught "
                     f"{_f(cut, percent=True, signed=True)} ({'fewer' if cut is not None and cut < 0 else 'more or equal'}).")
    test = report.get("test_vs_smart_turn")
    for name, s in ((test or {}).get("sets") or {}).items():
        d, ci = s["delta"].get("false_cutoff@90"), s["ci95"].get("false_cutoff@90")
        if d is not None and ci:
            verdict = "better" if ci[1] < 0 else "worse" if ci[0] > 0 else "no clear difference"
            lines.append(f"Test set {name}: false cut-offs at 90% caught {_f(s['start']['false_cutoff@90'], percent=True)} (Smart Turn) "
                         f"→ {_f(s['trained']['false_cutoff@90'], percent=True)} ({_f(d, percent=True, signed=True)}, "
                         f"95% CI {ci[0] * 100:+.1f} to {ci[1] * 100:+.1f} pp): {verdict}.")
    delta = report.get("last_epoch_score_change")
    if delta is not None and abs(delta) < 0.005:
        lines.append(f"Plateau: the last epoch changed the validation score by {_f(delta, 4, signed=True)}; "
                     "more epochs on the same data are unlikely to help much.")
    elif delta is not None and delta < 0:
        lines.append(f"The last epoch was worse than the one before ({_f(delta, 4, signed=True)}); best.pt keeps epoch {best}.")
    return lines


def markdown(report: dict) -> str:
    c = report["config"]
    hours = f"{report['train_seconds'] / 3600:.1f} h" if report.get("train_seconds") else "–"
    if c.get("merge"):
        return _merge_markdown(report)
    out = [f"# Training report: {report['run']}", "",
           f"- Data: {c.get('manifests')} ({c.get('train_examples', '–'):,} train / {c.get('val_examples', '–'):,} validation examples)"
           if isinstance(c.get("train_examples"), int) else f"- Data: {c.get('manifests')}",
           f"- Start: the build {c['init']}" if c.get("init") else
           f"- Start: {'Smart Turn v3.2 weights' if report['start_is_smart_turn'] else 'random weights'}"
           f" ({c.get('warm_start_loaded', 0)} tensors copied)",
           f"- Settings: {c.get('epochs')} epochs, batch {c.get('batch')}, lr {c.get('lr')} (base) / {c.get('head_lr')} (new heads), "
           f"device {c.get('device')}, seed {c.get('seed')}",
           f"- Training time: {hours}; best epoch: {report['best_epoch'] if report['best_epoch'] is not None else '–'}", "",
           "## Findings", "", *[f"- {line}" for line in findings(report)], "",
           "## Validation by epoch", "",
           "Epoch 0 is the starting point before training. False cut-offs: share of mid-thought pauses scored at or above "
           "the threshold that catches 90% of real turn ends (lower is better).", "",
           "| Epoch | EoT AUROC | False cut-offs @90% | EoT ECE | Continue AUROC | Floor acc. | Backchannel / barge-in / other recall | Score |",
           "|---|---|---|---|---|---|---|---|"]
    for epoch, s in report["epochs"].items():
        mark = " (best)" if epoch == report["best_epoch"] else " (start)" if epoch == 0 else ""
        out.append(f"| {epoch}{mark} | {_f(s['eot_auroc'])} | {_f(s['eot_false_cutoff'], percent=True)} | {_f(s['eot_ece'])} | "
                   f"{_f(s['continue_auroc'])} | {_f(s['floor_accuracy'])} | {_f(s['recall_backchannel'], 2)} / "
                   f"{_f(s['recall_barge_in'], 2)} / {_f(s['recall_other'], 2)} | {_f(s['score'], 4)} |")
    if report.get("val_sets"):
        out += ["", "## Validation by set", "", "The run score is the mean of the set scores, so the best epoch must do well on every set.", "",
                "| Epoch | Set | EoT AUROC | False cut-offs @90% | EoT ECE | Continue AUROC |", "|---|---|---|---|---|---|"]
        for epoch, sets in report["val_sets"].items():
            for name, s in sets.items():
                out.append(f"| {epoch} | {name} | {_f(s['eot_auroc'])} | {_f(s['eot_false_cutoff'], percent=True)} | "
                           f"{_f(s['eot_ece'])} | {_f(s['continue_auroc'])} |")
    if "loss" in report:
        first, last = report["loss"]["first"], report["loss"]["last10_mean"]
        out += ["", "## Training loss", "", "| | Total | End of turn | Will continue | Floor |", "|---|---|---|---|---|",
                "| First batch | " + " | ".join(_f(first.get(k)) for k in ("loss", *HEADS, "floor")) + " |",
                "| Last 10 logged batches (mean) | " + " | ".join(_f(last.get(k)) for k in ("loss", *HEADS, "floor")) + " |"]
    if report.get("test_vs_smart_turn"):
        from .compare import markdown as compare_markdown
        body = compare_markdown(report["test_vs_smart_turn"]).split("\n", 2)[2]
        out += ["", "## Test sets vs Smart Turn v3.2 (best checkpoint)", "", body.rstrip()]
    return "\n".join(out) + "\n"


def _merge_markdown(report: dict) -> str:
    """A model built in weight space (model.merge): no epochs or loss, the base and the chosen build side by side."""
    merge, rows = report["config"]["merge"], {0: "Base", 1: "Chosen build"}
    out = [f"# Weight-space build report: {report['run']}", "",
           f"- Built without training ({merge['method']}) from: " + ", ".join(f"{n} ({p})" for n, p in merge["ingredients"].items()),
           f"- Chosen on validation: {merge['chosen']}. All candidates: merge.md",
           f"- Ingredients were trained on: {report['config'].get('trained_on') or 'not recorded'}", "",
           "## Findings", "", *[f"- {line}" for line in findings(report)], "",
           "## Validation by set", "",
           "Base: the starting point with the copied heads. False cut-offs: share of mid-thought pauses scored at or above "
           "the threshold that catches 90% of real turn ends (lower is better).", "",
           "| Model | Set | EoT AUROC | False cut-offs @90% | EoT ECE | Continue AUROC |", "|---|---|---|---|---|---|"]
    for epoch, sets in report["val_sets"].items():
        for name, s in sets.items():
            out.append(f"| {rows.get(epoch, epoch)} | {name} | {_f(s['eot_auroc'])} | {_f(s['eot_false_cutoff'], percent=True)} | "
                       f"{_f(s['eot_ece'])} | {_f(s['continue_auroc'])} |")
    if report.get("test_vs_smart_turn"):
        from .compare import markdown as compare_markdown
        out += ["", "## Test sets vs Smart Turn v3.2 (chosen build)", "",
                compare_markdown(report["test_vs_smart_turn"]).split("\n", 2)[2].rstrip()]
    return "\n".join(out) + "\n"


def write(run: Path) -> dict:
    report = build(run)
    (run / "report.json").write_text(json.dumps(report, indent=2))
    (run / "report.md").write_text(markdown(report))
    return report


if __name__ == "__main__":
    for path in sys.argv[1:]:
        print(markdown(write(Path(path))))
