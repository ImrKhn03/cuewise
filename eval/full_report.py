"""Consolidate local v0.9.2 results, verifying that each replay used the intended graph."""
import hashlib
import json
from pathlib import Path

ROOT = Path("runs/full-v092")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def require(condition, what):
    if not condition:
        raise ValueError(f"invalid measurement record: {what}")


def main():
    def collect(folder, names):
        return {name: json.loads((folder / (name + ".json")).read_text()) for name in names}

    report = collect(ROOT, ("plan", "extension", "fresh", "extended", "fresh-turns",
                            "muted", "selection", "package", "fresh-skills", "scripted"))
    report["plan_files"] = {name: (ROOT / (name + ".json")).read_text() for name in ("plan", "extension")}
    for key, name in (("fresh", "plan"), ("extended", "extension")):
        require(report[key]["plan"] == sha(ROOT / (name + ".json")), name)
    path = ROOT / "client"
    client = report["client"] = collect(path, ("package", "fresh-skills", "scripted", "overlap",
                                             "cadence", "node", "control", "concurrency-1", "concurrency-2"))
    parent = report["plan"]["source"]
    require(sha("runs/full-v09/voice/cuewise-full.onnx") == report["fresh-turns"]["graphs"][0]
            == report["selection"]["parent_sha256"] == parent == report["muted"]["model"], "source")
    for folder, group in ((ROOT, report), (path, client)):
        digest = sha(folder / "cuewise-full.onnx")
        require(group["package"]["parent"] == parent == group["fresh-skills"]["source"], "parent")
        require(digest == group["package"]["sha256"] == group["fresh-skills"]["candidate"]
                == group["scripted"]["graphs"]["candidate"], "candidate")
    require(client["package"]["unguarded"] == report["package"]["sha256"], "first edit")
    require(report["selection"]["weights"] == report["package"]["weights"] == sha(ROOT / "correction.npz"),
            "residual weights")
    require(client["package"]["sha256"] == client["cadence"]["candidate"] == client["overlap"]["candidate"],
            "replayed graph")
    require(client["cadence"]["runtime"] == sha("python/cuewise/runtime.py"), "prediction code")
    require(client["cadence"]["inputs"] == report["fresh-turns"]["inputs"], "pause inputs")
    for key in ("echo_inputs", "floor_inputs", "historical_inputs"):
        require(client["fresh-skills"][key] == report["fresh-skills"][key], key)
    require(client["scripted"]["wav_sha256"] == report["scripted"]["wav_sha256"], "scripted inputs")
    for key in ("node", "control", "concurrency-1", "concurrency-2"):
        require(client[key]["n"] == 128, key)
    require(json.loads((ROOT / "timers.json").read_text()) == json.loads(Path("docs/timer-audit.json").read_text()),
            "fixed timers")
    report["files"] = {file: sha(file) for file in (
        "docs/timer-audit.json", "eval/confirm_timers.py", "eval/node_windows.py",
        "js/full-latency.mjs", "js/full-concurrency.mjs", "js/cuewise.mjs", "js/voice.mjs",
        "python/cuewise/runtime.py", "python/cuewise/worker.py", "python/cuewise/policy.py",
        "python/cuewise/cue.py", "training/model/duplex_features.py", "eval/full_report.py")}
    with Path("docs/full-v092.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
