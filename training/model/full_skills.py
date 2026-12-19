"""Deterministic skill probes for a single all-output ONNX model. No test rows."""
import argparse
import json

import numpy as np
from cuewise import runtime
from .augment import noise
from .data import PauseDataset, read_window
from .echo_data import EchoDataset, mix
from .echoed import with_echo
from .full_records import ROOT, OUT, GRAPH, FLOOR, OUTPUTS, sample, records, guard, session
from .integrity import fingerprint, sha, dataset_key
from prepare_derived import partner


def probe_rows():
    groups = {}
    for name in FLOOR:
        rows = sample([r for r in records(name) if r["overlap_class"] in ("backchannel", "barge_in")], 256)
        groups[name] = groups[name + "_mixed"] = rows
    for name in ("smart_turn", "smart_turn_hin"):
        groups[name] = sample(records(name), 224)
    groups["open_yap_rate"] = sample(records("open_yap_rate"), 256)
    for name in ("perit_silence", "otospeech_task_silence"):
        rows = sample([r for r in records(name) if r["event"] == "pause"], 96)
        groups[name] = groups[name + "_noise"] = rows
        for suffix in ("_g723", "_opus8k"):
            by_id = {r["id"]: r for r in records(name + suffix)}
            groups[name + suffix] = [by_id[r["id"]] for r in rows]
    groups["echo"] = sample(records("echo"), 512)
    return groups


def spectrum(x):
    """Per-band statistics on the same 80 x 800 input the deployed encoder uses."""
    return np.concatenate([x.mean(2), x.std(2), x.max(2), x.min(2)], axis=1)


def clips(name, rows):
    data = PauseDataset.__new__(PauseDataset)
    data.data_dir = ROOT
    echo = EchoDataset(ROOT / "manifests/echo/val.jsonl", ROOT, False)
    for i, r in enumerate(rows):
        rng = np.random.default_rng((20261213, i))
        reference = None
        if name == "echo":
            caller, agent = echo.sides(r)
            mic, reference, y, _ = mix(caller, agent, r["kind"], r.get("agent_active", True), rng)
        else:
            mic = data.audio(r)
            if name.endswith("_mixed"):
                agent = read_window(ROOT / partner(r["audio_path"]), r["audio_start"], r["audio_end"])
                reference = np.pad(agent, (0, max(0, len(mic) - len(agent))))[:len(mic)]
                mic = with_echo(mic, reference, rng)
            elif name.endswith("_noise"):
                mic = noise(mic, rng, (0., 15.))
            if r.get("overlap_class"):
                y = r["overlap_class"] == "barge_in"
            elif name == "open_yap_rate":
                y = r["speaking_rate"]
            else:
                y = r["end_of_turn"]
        yield mic, reference, y


def manifest_key(groups):
    from pathlib import Path
    from . import data, echo_data, echoed, augment
    return fingerprint(sha(GRAPH), [sha(Path(p)) for p in (__file__, data.__file__, echo_data.__file__,
        echoed.__file__, augment.__file__, runtime.compute_whisper_log_mel_features.__code__.co_filename)],
        {name: dataset_key(rows, ROOT, paired=name.endswith("_mixed")) for name, rows in groups.items()})


def read(group, key):
    path = OUT / "skills" / f"{group}.npz"
    if path.with_suffix(".sha256").read_text() != sha(path):
        raise ValueError("changed skill cache")
    with np.load(path, allow_pickle=False) as z:
        if z["key"].item() != key:
            raise ValueError("stale skill cache")
        return {k: z[k] for k in z.files if k != "key"}


def main():
    groups = probe_rows()
    guard(r for rows in groups.values() for r in rows)
    key = manifest_key(groups)
    model = session()
    silence = runtime.features(np.zeros(0, np.float32))
    folder = OUT / "skills"
    folder.mkdir(exist_ok=True)
    for name, rows in groups.items():
        path = folder / f"{name}.npz"
        if path.exists():
            read(name, key)
            continue
        outputs = []
        for mic, ref, truth in clips(name, rows):
            x = runtime.features(mic)
            agent = runtime.features(ref) if ref is not None else silence
            y = model.run(OUTPUTS, {"input_features": x, "agent_features": agent})
            outputs.append([*y, spectrum(x), np.array([truth])])
        values = {k: np.concatenate(v) for k, v in zip([*OUTPUTS, "spectrum", "truth"], zip(*outputs))}
        if not all(np.isfinite(v).all() for v in values.values()):
            raise ValueError(f"invalid output on {name}")
        np.savez(path, key=key, **values)
        path.with_suffix(".sha256").write_text(sha(path))
        print(name, len(rows), flush=True)


if __name__ == "__main__":
    main()
