"""Score the fixed local ElevenLabs clips. No network, fitting or threshold search."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from cuewise import Cuewise, Policy
from model.augment import landline, noise
from model.full_records import GRAPH
from synthetic_voice import OUT, SCRIPTS, VOICES

RATE = 16000
DELAYS = (40, 120, 260)
MODELS = {
    "smart": Path.home() / ".cache/cuewise/smart-turn-v3.2.onnx",
    "parent": GRAPH,
    "candidate": OUT.parent / "candidate/cuewise-full.onnx",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def trimmed(path):
    x, rate = sf.read(path, dtype="float32")
    if x.ndim != 1 or rate != RATE or not np.isfinite(x).all():
        raise ValueError(f"invalid audio: {path}")
    block = 160
    frames = np.pad(x, (0, -len(x) % block)).reshape(-1, block)
    power = (frames ** 2).mean(1)
    active = np.flatnonzero(power > power.max() * 10 ** (-36 / 10))
    if not len(active):
        raise ValueError(f"silent audio: {path}")
    return x[active[0] * block:(active[-1] + 1) * block]


def pause(model, x, repeated):
    deadline = 1500
    for ms in (200, 500, 800, 1200):
        if ms >= deadline:
            break
        cue = model.predict(np.pad(x, (0, ms * 16)), silence_ms=ms)
        if ms == 200:
            first = cue
        if not repeated:
            break
        if cue.action == "end_turn":
            deadline = ms
            break
        deadline = max(ms, cue.reply_after_ms)
    return first, deadline


def turns(model, clips, name):
    result = {}
    for condition in ("clean", "landline", "noise5"):
        for code in ("eng", "hin"):
            scores = []
            for (v, i), x in clips.items():
                language, kind, _ = SCRIPTS[i]
                if language != code or kind not in ("end", "partial"):
                    continue
                if condition == "landline":
                    x = landline(x)
                elif condition == "noise5":
                    x = noise(x, np.random.default_rng([321, v, i]), (5., 5.))
                cue, delay = pause(model, x, name == "candidate" and condition == "clean")
                scores.append((cue, kind == "end", delay))
            metrics = dict(n=len(scores), end_correct=sum((c.end_of_turn >= .5) == y for c, y, _ in scores))
            if name != "smart":
                metrics.update(language_correct=sum(c.language == code for c, _, _ in scores),
                               sentence_correct=sum((c.sentence_complete >= .5) == y for c, y, _ in scores),
                               phone_flags=sum(c.phone_line >= .5 for c, _, _ in scores),
                               noise_flags=sum(c.noise >= .5 for c, _, _ in scores))
            if name == "candidate" and condition == "clean":
                metrics.update(end_ms=[d for _, end, d in scores if end],
                               partial_ms=[d for _, end, d in scores if not end])
            result[condition + "_" + code] = metrics
    return result


def mixtures(clips):
    # Two playbacks per language and voice. Same returning echo in all three cases.
    for v in range(2):
        for i in (0, 2, 4, 6):
            ref = clips[v, i]
            for ms in DELAYS:
                lag = ms * 16
                echo = np.pad(ref[:-lag], (lag, 0)) * np.float32(10 ** (-15 / 20))
                rng = np.random.default_rng([558, v, i, ms])
                echo += rng.normal(0., .00015, len(ref)).astype(np.float32)
                yield "playback_only", echo, ref
                for j in ((8, 9) if i < 4 else (10, 11)):
                    caller = clips[1 - v, j][:12800]
                    if len(caller) > len(ref):
                        raise ValueError("short playback")
                    mic = echo.copy()
                    mic[-len(caller):] += caller
                    yield SCRIPTS[j][1], np.clip(mic, -1., 1.), ref


def duplex(model, clips):
    results = {}
    for kind, mic, ref in mixtures(clips):
        cue = model.predict(mic, agent_audio=ref, agent_speaking=True)
        counts = results.setdefault(kind, dict(n=0, echo_flags=0, interrupts=0))
        counts["n"] += 1
        counts["echo_flags"] += int(cue.echo >= .5)
        counts["interrupts"] += int(cue.action == "interrupt")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    models_group = parser.add_mutually_exclusive_group()
    models_group.add_argument("--short", action="store_true", help="replay the same clips with the short-audio update")
    models_group.add_argument("--pilot", action="store_true", help="score the first, more permissive guard")
    models_group.add_argument("--duplex", action="store_true", help="score the frozen duplex update offline")
    models_group.add_argument("--guarded", action="store_true", help="score the exported client graph offline")
    args = parser.parse_args()
    short = args.short or args.pilot
    models = MODELS.copy()
    package = OUT.parent / "package.json"
    threshold = .5
    if short:
        from model.short_build import BARGE, DEST, WORK
        path = WORK / DEST.name if args.pilot else DEST
        models = {"candidate": path}
        package = path.parent / "package.json"
        threshold = .425 if args.pilot else BARGE
    if args.duplex or args.guarded:
        from model.duplex_build import DEST
        if args.guarded:
            from model.duplex_guard import FINAL as DEST
        models = {"candidate": DEST}
        package = DEST.parent / "package.json"
        threshold = json.loads(package.read_text())["defaults"]["barge_in_threshold"]
    paths = {(v, i): OUT / "elevenlabs" / f"{v}-{i}.wav"
             for v in range(len(VOICES)) for i in range(len(SCRIPTS))}
    clips = {k: trimmed(path) for k, path in paths.items()}
    hashes = {p.name: digest(p) for p in paths.values()}
    if len(set(hashes.values())) != len(paths):
        raise ValueError("duplicate audio")
    report = dict(clips=len(clips), input_characters=sum(len(s) for _, _, s in SCRIPTS) * len(VOICES),
                  voices=VOICES, tts_model="eleven_multilingual_v2", delays_ms=DELAYS,
                  wav_sha256=hashes, generator_sha256=digest(Path(__file__).with_name("synthetic_voice.py")),
                  barge_threshold=threshold, graphs={k: digest(path) for k, path in models.items()})
    if report["graphs"]["candidate"] != json.loads(package.read_text())["sha256"]:
        raise ValueError("unexpected model")
    if (short or args.duplex or args.guarded) and hashes != json.loads((OUT / "elevenlabs.json").read_text())["wav_sha256"]:
        raise ValueError("different synthetic recordings")
    for name, path in models.items():
        model = Cuewise.load(path, policy=Policy(barge_in_threshold=threshold), threads=4)
        result = report[name] = dict(turns=turns(model, clips, name))
        if name != "smart":
            result["duplex"] = duplex(model, clips)
        print(name, result, flush=True)
    target = "elevenlabs-short.json" if args.pilot else "elevenlabs-voice.json" if short else "elevenlabs.json"
    path = package.parent / "scripted.json" if args.duplex or args.guarded else OUT / target
    with path.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
