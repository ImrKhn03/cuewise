"""v0.9.8 language stage: the style-b language readout inside the v0.9.7 model file.

Codex fitted the style-b readout (runs/full-v098/language/style-b.npz) in closed form on development partitions and
stopped before putting it into a graph. Its weights have the same input as v0.9.7's readout (the 3712 encoder
statistics) and differ only in the projection, the bias and which columns belong to each language. So this is an
exact rewrite: three constants of the v0.9.7 graph are replaced and nothing else.

    score  every development row, the shipped v0.9.7 readout against style-b (numpy, from the feature cache)
    build  the new file, refusing it unless the old constants are the shipped readout
    check  every other output bit for bit against v0.9.7, the language output against numpy, and the speed

Development data only. The reserved pool stays closed: it is confirmed once, on the combined v0.9.8 candidate.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import helper as oh, numpy_helper as nh

from . import wide_select as L
from .integrity import sha

ROOT = Path(__file__).resolve().parents[2]
PARENT = ROOT / "runs" / "full-v097" / "candidate" / "cuewise-full.onnx"
WEIGHTS = L.OUT / "style-b.npz"
STAGE = ROOT / "runs" / "full-v098" / "language-stage"
NAMES = {"A": "regional.weight", "b": "regional.bias", "order": "regional.order"}
# Rows the shipped readout never saw: only these compare the two fairly (see wide_select.prior).
UNSEEN = ("more-long", "more-short", "common", "aug", "eng", "hin", "script", "common_new", "aug_new")
SPEECH = {"en_US": "I would like to check on my order, it has not arrived yet.",
          "de_DE": "Ich möchte meine Bestellung prüfen, sie ist noch nicht angekommen.",
          "es_ES": "Quiero revisar mi pedido, todavía no ha llegado.",
          "fr_FR": "Je voudrais vérifier ma commande, elle n'est pas encore arrivée.",
          "it_IT": "Vorrei controllare il mio ordine, non è ancora arrivato.",
          "pt_BR": "Eu gostaria de verificar meu pedido, ele ainda não chegou.",
          "hi_IN": "मैं अपना ऑर्डर देखना चाहता हूँ, वह अभी तक नहीं आया है।",
          "ja_JP": "注文を確認したいのですが、まだ届いていません。",
          "zh_CN": "我想查一下我的订单，还没有到。",
          "ko_KR": "주문을 확인하고 싶은데 아직 도착하지 않았어요.",
          "ru_RU": "Я хотел бы проверить свой заказ, он еще не пришел.",
          "nl_NL": "Ik wil mijn bestelling controleren, die is nog niet aangekomen."}


def readout() -> dict:
    """The style-b weights, refused unless they are the file Codex's record describes."""
    record = json.loads(WEIGHTS.with_suffix(".json").read_text())
    if sha(WEIGHTS) != record["weights"] or not record["eligible"]:
        raise ValueError("style-b.npz is not the fitted file its record describes")
    with np.load(WEIGHTS, allow_pickle=False) as f:
        return dict(f)


def shipped() -> dict:
    with np.load(L.F.WEIGHTS, allow_pickle=False) as f:
        return dict(f)


def score() -> dict:
    batch = L.W.assemble(True, True, ("natural", "short"))       # the rows style-b was selected on
    d = batch.data
    val = d.select(d.valid)
    before, after = (L.evaluate(val, L.logits(val, w)) for w in (shipped(), readout()))
    return dict(rows=int(len(val.y)), inputs=batch.inputs, before=before, after=after)


def build(out: Path) -> Path:
    model = onnx.load(str(PARENT))
    inits = {t.name: t for t in model.graph.initializer}
    old, new = shipped(), readout()
    for key, name in NAMES.items():
        if not np.array_equal(nh.to_array(inits[name]), old[key]):
            raise ValueError(f"{name} in v0.9.7 is not the shipped readout")
        value = np.asarray(new[key], dtype=nh.to_array(inits[name]).dtype)
        inits[name].CopyFrom(nh.from_array(value, name))
    if float(new["prior"]) != 0.0:
        raise ValueError("a non-zero prior has no place in this graph")
    for prop in model.metadata_props:
        if prop.key == "cuewise.language_readout":
            prop.value = "regional_style_v1"
    onnx.checker.check_model(model)
    out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out))
    return out


def speech(folder: Path) -> list[tuple[str, np.ndarray]]:
    """Real speech from this Mac's own voices, one per language it has. Nothing is downloaded."""
    listing = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, check=True).stdout.splitlines()
    clips = []
    for locale, text in SPEECH.items():
        voice = next((line.split(locale)[0].strip() for line in listing if f" {locale} " in f" {line} "), None)
        if not voice:
            continue
        path = folder / f"{locale}.wav"
        subprocess.run(["say", "-v", voice, "-o", str(path), "--data-format=LEI16@16000", text], check=True)
        raw = path.read_bytes()
        pcm = np.frombuffer(raw[raw.index(b"data") + 8:], "<i2").astype(np.float32) / 32768
        clips.append((locale, pcm))
    return clips


def sessions(path: Path, threads: int):
    import onnxruntime as ort
    model = onnx.load(str(path))
    model.graph.output.append(oh.make_tensor_value_info("regional.features", onnx.TensorProto.FLOAT, None))
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = threads, 1
    options.log_severity_level = 3
    return ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])


def check(out: Path, threads: int = 4, runs: int = 120) -> dict:
    sys.path.insert(0, str(ROOT / "python"))
    from cuewise import Cuewise
    from cuewise.runtime import features

    old, new = sessions(PARENT, threads), sessions(out, threads)
    names = [o.name for o in new.get_outputs()]
    w = readout()
    codes = next(p.value for p in onnx.load(str(out), load_external_data=False).metadata_props
                 if p.key == "cuewise.languages").split(",")
    rng = np.random.default_rng(98)
    with tempfile.TemporaryDirectory() as tmp:
        clips = speech(Path(tmp))
    clips += [(f"noise{i}", rng.normal(0, 0.05 * (i + 1), 16000 * (2 + i)).astype(np.float32)) for i in range(4)]
    clips += [("silence", np.zeros(16000 * 3, np.float32))]
    feeds = {i.name for i in new.get_inputs()}
    if feeds != {"input_features", "agent_features"}:
        raise ValueError(f"unexpected graph inputs {sorted(feeds)}")
    quiet = features(np.zeros(16000, np.float32))
    same, worst, rows = 0, 0.0, []
    # Each clip twice: with a silent agent, and with another clip playing as the agent (the echo path).
    pairs = [(label, pcm, quiet) for label, pcm in clips]
    pairs += [(f"{label}+agent", pcm, features(clips[(i + 1) % len(clips)][1])) for i, (label, pcm) in enumerate(clips)]
    for label, pcm, agent in pairs:
        x = {"input_features": features(pcm), "agent_features": agent}
        a, b = dict(zip(names, old.run(None, x))), dict(zip(names, new.run(None, x)))
        others = [n for n in names if n != "language"]
        same += all(np.array_equal(a[n], b[n]) for n in others)
        z = b["regional.features"].astype(np.float64) @ w["A"].astype(np.float64) + w["b"]
        per = z[:, w["order"]].max(axis=2)
        p = np.exp(per - per.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        worst = max(worst, float(np.abs(p - b["language"]).max()))
        if p.argmax() != b["language"].argmax():
            raise ValueError(f"{label}: the graph and numpy pick different languages")
        rows.append(dict(clip=label, before=codes[int(a["language"].argmax())], after=codes[int(b["language"].argmax())],
                         after_p=round(float(b["language"].max()), 3)))
    if same != len(pairs):
        raise ValueError(f"other outputs changed on {len(pairs) - same} of {len(pairs)} inputs")
    if worst > 1e-4:          # float32 in the graph against float64 here, over 3712 terms
        raise ValueError(f"the language output differs from numpy by {worst}")
    # Speed: both files, alternating, on one spoken input. Graph time only; features cost the same for both.
    x = {"input_features": features(clips[0][1]), "agent_features": quiet}
    timing = {"v0.9.7": [], "v0.9.8 language": []}
    for _ in range(10):
        old.run(None, x), new.run(None, x)
    for i in range(runs):
        for name, session in (("v0.9.7", old), ("v0.9.8 language", new))[:: 1 if i % 2 else -1]:
            started = time.perf_counter()
            session.run(None, x)
            timing[name].append((time.perf_counter() - started) * 1000)
    speed = {k: dict(p50=round(float(np.percentile(v, 50)), 2), p95=round(float(np.percentile(v, 95)), 2))
             for k, v in timing.items()}
    engine = Cuewise.load(out, threads=threads)
    cue = engine.predict(clips[0][1])
    return dict(inputs=len(pairs), other_outputs_identical=same, language_vs_numpy=worst, clips=rows, speed=speed,
                threads=threads, runtime=dict(languages=len(engine.languages), language=cue.language,
                                              end_of_turn=round(float(cue.end_of_turn), 4)))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("score", "build", "check", "all"))
    step = parser.parse_args().step
    out = STAGE / "cuewise-full.onnx"
    record = STAGE / "stage.json"
    result = json.loads(record.read_text()) if record.exists() else {}
    if step in ("score", "all"):
        result["score"] = score()
    if step in ("build", "all"):
        build(out)
        result["build"] = dict(parent=str(PARENT.relative_to(ROOT)), parent_sha256=sha(PARENT), weights=sha(WEIGHTS),
                               file=str(out.relative_to(ROOT)), sha256=sha(out), code=sha(Path(__file__)))
    if step in ("check", "all"):
        result["check"] = check(out)
    STAGE.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(result, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in result.items() if k != "score"}, indent=1, ensure_ascii=False)[:4000])
    if "score" in result:
        s = result["score"]
        print(f"{'set':15} {'v0.9.7':>12} {'style-b':>12}   rows the old readout never saw: *")
        for key in L.KEYS:
            b, a = s["before"][key], s["after"][key]
            print(f"{key:15} {b[0]:>5}/{b[1]:<6} {a[0]:>5}/{a[1]:<6} {'*' if key in UNSEEN else ''}")


if __name__ == "__main__":
    main()
