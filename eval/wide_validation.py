"""Check the combined graph on development recordings and causal live packets."""
import json

import numpy as np
import onnxruntime as ort

import live_validation as V
from model import wide_build as B
from model.integrity import sha


def check_pause(old, new, weights, pcm):
    inputs = dict(input_features=V.runtime.features(pcm),
                  agent_features=V.runtime.features(np.zeros(16000, "f")))
    names = [o.name for o in old.get_outputs()]
    a, b = [dict(zip(names, model.run(None, inputs))) for model in (old, new)]
    for name in names:
        if name != "language":
            np.testing.assert_array_equal(a[name], b[name], err_msg=name)
    z = b["regional.features"].astype("d") @ weights["A"].astype("d") + weights["b"]
    logits = z[:, weights["order"]].max(axis=2)
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    np.testing.assert_allclose(p, b["language"], rtol=0, atol=1e-4)
    if p.argmax() != b["language"].argmax():
        raise ValueError("language label mismatch")
    return float(np.max(abs(p-b["language"]))), int(a["language"].argmax() != p.argmax())


def stream(model, name, old, new, echo, pause):
    data = V.T.activation(name)
    e = V.O.E.read("live-" + name)
    with np.load(V.T.FOLDER / (name + ".npz")) as vals:
        index = vals["index"]
    parent_param, parent_cfg = V.E.read()
    previous = V.O.E.predict(e, parent_param, **parent_cfg)
    predicted = V.O.E.predict(e, echo[0], **echo[1])
    scores = V.p(V.T.projection(data, new))
    before = (V.T.projection(data, old) >= 0) & (previous < .5)
    after = (scores >= .5) & (predicted < .5)
    # Include cases where the proposed first stop might change, even late in the corpus.
    changed = set(map(int, data.group[before != after]))
    # Playback alone rarely opens the VAD. Exercise actual reads as well as quiet cases.
    selected = changed | set(range(10)) | set(map(int, np.unique(data.group)[:2]))
    seen, errors, actions = set(), [], 0
    for i, ex in enumerate(V.cases(name)):
        if i not in selected:
            continue
        seen.add(i)
        if i < 4:
            pause.append(np.frombuffer(ex.mic, dtype="<i2").astype("f")[-128000:] / 32768.)
        s = model.live()
        if ex.warm:
            s.prime(ex.mic[:2*ex.warm], ex.ref[:2*ex.warm])
        j, end = np.searchsorted(data.group, [i, i+1])
        fired = False
        for x, ref in ex.packets():
            for r in s.push(x, ref, agent_speaking=True):
                if "read_ms" not in r:
                    continue
                times = [round(r[key] * 16) - (ex.onset or 0) for key in ("at_ms", "onset_ms")]
                if fired or j >= end or [i, *times, r["read_ms"]] != list(index[j, :4]):
                    raise ValueError(f"unexpected read {name} {i} {j}")
                cue = r["cue"]
                error = [abs(cue["barge_in"] - scores[j]), abs(cue["echo"] - predicted[j])]
                fired = r["action"] == "interrupt"
                if max(error) > 1e-4 or not np.isfinite(error).all() or fired != after[j]:
                    raise ValueError(f"incorrect score or action {name} {i} {j} {error}")
                actions += int(fired != before[j])
                errors.append(error)
                j += 1
        if not fired and j != end:
            raise ValueError("missing read")
        if seen == selected:
            break
    if selected - seen or not errors:
        raise ValueError("insufficient coverage " + name)
    return dict(cases=len(seen), reads=len(errors), changed_actions=actions,
                max_error=np.max(errors, 0).tolist())


def run():
    ort.set_default_logger_severity(3)
    manifest = json.loads((B.OUT / "build.json").read_text())
    if manifest["graph"] != sha(B.MODEL) or B.assemble().SerializeToString() != B.MODEL.read_bytes():
        raise ValueError("graph does not match recipe")
    model = V.Cuewise.load(B.MODEL, threads=2)
    old, new = [V.projection(p) for p in (B.S.PARENT, B.MODEL)]
    np.testing.assert_array_equal(old[:, :3], new[:, :3])
    pause, live = [], {}
    echo = B.M.echo()
    for name in V.T.VALID:
        live[name] = stream(model, name, old[:, 2:], new[:, 2:], echo, pause)
        print(name, live[name], flush=True)
    parent, updated = [B.S.sessions(p, 2) for p in (B.S.PARENT, B.MODEL)]
    with np.load(B.G.PATH) as f:
        w = dict(f)
    errors, changed = zip(*(check_pause(parent, updated, w, x) for x in pause))
    report = dict(graph=sha(B.MODEL), code=sha(__file__), live=live, indic=V.indic(model, 12),
                  pause=dict(checks=len(pause), changed_labels=sum(changed), max_error=max(errors)))
    B.publish(B.OUT / "numeric.json", json.dumps(report, indent=2).encode())
    print(report["pause"], report["indic"])


if __name__ == "__main__":
    run()
