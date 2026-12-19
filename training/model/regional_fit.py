"""Choose and freeze the direct language projection on development rows. Closed form only.

Use the input feature order shared by the encoder readout and its ONNX export.
Selection and refitting use training partitions only. Track the development rows
used to choose settings separately from the scored confirmation data.
"""
import argparse
import json
import time
from itertools import product
from pathlib import Path

import numpy as np

from . import regional as R
from . import domain_fit
from .integrity import sha
from regional_sources import CODES, DATA, PHONE

FEATURES = (1, 2, 3, 4, 5, 6, 7, 8, 9, 11)
WIDTH = {1: 384, 2: 256}                                   # every other block is 384 wide
MASS = dict(long=1., medium=1., short=.9, anchor=1.25, domain=1.)
EXPANDED = tuple(PHONE)
FREEZE = R.FOLDER / "freeze2"
CHOICE = FREEZE / "choice.json"
WEIGHTS = FREEZE / "weights.npz"
LEDGER = R.WORK.parent / "test-ledger.jsonl"
SEALED = ("fleurs-check", "regional-check", "indic-check", "pauses-check", "calls")
# Files the fit depends on. `frozen` refuses to load the choice when any of them has changed.
PINNED = ("training/model/domain_fit.py", "eval/domain_evidence.py", "training/model/regional_build.py",
          "training/model/regional_fit.py", "training/model/regional.py", "training/model/integrity.py",
          "eval/language_dev.py", "eval/region_dev.py", "eval/indic_transfer.py", "eval/regional_sources.py",
          "eval/live_sources.py", "eval/phone_sources.py", "python/cuewise/_whisper_features.py")
GRID = dict(fraction=(.2,.3,.4), reg=(.0005,.002,.01), phone=(.6,.8,1.),
            domain=(.5,.8,1.), shared=(0.,.2,.4), boost=(.05,.08,.10), hindi=(0.,.02))
RULE = (
    "One look. The old head and the readout score identical audio, and counts are pooled over the named clips. "
    "A FLEURS clip gives two views: the whole clip, and its last 3 s followed by 200 ms of silence. A phone clip is "
    "scored whole. A pause clip is cut 200 ms into its last eligible pause. A conversation gives up to 40 pauses "
    "that are at least 3 s into the call, each scored on the speaker's own track over the 8 s before it. "
    "Attach the readout only if all hold: "
    "(1) original 23 languages on FLEURS check clips: correct at least as often as the old head on the 552 whole "
    "views, and on the 552 three-second views; "
    "(2) English over 176 views (48 FLEURS views and 128 pause clips): at most 5 below the old head; "
    "(3) Hindi over 144 views (48 FLEURS views and 96 phone clips): not below the old head; "
    "(4) the 25 added languages on FLEURS check clips: at least 70% of the 600 whole views and at least 55% of the "
    "600 three-second views are named correctly; "
    "(5) phone check clips: Bengali, Hindi and Marathi together (288) not below the old head, and the eight added "
    "phone languages together (768) at least 40% correct; "
    "(6) read-speech pause clips of eight original languages (1,024): at most 20 below the old head; "
    "(7) reserved conversations: Hindi, and the four languages together, each at most 2% of their windows below "
    "the old head; "
    "(8) every other output is bit-identical to the parent on every clip. "
    "Report every language in every set, including losses, and the pick among the original 23 codes. A failed "
    "condition means the readout is not attached. No refit after the look.")


def validation_hashes():
    """Every clip any selection or protection step scores."""
    seen = set()
    for name in ("anchors", "protect", "dev", "calibrate", "regional", "indic"):
        with np.load(R.FOLDER / (name + ".npz"), allow_pickle=False) as f:
            held = f["group"] == "dev" if "group" in f else np.full(len(f["y"]), name in ("protect", "dev"))
            seen.update(f["hash"][held].tolist())
    return seen


def expanded(codes=EXPANDED):
    """Extra phone captures: other speakers and other clips than any development, protected or check row.

    The set is explicit. A missing capture is an error, not a silently smaller fit.
    """
    host = R.FOLDER / "indic.npz"
    with np.load(host, allow_pickle=False) as f:
        voices = set(f["voice"][f["group"] == "dev"].tolist())
        clips = set(f["hash"].tolist()) | validation_hashes()
    sealed = {r["voice"] for r in json.loads((DATA / "indic-check.json").read_text())["entries"]}
    if set(codes) - set(PHONE):
        raise ValueError("not a phone language")
    rows, labels, used = [], [], {}
    for code in codes:
        path = R.WORK / "indic" / (code + ".npz")
        meta = json.loads(path.with_suffix(".json").read_text())
        # The capture script loads the same parent graph as every other capture; its hash ties the two together.
        if (sha(path) != meta["features"] or meta["host"] != sha(host)
                or meta["code"] != sha("eval/indic_transfer.py")):
            raise ValueError("changed capture " + code)
        with np.load(path, allow_pickle=False) as f:
            speakers = set(f["voice"].tolist())
            if speakers & voices or speakers & sealed or clips & set(f["hash"].tolist()):
                raise ValueError("an expanded clip or speaker is in the development or check rows")
            # 1320 is the per-language ceiling. Speaker limits can leave fewer examples.
            if (len(set(f["hash"])) != len(f["hash"]) or not 0 < len(f["voice"]) <= 1320
                    or len(f["hash"]) != len(f["voice"])):
                raise ValueError("unexpected expanded phone rows")
            clips.update(f["hash"].tolist())
            rows.append(np.concatenate([f[f"x{i}"].astype("f") for i in FEATURES], axis=1))
        labels.append(np.full(len(rows[-1]), list(CODES).index(code)))
        used[code] = meta["features"]
    width = sum(WIDTH.get(i, 384) for i in FEATURES)
    if not rows:
        return np.zeros((0, width), "f"), np.zeros(0, int), used
    return np.concatenate(rows), np.concatenate(labels), used


def row_weights(kind, origin, valid, y, extra_y, fraction, include_validation):
    """Weights by kind. Phone rows carry `fraction` of the total, shared equally among the phone languages."""
    if not 0 <= fraction < 1 or not np.isfinite(fraction):
        raise ValueError("fraction of the fit weight")
    w = np.ones(len(y))
    for name, value in MASS.items():
        w[kind == name] = value
    w[origin == "protect"] = 0.
    if not include_validation:
        w[valid] = 0.
    labels = np.concatenate([y, extra_y])
    w = np.concatenate([w, np.ones(len(extra_y))])
    phone = np.concatenate([kind == "phone", np.ones(len(extra_y), bool)]) & (w > 0)
    for c in np.unique(labels[phone]):
        rows = phone & (labels == c)
        w[rows] = 1. / rows.sum()
    if phone.any():
        w[phone] *= fraction / (1 - fraction) * w[~phone].sum() / w[phone].sum()
    if not np.isfinite(w).all() or w.sum() <= 0:
        raise ValueError("no calibration rows")
    return w


def moments(x, y, w, classes):
    """Weighted mean, standardised covariance and cross-covariance with the one-hot labels."""
    w = w / w.sum()
    m = np.zeros(x.shape[1])
    cov = np.zeros((x.shape[1], x.shape[1]))
    cross = np.zeros((x.shape[1], classes))
    base = np.zeros(classes)
    for i in range(0, len(w), 2048):
        s = slice(i, i + 2048)
        if not np.any(w[s]):
            continue
        a = x[s].astype("d")
        t = np.eye(classes)[y[s]]
        m += w[s] @ a
        base += w[s] @ t
        weighted = a.T * w[s]
        cov += weighted @ a
        cross += weighted @ t
    cov -= np.outer(m, m)
    cross -= np.outer(m, base)
    scale = np.maximum(np.sqrt(np.maximum(np.diag(cov), 0)), .005)
    return m, cov / scale[:, None] / scale, cross / scale[:, None], scale, base


FIELDS = ("long_english", "long_indic", "long_europe", "medium_english", "medium_indic", "medium_europe",
          "smart_eng", "smart_hin", "script", "phone", "long", "medium", "domain")


def counts(val, z):
    """Correct counts, in the order of FIELDS (the order the earlier screen ranked)."""
    hit = z.argmax(1) == val.y
    fields = [(val.kind == k) & np.isin(val.y, ids) for k in ("long", "medium") for ids in R.REGIONS.values()]
    fields += [(val.kind == "smart") & (val.y == i) for i in (R.ENG, R.HIN)]
    fields += [val.kind == k for k in ("script", "phone", "long", "medium", "domain")]
    return [int(hit[f].sum()) for f in fields]


def rank(c, floor):
    """Weight performance by domain and penalize lost English or Hindi examples.

    The saved readout must also pass the explicit protected-clip check after refitting.
    """
    return float(3 * c[9] + c[10] + .8 * c[11] + 30 * min(c[6] - floor[6], 0) + 20 * min(c[7] - floor[7], 0)
                 + 25 * min(c[0] - floor[0], 0) + 25 * min(c[3] - floor[3], 0) + 4 * c[8] + 2 * c[12] + 12 * min(c[12] - 209, 0)
                 + 15 * min(c[7] - 224, 0) + 5 * min(c[8] - 15, 0))


def loss(z, y, temperature):
    z = z / temperature
    z = z - z.max(1, keepdims=True)
    return float(np.mean(np.log(np.exp(z).sum(1)) - z[np.arange(len(y)), y]))


def by_language(val, z, kind):
    """{code: [correct, clips]} for one kind of development row."""
    codes = list(CODES)
    hit = z.argmax(1) == val.y
    rows = val.kind == kind
    return {codes[c]: [int(hit[rows & (val.y == c)].sum()), int((rows & (val.y == c)).sum())]
            for c in np.unique(val.y[rows])}


def partition(d, ey):
    """Partition the training targets by recording style without a runtime domain label."""
    labels = np.concatenate([d.y,ey])
    kind = np.concatenate([d.kind,np.full(len(ey),"phone")])
    mode = np.where(kind=="phone",1,np.where(np.isin(kind,("domain","anchor","smart")),2,0))
    codes, target = np.unique(labels + mode * R.C, return_inverse=True)
    if not np.array_equal(codes[:R.C], np.arange(R.C)):
        raise ValueError("missing read-speech language")
    order = np.tile(np.arange(R.C)[:,None],(1,3))
    order[codes % R.C, codes // R.C] = np.arange(len(codes))
    return codes, target, order


def reduce_domains(z,order):
    return np.maximum(np.maximum(z[:,order[:,0]], z[:,order[:,1]]), z[:,order[:,2]])


def transfer(codes, settings):
    """Fold the shared language evidence into each column, then choose the best matching view."""
    route = codes // R.C
    scale = np.where(route==1,settings["phone"],np.where(route==2,settings["domain"],1.))
    single = np.eye(len(codes))
    same = (codes % R.C)[:,None] == (codes % R.C)[None,:]
    blend = settings["shared"]
    matrix = ((1.-blend)*single + blend*same)*scale[:,None]
    bias = np.zeros(len(codes))
    bias[codes % R.C == R.ENG] = settings["boost"]
    bias[codes % R.C == R.HIN] = settings["hindi"]
    return matrix, bias


def screen(d, ex, ey, grid=GRID, report=print):
    """Choose with validation predictions from training partitions. Keep confirmation scores sealed."""
    x = np.concatenate([d.x, ex])
    codes, target, order = partition(d,ey)
    val = d.select(d.valid)
    floor = counts(val, R.legacy(val))
    trials, best = [], None
    for fraction in grid["fraction"]:
        w = row_weights(d.kind, d.origin, d.valid, d.y, ey, fraction, False)
        stats = moments(x, target, w, len(codes))
        for reg in grid["reg"]:
            a, b = R.project(stats, reg)
            z = val.x @ a + b
            for phone,domain,shared in product(grid["phone"],grid["domain"],grid["shared"]):
                trial = dict(fraction=fraction, reg=reg, prior=0., phone=phone, domain=domain, shared=shared,
                             boost=0., hindi=0.)
                matrix, _ = transfer(codes,trial)
                raw = reduce_domains(z @ matrix.astype("f"),order)
                for eng,hin in product(grid["boost"],grid["hindi"]):
                    q = raw.copy()
                    q[:,R.ENG] += eng
                    q[:,R.HIN] += hin
                    c = counts(val, q)
                    item = dict(trial, boost=eng, hindi=hin, rank=rank(c,floor), counts=c)
                    trials.append(item)
                    if best is None or item["rank"] > best[0]["rank"]:
                        best = (item,q)
            report("screened", fraction, reg, best[0]["rank"])
    return x, target, val, floor, trials, best


def select():
    if CHOICE.exists() or WEIGHTS.exists():
        raise FileExistsError(CHOICE)
    FREEZE.mkdir(exist_ok=True)
    d = domain_fit.combined(R.data(FEATURES), FEATURES)
    ex, ey, used = expanded()
    x, y, val, floor, trials, (choice, q) = screen(d, ex, ey)
    graded = np.isin(val.kind, ("long", "medium", "phone", "domain"))
    temperatures = np.geomspace(.01, 1., 41)
    temperature = float(temperatures[np.argmin([loss(q[graded], val.y[graded], t) for t in temperatures])])
    # The saved weights: the chosen settings refitted with the development rows. Protected rows stay out.
    w = row_weights(d.kind, d.origin, d.valid, d.y, ey, choice["fraction"], True)
    codes, target, order = partition(d,ey)
    if not np.array_equal(y,target):
        raise ValueError("unexpected target order")
    a,b = R.project(moments(x, target, w, len(codes)), choice["reg"])
    matrix, offset = transfer(codes, choice)
    saved = dict(A=((a @ matrix) / temperature).astype("f"), b=((b @ matrix + offset) / temperature).astype("f"),
                 prior=np.float32(0.), order=order.astype(np.int64))
    # The only rows the saved weights have never seen: score them before anything is written.
    kept = d.select(d.origin == "protect")
    z = reduce_domains(kept.x @ saved["A"] + saved["b"],order)
    z[:, :R.ORIGINAL] += float(saved["prior"]) * kept.logits
    held, before = counts(kept, z), counts(kept, R.legacy(kept))
    if held[6] < before[6] or held[7] < before[7]:
        raise ValueError(f"the refitted readout lost protected clips: {held[6:9]} against {before[6:9]}")
    record = dict(
        frozen_at=time.strftime("%Y-%m-%dT%H:%M:%S"), features=list(FEATURES), mass=MASS, grid=GRID, **choice,
        temperature=temperature, fields=list(FIELDS), old_head_development=floor,
        selection_fit=dict(note="development rows scored by the fit that excludes them; the saved weights are a "
                                "refit that includes them",
                           development=R.report(val, q), loss=loss(q[graded], val.y[graded], temperature),
                           phone_by_language=by_language(val, q, "phone")),
        old_head=dict(development=R.report(val, R.legacy(val)), phone_by_language=by_language(val, R.legacy(val), "phone")),
        saved_weights_on_protected=dict(note="in-domain English and Hindi clips and scripted clips no fit sees",
                                        smart_eng=[held[6], int((kept.y[kept.kind == "smart"] == R.ENG).sum())],
                                        smart_hin=[held[7], int((kept.y[kept.kind == "smart"] == R.HIN).sum())],
                                        script=[held[8], int((kept.kind == "script").sum())],
                                        old_head=dict(smart_eng=before[6], smart_hin=before[7], script=before[8])),
        fitted_rows=int((w > 0).sum()), domain_inputs=domain_fit.provenance(), expanded=used, missing_phone_captures=sorted(set(PHONE) - set(EXPANDED)),
        expanded_note="expanded rows were stored as 16-bit floats; their graph is tied to the parent by the capture "
                      "script's hash and path, not by a stored graph hash",
        codes=list(CODES), base=sha(R.BASE), rule=RULE, sealed=list(SEALED),
        sealed_manifests={n: sha(DATA / (n + ".json")) for n in SEALED},
        inputs={n: sha(R.FOLDER / (n + ".npz")) for n in ("anchors", "protect", "dev", "calibrate", "regional", "indic")},
        code={p: sha(p) for p in PINNED}, check_script=sha("eval/regional_check.py"),
        superseded=dict(choice=sha(R.FOLDER / "choice.json"), weights=sha(R.FOLDER / "weights.npz"),
                        why="The previous builder changed after selection. It used eight expanded phone sources and omitted in-domain multilingual training."),
        trials=trials)
    with WEIGHTS.open("xb") as f:
        np.savez(f, **saved)
    record["weights"] = sha(WEIGHTS)
    with CHOICE.open("x") as f:
        json.dump(record, f, indent=2)
    with LEDGER.open("a") as f:
        f.write(json.dumps(dict(id="full-v097-language-check", status="planned", at=record["frozen_at"],
                                what="48-code language readout attached to the v0.9.6 graph; one look at "
                                     + ", ".join(SEALED), rule=RULE, choice=sha(CHOICE), weights=record["weights"],
                                check_script=record["check_script"], chosen_before_results=True)) + "\n")
    print(json.dumps({k: record[k] for k in ("fraction", "reg", "phone", "domain", "shared", "boost", "hindi", "rank", "temperature", "counts",
                                             "old_head_development", "saved_weights_on_protected")}))
    print(json.dumps(record["selection_fit"]["phone_by_language"]))


def frozen():
    """The frozen choice and its weights. Refuses when the weights, the parent or the fitting code changed."""
    choice = json.loads(CHOICE.read_text())
    if choice["weights"] != sha(WEIGHTS) or choice["base"] != sha(R.BASE) or choice["codes"] != list(CODES):
        raise ValueError("the frozen language choice changed")
    changed = [p for p, digest in choice["code"].items() if sha(p) != digest]
    if choice["check_script"] != sha("eval/regional_check.py"):
        raise ValueError("the evaluation changed")
    if choice["domain_inputs"] != domain_fit.provenance() or choice["features"] != list(FEATURES):
        raise ValueError("changed domain inputs")
    if any(sha(R.FOLDER / (n + ".npz")) != v for n, v in choice["inputs"].items()):
        raise ValueError("changed input features")
    if any(sha(R.WORK / "indic" / (n + ".npz")) != v for n, v in choice["expanded"].items()):
        raise ValueError("changed phone features")
    if any(sha(DATA / (n + ".json")) != v for n, v in choice["sealed_manifests"].items()):
        raise ValueError("changed language manifests")
    if changed or choice["rule"] != RULE or tuple(choice["sealed"]) != SEALED:
        raise ValueError("code or rule changed after the freeze: " + ", ".join(changed))
    with np.load(WEIGHTS) as f:
        return choice, dict(f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("select",))
    p.parse_args()
    if not Path("training/model/regional_fit.py").exists():
        raise FileNotFoundError("run from the repository root")
    select()
