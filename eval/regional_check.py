"""One look at the sealed language clips: the old head and the frozen readout on identical audio.

Run once, after `model.regional_build select` and `build`. It refuses to run a second time.
`--rehearse` runs the same code on development clips only and writes nothing.
"""
import argparse
import collections
import hashlib
import json
import time

import numpy as np
import onnxruntime as ort
import soundfile as sf

from cuewise import runtime
from live_sources import REPOS
from model import regional_build as B
from model.data import read_window
from model.integrity import sha
from regional_sources import CODES, DATA, LANG, NEW, PHONE, SOURCES, verify

ROOT = DATA.parent
OUT = B.FREEZE / "check.json"
ROWS = B.FREEZE / "check-rows.npz"
LOCK = B.FREEZE / "check.started"
LEDGER = B.R.WORK.parent / "test-ledger.jsonl"
EXPECT = {"fleurs": REPOS["fleurs"], "regional": REPOS["fleurs"], "indic": SOURCES["indic"],
          "pauses": SOURCES["pauses"], "calls": REPOS["calls"]}
CALL = {"hi": "hin", "vi": "vie", "id": "ind", "ru": "rus"}
PER_CALL = 40
MIN_CONTEXT = 3.     # seconds of a call before a pause is used
ORIGINAL = len(LANG)


def entries(name):
    meta = json.loads((DATA / (name + ".json")).read_text())
    if tuple(meta["source"]) != tuple(EXPECT[name.split("-")[0]]):
        raise ValueError("unexpected source " + name)
    return meta["entries"]


def whole_and_short(x):
    """The two views the development capture used: the whole clip, and its last 3 s plus 200 ms of pause."""
    yield "long", x
    yield "medium", np.pad(x[-48000:], (0, 3200))


def clips(name, folder=None):
    """(kind, language, audio) for a set of single clips. Every file is verified against its manifest."""
    folder = folder or DATA / name
    family = name.split("-")[0]
    sealed = name.endswith("-check")
    for r in entries(name):
        if not sealed and not (folder / r["file"]).exists():
            continue        # development audio that was cleared once its features were cached
        verify(folder, r)
        if sealed and family == "regional" and r["subset"] != "check":
            raise ValueError("not a check clip")
        if sealed and family == "indic" and r["source_split"] != "dev":
            raise ValueError("not a check clip")
        x, rate = sf.read(folder / r["file"], dtype="float32")
        if rate != 16000 or x.ndim != 1 or not len(x) or not np.isfinite(x).all():
            raise ValueError("unexpected audio " + r["file"])
        if family in ("fleurs", "regional"):
            for kind, a in whole_and_short(x):
                yield kind, r["lang"], a
        elif family == "indic":
            yield "phone", r["lang"], x
        elif family == "pauses":
            # What the model has heard 200 ms into the clip's last eligible pause.
            end = r["times"][-1][0]
            if type(end) is not int or not 0 < end <= len(x):
                raise ValueError("invalid pause boundary")
            heard = x[:end]
            if not len(heard):
                raise ValueError("empty pause clip " + r["file"])
            yield "pause", r["lang"], heard
        else:
            raise ValueError("unknown set " + name)


def call_windows(name="calls"):
    """Up to 40 pauses per reserved conversation: the speaker's own track, the 8 s before the pause."""
    folder = DATA / name
    for item in entries(name):
        verify(folder, item)
        info = json.loads((folder / item["file"]).read_text())
        stem = item["file"][:-len(".json")]
        if [sha(folder / f"{stem}.ch{j}.flac") for j in (0, 1)] != info["files"]:
            raise ValueError("recordings changed")
        rows = [r for r in info["rows"] if r["event"] == "pause" and r["decision_time"] >= MIN_CONTEXT]
        if any(r["language"] != item["lang"] or r["split"] != "val" for r in rows):
            raise ValueError("unexpected row")
        rows = sorted(rows, key=lambda r: hashlib.sha256(r["id"].encode()).digest())[:PER_CALL]
        sources = {folder / f"{stem}.ch{j}.flac" for j in (0, 1)}
        for r in rows:
            if ROOT / r["audio_path"] not in sources:
                raise ValueError("row points outside the verified call")
            t = r["decision_time"]
            yield "call", CALL[item["lang"]], read_window(ROOT / r["audio_path"], t - 8., t)


def sessions(threads=2):
    choice = B.verified()
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    return choice, [ort.InferenceSession(str(p), options, providers=["CPUExecutionProvider"])
                    for p in (B.R.BASE, B.STAGE)]


def score(nets, items, report=None, vectors=None):
    """One row per clip: truth, the old head's pick, the readout's pick, its pick among the original codes."""
    codes = list(CODES)
    names = [o.name for o in nets[0].get_outputs()]
    if names != [o.name for o in nets[1].get_outputs()]:
        raise ValueError("output names changed")
    silence = runtime.features(np.zeros(0, "f"))
    rows = []
    for n, (group, kind, lang, x) in enumerate(items, 1):
        feed = {"input_features": runtime.features(x), "agent_features": silence}
        old, new = [dict(zip(names, net.run(None, feed))) for net in nets]
        if old["language"].shape != (1, ORIGINAL) or new["language"].shape != (1, len(codes)):
            raise ValueError("unexpected language vector")
        same = all(np.array_equal(old[k], new[k]) for k in names if k != "language")
        p = new["language"][0]
        for values in (p, old["language"][0]):
            if not np.isfinite(values).all() or (values < 0).any() or abs(float(values.sum()) - 1.) > 1.e-5:
                raise ValueError("invalid language distribution")
        if vectors is not None:
            vectors.append(p.copy())
        rows.append((group, kind, codes.index(lang), int(old["language"][0].argmax()), int(p.argmax()),
                     int(p[:ORIGINAL].argmax()), float(p.max()), same))
        if report and n % 500 == 0:
            report(n)
    return rows


def summarise(rows):
    codes = list(CODES)
    out = {}
    for group, kind, y, old, new, narrowed, _, _ in rows:
        cell = out.setdefault(f"{group}/{kind}", {}).setdefault(codes[y], dict(n=0, old=0, new=0, original_list=0))
        cell["n"] += 1
        cell["old"] += int(old == y)
        cell["new"] += int(new == y)
        cell["original_list"] += int(narrowed == y)
    for cells in out.values():
        cells["total"] = {k: sum(c[k] for c in cells.values()) for k in ("n", "old", "new", "original_list")}
    return out


def judge(s):
    """Use the registered margins and report each population separately."""
    whole, short = s["fleurs-check/long"], s["fleurs-check/medium"]
    phone, pauses, calls = s["indic-check/phone"], s["pauses-check/pause"], s["calls/call"]
    result = []

    def check(title, cells, *, needed=None, tolerance=0.):
        stats = {k: sum(c[k] for c in cells) for k in ("old", "new", "n")}
        minimum = stats["old"] - tolerance if needed is None else needed * stats["n"]
        result.append(dict(condition=title, passed=bool(stats["n"] and stats["new"] >= minimum),
                           numbers=stats, minimum=minimum))

    check("original 23 whole", [whole["total"]])
    check("original 23 short", [short["total"]])
    check("English", [whole["eng"], short["eng"], pauses["eng"]], tolerance=5)
    check("Hindi", [whole["hin"], short["hin"], phone["hin"]])
    check("25 new codes whole", [s["regional-check/long"]["total"]], needed=.70)
    check("25 new codes short", [s["regional-check/medium"]["total"]], needed=.55)
    check("original phone languages", [phone[c] for c in PHONE if c in LANG])
    check("added phone languages", [phone[c] for c in PHONE if c in NEW], needed=.40)
    check("eight read-speech languages", [pauses["total"]], tolerance=20)
    for lang in ("hin", "total"):
        check("reserved calls " + lang, [calls[lang]], tolerance=.02 * calls[lang]["n"])
    return result


# The lists are defined before checking. Report truth coverage as well as
# conditional accuracy. Choosing the list from an individual label would leak it.
LISTS = {
    "en-hi-ta": ("eng", "hin", "tam"),
    "english-hindi": ("eng", "hin"),
    "india": ("eng", *PHONE),
    "south": ("eng", "hin", "tam", "tel", "kan", "mal"),
    "north": ("eng", "hin", "mar", "guj", "ben"),
    "western-europe": ("eng", "deu", "fra", "spa", "por", "ita", "nld"),
    "english-french-german": ("eng", "fra", "deu"),
}


def shortlist_report(rows, vectors):
    labels = np.array([r[2] for r in rows])
    partitions = np.array([r[0]+"/"+r[1] for r in rows])
    if vectors.shape != (len(rows), len(CODES)):
        raise ValueError("missing language scores")
    original = vectors.argmax(1)
    result = {}
    for name, codes in LISTS.items():
        ids = np.array(sorted(list(CODES).index(c) for c in codes))
        limited = ids[vectors[:,ids].argmax(1)]
        possible = np.isin(labels, ids)
        result[name] = {}
        for part in np.unique(partitions):
            all_rows = partitions == part
            ix = all_rows & possible
            if not ix.any():
                continue
            result[name][str(part)] = dict(
                population=int(all_rows.sum()), covered=int(ix.sum()),
                outside=int((all_rows & ~possible).sum()),
                open=int((original[ix] == labels[ix]).sum()), limited=int((limited[ix] == labels[ix]).sum()),
                open_all=int((original[all_rows] == labels[all_rows]).sum()),
                excluded_winner=int((ix & ~np.isin(original, ids)).sum()),
                mean_list_mass=float(vectors[ix][:,ids].sum(1).mean()),
                by_language={c: [int((ix & (labels == j) & (limited == j)).sum()), int((ix & (labels == j)).sum())]
                             for j, c in enumerate(CODES) if (ix & (labels == j)).any()})
    return result


def labelled(name, source):
    for kind, lang, x in source:
        yield name, kind, lang, x


def sealed_items():
    return (item for name in B.SEALED
            for item in labelled(name, call_windows(name) if name == "calls" else clips(name)))


def preflight():
    """Verify and decode every sealed clip before the look is spent. No model runs; only clips are counted."""
    seen = collections.Counter()
    for name, kind, lang, x in sealed_items():
        if x.ndim != 1 or not len(x) or not np.isfinite(x).all() or lang not in CODES:
            raise ValueError("unusable clip in " + name)
        seen[f"{name}/{kind}"] += 1
    if not all(len(entries(n)) == size for n, size in (("fleurs-check", 552), ("regional-check", 600),
            ("indic-check", 1056), ("pauses-check", 1024), ("calls", 30))):
        raise ValueError("unexpected manifest lengths")
    for name, codes, per in [("fleurs-check", LANG, 24), ("regional-check", NEW, 24),
                             ("indic-check", PHONE, 96), ("pauses-check", "eng fra deu pol por rus spa tur".split(), 128)]:
        histogram = collections.Counter(r["lang"] for r in entries(name))
        if histogram != {k: per for k in codes}:
            raise ValueError("unexpected language counts " + name)
    expected = {"fleurs-check/long": 552, "fleurs-check/medium": 552, "regional-check/long": 600,
                "regional-check/medium": 600, "indic-check/phone": 1056, "pauses-check/pause": 1024}
    if any(seen[k] != v for k, v in expected.items()) or not 600 <= seen["calls/call"] <= 30 * PER_CALL:
        raise ValueError("unexpected sealed clip counts " + json.dumps(seen))
    return dict(seen)


def rehearse(limit):
    """The same scoring and summary on development clips. Nothing is written and no sealed file is opened."""
    _, nets = sessions()
    items = []
    for name in ("fleurs-dev", "regional-dev", "indic-dev"):
        for n, item in enumerate(labelled(name, clips(name))):
            if n >= limit:
                break
            items.append(item)
    rows = score(nets, items)
    s = summarise(rows)
    print(json.dumps({k: v["total"] for k, v in s.items()}))
    print("other outputs identical on", sum(r[-1] for r in rows), "of", len(rows))


def main():
    if OUT.exists() or LOCK.exists():
        raise FileExistsError("the sealed language clips were already scored")
    if not (DATA / "calls.json").exists() or not LEDGER.exists():
        raise FileNotFoundError("run from the repository root")
    choice, nets = sessions()
    if tuple(choice["sealed"]) != B.SEALED or choice["rule"] != B.RULE:
        raise ValueError("the registered rule changed")
    counts = preflight()
    print("every sealed clip opens:", json.dumps(counts), flush=True)
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
    plan = dict(id="full-v097-language-check", status="started", at=stamp, sets=list(B.SEALED), rule=B.RULE,
                choice=sha(B.CHOICE), weights=sha(B.WEIGHTS), stage=sha(B.STAGE), base=sha(B.R.BASE),
                code=sha(__file__), builder=sha(B.__file__), fit=sha(B.R.__file__),
                runtime=sha(runtime.__file__), clips=counts, chosen_before_results=True)
    with LOCK.open("x") as f:
        json.dump(plan, f, indent=2)
    with LEDGER.open("a") as f:
        f.write(json.dumps(plan) + "\n")
    vectors = []
    rows = score(nets, sealed_items(), lambda n: print("scored", n, flush=True), vectors)
    vectors = np.stack(vectors)
    if len(rows) != sum(counts.values()):
        raise ValueError("clip count changed between preflight and scoring")
    s = summarise(rows)
    verdict = judge(s)
    result = dict(plan, status="done", finished=time.strftime("%Y-%m-%dT%H:%M:%S"), scored=len(rows),
                  other_outputs_identical=int(sum(r[-1] for r in rows)), conditions=verdict,
                  passed=all(c["passed"] for c in verdict) and all(r[-1] for r in rows), summary=s,
                  shortlists=shortlist_report(rows, vectors), lists=LISTS,
                  manifests={n: sha(DATA / (n + ".json")) for n in B.SEALED})
    columns = list(zip(*rows))
    with ROWS.open("xb") as f:
        np.savez_compressed(f, scores=vectors, group=np.array(columns[0]), kind=np.array(columns[1]), y=np.array(columns[2]),
                            old=np.array(columns[3]), new=np.array(columns[4]), original_list=np.array(columns[5]),
                            confidence=np.array(columns[6], "f"), same=np.array(columns[7]))
    result["rows_sha256"] = sha(ROWS)
    with OUT.open("x") as f:
        json.dump(result, f, indent=2)
    with LEDGER.open("a") as f:
        f.write(json.dumps({k: result[k] for k in ("id", "status", "at", "finished", "scored", "conditions", "passed",
                                                    "other_outputs_identical")}) + "\n")
    print(json.dumps(dict(passed=result["passed"], conditions=verdict,
                          totals={k: v["total"] for k, v in s.items()}), indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rehearse", type=int, default=0, help="development clips per set; writes nothing")
    a = p.parse_args()
    rehearse(a.rehearse) if a.rehearse else main()
