"""The one-look language check: clip construction, counting and the registered conditions."""
import hashlib
import json

import numpy as np
import pytest

check = pytest.importorskip("regional_check")
sf = pytest.importorskip("soundfile")
from model.integrity import sha


def write(folder, name, seconds, seed=0):
    folder.mkdir(parents=True, exist_ok=True)
    x = np.random.default_rng(seed).normal(0, .05, int(seconds * 16000)).astype("f")
    sf.write(folder / name, x, 16000, subtype="PCM_16")
    return sf.read(folder / name, dtype="float32")[0]


def manifest(root, name, rows, family=None):
    (root / (name + ".json")).write_text(json.dumps(dict(source=list(check.EXPECT[family or name.split("-")[0]]),
                                                         entries=rows)))


def test_clip_views_follow_the_development_capture(tmp_path, monkeypatch):
    monkeypatch.setattr(check, "DATA", tmp_path)
    x = write(tmp_path / "fleurs-check", "eng-1.flac", 5.)
    manifest(tmp_path, "fleurs-check", [dict(file="eng-1.flac", lang="eng", sha=sha(tmp_path / "fleurs-check/eng-1.flac"))])
    (k1, l1, a), (k2, l2, b) = check.clips("fleurs-check")
    assert (k1, k2, l1, l2) == ("long", "medium", "eng", "eng")
    np.testing.assert_array_equal(a, x)
    np.testing.assert_array_equal(b, np.pad(x[-48000:], (0, 3200)))
    y = write(tmp_path / "pauses-check", "fra-1.flac", 4., 1)
    manifest(tmp_path, "pauses-check", [dict(file="fra-1.flac", lang="fra", sha=sha(tmp_path / "pauses-check/fra-1.flac"),
                                             times=[[9000, 0], [40000, 1]])])
    (kind, lang, c), = check.clips("pauses-check")
    assert (kind, lang, len(c)) == ("pause", "fra", 40000)
    np.testing.assert_array_equal(c, y[:40000])


def test_sealed_sets_refuse_wrong_partitions_changed_audio_and_other_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(check, "DATA", tmp_path)
    write(tmp_path / "indic-check", "hin-1.flac", 2.)
    row = dict(file="hin-1.flac", lang="hin", sha=sha(tmp_path / "indic-check/hin-1.flac"), source_split="dev")
    manifest(tmp_path, "indic-check", [row])
    assert [(k, l) for k, l, _ in check.clips("indic-check")] == [("phone", "hin")]
    manifest(tmp_path, "indic-check", [dict(row, source_split="train")])
    with pytest.raises(ValueError):
        list(check.clips("indic-check"))
    manifest(tmp_path, "indic-check", [dict(row, sha="0" * 64)])
    with pytest.raises(ValueError):
        list(check.clips("indic-check"))
    manifest(tmp_path, "indic-check", [row], family="fleurs")
    with pytest.raises(ValueError):
        list(check.clips("indic-check"))
    # A sealed clip that is missing is an error; a cleared development clip is skipped.
    manifest(tmp_path, "indic-check", [row, dict(row, file="hin-2.flac")])
    with pytest.raises(Exception):
        list(check.clips("indic-check"))
    write(tmp_path / "regional-dev", "tam-1.flac", 2.)
    manifest(tmp_path, "regional-dev", [dict(file="tam-1.flac", lang="tam", subset="dev",
                                             sha=sha(tmp_path / "regional-dev/tam-1.flac")),
                                        dict(file="tam-2.flac", lang="tam", subset="calibrate", sha="0" * 64)])
    assert [k for k, _, _ in check.clips("regional-dev")] == ["long", "medium"]


def test_call_windows_take_the_speakers_track_before_each_pause(tmp_path, monkeypatch):
    data = tmp_path / "full_v097_val"
    monkeypatch.setattr(check, "DATA", data)
    monkeypatch.setattr(check, "ROOT", tmp_path)
    tracks = [write(data / "calls", f"hi_000001.ch{j}.flac", 30., j) for j in (0, 1)]
    rows = [dict(id=f"p{i}", event="pause", decision_time=1.5 + .5 * i, language="hi", split="val",
                 audio_path=f"full_v097_val/calls/hi_000001.ch{i % 2}.flac") for i in range(50)]
    rows.append(dict(id="o", event="overlap", decision_time=9., language="hi", split="val",
                     audio_path="full_v097_val/calls/hi_000001.ch0.flac"))
    index = data / "calls/hi_000001.json"
    index.write_text(json.dumps(dict(files=[sha(data / f"calls/hi_000001.ch{j}.flac") for j in (0, 1)], rows=rows)))
    manifest(data, "calls", [dict(file="hi_000001.json", lang="hi", sha=sha(index))])
    windows = list(check.call_windows())
    assert len(windows) == check.PER_CALL and {(k, l) for k, l, _ in windows} == {("call", "hin")}
    assert all(len(x) == 128000 for _, _, x in windows)
    usable = [r for r in rows if r["event"] == "pause" and r["decision_time"] >= check.MIN_CONTEXT]
    first = sorted(usable, key=lambda r: hashlib.sha256(r["id"].encode()).digest())[0]
    t = round(first["decision_time"] * 16000)
    expected = tracks[int(first["id"][1:]) % 2][max(0, t - 128000):t]
    np.testing.assert_array_equal(windows[0][2][-len(expected):], expected)
    assert not windows[0][2][:128000 - len(expected)].any()              # before the call began: silence
    index.write_text(json.dumps(dict(files=["0" * 64] * 2, rows=rows)))
    manifest(data, "calls", [dict(file="hi_000001.json", lang="hi", sha=sha(index))])
    with pytest.raises(ValueError):
        list(check.call_windows())


def summary():
    def cell(n, old, new):
        return dict(n=n, old=old, new=new, original_list=new)
    return {"fleurs-check/long": {"eng": cell(24, 23, 24), "hin": cell(24, 20, 24), "total": cell(552, 330, 500)},
            "fleurs-check/medium": {"eng": cell(24, 22, 22), "hin": cell(24, 12, 20), "total": cell(552, 160, 400)},
            "regional-check/long": {"total": cell(600, 0, 500)}, "regional-check/medium": {"total": cell(600, 0, 420)},
            "indic-check/phone": {c: cell(96, 5, 50) for c in check.PHONE},
            "pauses-check/pause": {"eng": cell(128, 120, 120), "total": cell(1024, 600, 700)},
            "calls/call": {"hin": cell(480, 100, 300), "total": cell(1200, 500, 800)}}


@pytest.mark.parametrize("i,part,cell,threshold", [
    (0, "fleurs-check/long", "total", 330), (1, "fleurs-check/medium", "total", 160),
    (2, "pauses-check/pause", "eng", 114), (3, "fleurs-check/long", "hin", 0),
    (4, "regional-check/long", "total", 420), (5, "regional-check/medium", "total", 330),
    (8, "pauses-check/pause", "total", 580), (9, "calls/call", "hin", 91), (10, "calls/call", "total", 476)])
def test_registered_conditions(i, part, cell, threshold):
    s = summary()
    if i == 3:
        s["indic-check/phone"]["hin"]["old"] = 58
        threshold = 20
    s[part][cell]["new"] = threshold
    assert len(check.judge(s)) == 11
    assert all(v["passed"] for v in check.judge(s))
    s[part][cell]["new"] = threshold - 1
    assert [j for j, v in enumerate(check.judge(s)) if not v["passed"]] == [i]


def test_old_and_new_phone_languages_are_judged_separately():
    s = summary()
    phone = s["indic-check/phone"]
    for code in ("ben", "hin", "mar"):
        phone[code]["old"] = phone[code]["new"]
    assert all(v["passed"] for v in check.judge(s))
    phone["ben"]["new"] -= 1
    assert not check.judge(s)[6]["passed"]
    for c in check.PHONE:
        if c in check.NEW:
            phone[c]["new"] = 38
    assert not check.judge(s)[7]["passed"]
    phone["tam"]["new"] += 4
    assert check.judge(s)[7]["passed"]


def test_accuracy_with_and_without_list_coverage():
    codes = list(check.CODES)
    h, t, d = (codes.index(c) for c in ("hin", "tam", "deu"))
    vectors = np.zeros((3, len(codes)))
    vectors[:, [h,t,d]] = [[.3,.2,.5],[.1,.8,.1],[.1,.2,.7]]
    rows = [("group","phone",i) for i in (h,t,d)]
    result = check.shortlist_report(rows, vectors)["en-hi-ta"]["group/phone"]
    assert result["population"] == 3 and result["covered"] == 2 and result["outside"] == 1
    assert result["open"] == 1 and result["limited"] == 2 and result["open_all"] == 2
    assert result["excluded_winner"] == 1


def test_counts_by_set_and_language():
    codes = list(check.CODES)
    e, h, t = codes.index("eng"), codes.index("hin"), codes.index("tam")
    rows = [("a", "long", e, e, e, e, .9, True), ("a", "long", e, h, e, e, .8, True), ("a", "long", t, e, t, e, .7, True),
            ("a", "medium", h, h, e, h, .6, True)]
    s = check.summarise(rows)
    assert s["a/long"]["eng"] == dict(n=2, old=1, new=2, original_list=2)
    assert s["a/long"]["tam"] == dict(n=1, old=0, new=1, original_list=0)
    assert s["a/long"]["total"] == dict(n=3, old=1, new=3, original_list=2)
    assert s["a/medium"]["total"] == dict(n=1, old=1, new=0, original_list=1)


def test_second_look_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(check, "OUT", tmp_path / "check.json")
    monkeypatch.setattr(check, "LOCK", tmp_path / "check.started")
    (tmp_path / "check.started").write_text("{}")
    with pytest.raises(FileExistsError):
        check.main()
