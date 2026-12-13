import shutil

import pyarrow as pa
import pyarrow.parquet as pq

import prepare_smart_turn as S


def shard(path):
    rows = [("a", "eng", True), ("b", "hin", False), ("c", "hin", True), ("d", "spa", True)]
    pq.write_table(pa.table({"id": [r[0] for r in rows], "language": [r[1] for r in rows], "endpoint_bool": [r[2] for r in rows],
                             "midfiller": [False] * 4, "endfiller": [False] * 4, "synthetic": [False] * 4, "dataset": ["x"] * 4}), path)


def test_another_language_is_kept_in_its_own_folder_and_manifests(tmp_path, monkeypatch):
    source = tmp_path / "remote.parquet"; shard(source)
    monkeypatch.setattr(S, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(S, "download", lambda url, dest, fmt="raw": (dest.parent.mkdir(parents=True, exist_ok=True), shutil.copy(source, dest), dest)[2])
    kept = S.import_shard("train", "data/train-00000.parquet", tmp_path / "data" / "raw", "hin")
    assert kept == tmp_path / "data" / "smart_turn_hin" / "train" / "train-00000.parquet"
    assert pq.read_table(kept)["id"].to_pylist() == ["b", "c"] and not (tmp_path / "data" / "raw" / "train-00000.parquet").exists()
    english = S.import_shard("train", "data/train-00000.parquet", tmp_path / "data" / "raw")
    assert english.parent == tmp_path / "data" / "smart_turn" / "train" and pq.read_table(english)["id"].to_pylist() == ["a"]
    counts = S.write_manifests("hin")
    assert sum(c["clips"] for c in counts.values()) == 2
    rows = [r for split in ("train", "val") for r in map(__import__("json").loads, open(tmp_path / "data" / "manifests" / "smart_turn_hin" / f"{split}.jsonl"))]
    assert {r["id"] for r in rows} == {"smart_turn_hin/b", "smart_turn_hin/c"} and {r["corpus"] for r in rows} == {"smart_turn_hin"}
    assert all(r["audio_path"] == "smart_turn_hin/train/train-00000.parquet" for r in rows)


def test_a_share_of_the_other_languages_is_kept_apart(tmp_path, monkeypatch):
    source = tmp_path / "remote.parquet"; shard(source)
    monkeypatch.setattr(S, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(S, "download", lambda url, dest, fmt="raw": (dest.parent.mkdir(parents=True, exist_ok=True), shutil.copy(source, dest), dest)[2])
    S.import_shard("train", "data/train-00000.parquet", tmp_path / "data" / "raw", "hin", others_share=1.0)
    others = tmp_path / "data" / "smart_turn_others" / "train" / "train-00000.parquet"
    assert pq.read_table(others)["id"].to_pylist() == ["d"]          # not English, not Hindi
    S.write_manifests(S.OTHERS)
    rows = [__import__("json").loads(l) for split in ("train", "val") for l in open(tmp_path / "data" / "manifests" / "smart_turn_others" / f"{split}.jsonl")]
    assert [(r["id"], r["language"]) for r in rows] == [("smart_turn_others/d", "spa")]
    S.import_shard("train", "data/train-00001.parquet", tmp_path / "data" / "raw", "hin")
    assert not (others.parent / "train-00001.parquet").exists()      # no share asked: nothing extra is kept
    share = sum(S.sampled(str(i), 0.15) for i in range(4000)) / 4000
    assert 0.13 < share < 0.17 and S.sampled("x", 0.15) == S.sampled("x", 0.15)
