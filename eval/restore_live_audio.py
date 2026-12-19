"""Recreate the optional FLEURS calibration cache from its pinned manifests."""
import argparse
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import live_sources
import regional_sources
from live_sources import DATA, LANG, REPOS, sha, store


def restore(name):
    manifest = json.loads((DATA / (name + ".json")).read_text())
    if tuple(manifest["source"]) != REPOS["fleurs"]:
        raise ValueError("unrecognized source")
    dest = DATA / name
    for code in (LANG if name == "fleurs-calibrate" else regional_sources.NEW):
        wanted = [r for r in manifest["entries"] if r["lang"] == code]
        if all((dest / r["file"]).is_file() and sha(dest / r["file"]) == r["sha"] for r in wanted):
            continue
        with tempfile.TemporaryDirectory(dir=DATA) as tmp:
            scratch = Path(tmp)
            if name == "fleurs-calibrate":
                (scratch / "fleurs-dev").mkdir()
                (scratch / "fleurs-dev" / (code + ".json")).write_bytes((DATA / "fleurs-dev" / (code + ".json")).read_bytes())
                with patch.object(live_sources, "DATA", scratch), patch.object(live_sources, "LANG", {code: LANG[code]}):
                    live_sources.fleurs(scratch, "calibrate")
                folder = scratch / name
            else:
                folder = scratch
                regional_sources.fleurs(code, "dev", scratch, scratch)
            for row in wanted:
                path = folder / row["file"]
                if path.parent != folder or sha(path) != row["sha"]:
                    raise ValueError("unexpected audio")
                store(dest / path.name, path.read_bytes())
        print("restored", name, code, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("partition", choices=["fleurs-calibrate", "regional-dev"])
    restore(parser.parse_args().partition)
