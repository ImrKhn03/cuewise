"""Package the first donor trial for offline shadow evaluation only."""
import hashlib
import json
from pathlib import Path
import re
import zipfile

ROOT = Path("runs/full-v095")
MODEL = ROOT / "candidate/cuewise-full.onnx"
ARCHIVE = ROOT / "Cuewise-Full-v0.9.5-experimental.zip"


def main():
    sources = [
        "pyproject.toml", "LICENSE", "NOTICE", "js/voice.mjs", "js/voice.test.mjs",
        "js/cuewise.mjs", "js/check-audio.mjs", "docs/full-v095.md", "docs/full-v095.json",
        "docs/full-v094.md", "docs/full-v094.json", "docs/full-v093.md", "docs/full-v093.json",
        "docs/full-v092.md", "docs/full-v092.json", "docs/full-v09.md", "docs/full-v09.json",
        "docs/repeated-v08.md", "docs/repeated-v08.json", "docs/timer-audit.json", str(MODEL),
        *sorted(str(p) for p in Path("python/cuewise").rglob("*.py")),
    ]
    files = {name: Path(name).read_bytes() for name in sources}
    info = json.loads(files["docs/full-v095.json"])
    digest = hashlib.sha256(files[str(MODEL)]).hexdigest()
    if digest != info["trial"]["model"] or info["decisions"]["candidate"]["default"]:
        raise ValueError("expected the verified experimental model")
    files["MODEL.sha256"] = f"{digest}  {MODEL}\n".encode()
    for name in ("js/voice.mjs", "js/voice.test.mjs"):
        files[name] = files[name].replace(b"runs/full-v094/timed/cuewise-full.onnx",str(MODEL).encode())
    header = """# Cuewise Full v0.9.5 · Experimental interruption transfer

**Offline evaluation only. Leave automatic interruption control disabled.** The first transfer caused 42 false stops versus 28 for v0.9.4 in the partner replay. It reduced false stops with unrelated synthetic playback. See the [evaluation and JavaScript example](docs/full-v095.md) before using it.

This isolated ZIP defaults to the first experimental graph. The main checkout still defaults to v0.9.4. The conservative graph is excluded. Use the bundled runtime for the optional waveform input. Only supply overlapMs of 500 at the actual 500 ms caller-onset read during synchronized playback. The graph uses its previous behavior for ordinary pause decisions. The client runs entirely locally. See [NOTICE](NOTICE) for the Pipecat attribution.

"""
    quickstart = Path("docs/voice-quickstart.md").read_text().split("\n",2)[2]
    quickstart = quickstart.replace("and `overlap_at_500ms`",", `overlap_at_500ms` and `intent_pcm`").replace("` ,","`,")
    files["README.md"] = (header+quickstart).encode()
    if any(re.search(rb"sk_[0-9a-fA-F]{24,}", data) for data in files.values()):
        raise ValueError("unexpected key")
    with zipfile.ZipFile(ARCHIVE,"x",zipfile.ZIP_DEFLATED) as z:
        for name,data in files.items():
            z.writestr(name,data)
    print(ARCHIVE,ARCHIVE.stat().st_size,hashlib.sha256(ARCHIVE.read_bytes()).hexdigest())


if __name__=="__main__":
    main()
