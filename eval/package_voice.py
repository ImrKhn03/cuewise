"""Assemble a local runtime bundle from an explicit file list. Never bundle recordings."""
import hashlib
import json
from pathlib import Path
import re
import zipfile

ROOT = Path("runs/full-v094")
MODEL = ROOT / "timed/cuewise-full.onnx"
ARCHIVE = ROOT / "Cuewise-Full-v0.9.4.zip"


def main():
    sources = [
        "pyproject.toml", "LICENSE", "NOTICE", "js/voice.mjs", "js/voice.test.mjs",
        "js/cuewise.mjs", "js/check-audio.mjs", "docs/full-v09.md", "docs/full-v09.json",
        "docs/full-v094.md", "docs/full-v094.json",
        "docs/full-v093.md", "docs/full-v093.json", "docs/full-v092.md", "docs/full-v092.json", "docs/timer-audit.json",
        "docs/repeated-v08.md", "docs/repeated-v08.json", "runs/full-v094/timed/package.json", str(MODEL),
        *sorted(str(p) for p in Path("python/cuewise").rglob("*.py")),
    ]
    files = {name: Path(name).read_bytes() for name in sources}
    digest = hashlib.sha256(files[str(MODEL)]).hexdigest()
    if digest != json.loads(files["docs/full-v094.json"])["package"]["sha256"]:
        raise ValueError("report and model do not match")
    files["MODEL.sha256"] = f"{digest}  {MODEL}\n".encode()
    readme = Path("README.md").read_text()
    usage = readme[readme.index("## What it decides"):readme.index("## Recorded-call checks")]
    frameworks = readme[readme.index("## Plug into a framework"):readme.index("## Settings")]
    files["README.md"] = (Path("docs/voice-quickstart.md").read_text() + "\n" + usage + frameworks).encode()
    if any(re.search(rb"sk_[0-9a-fA-F]{24,}", data) for data in files.values()):
        raise ValueError("unexpected credential-like value")
    with zipfile.ZipFile(ARCHIVE, "x", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    with zipfile.ZipFile(ARCHIVE) as z:
        if z.testzip() or z.namelist() != list(files):
            raise ValueError("invalid bundle")
    print(ARCHIVE, ARCHIVE.stat().st_size, hashlib.sha256(ARCHIVE.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
