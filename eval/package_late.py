"""Build the standalone evaluation bundle for the frozen late-read study."""
import hashlib
import json
from pathlib import Path
import re
import zipfile

ROOT = Path("runs/full-v096")
MODEL = ROOT/"candidate/cuewise-full.onnx"
ZIP = ROOT/"Cuewise-Full-v0.9.6-evaluation.zip"


def main():
    sources = [
        "pyproject.toml", "NOTICE", "LICENSE", "js/check-overlap.mjs", "js/check-audio.mjs",
        "js/voice.mjs", "js/cuewise.mjs", "js/voice.test.mjs", "js/late.test.mjs",
        *[f"docs/full-v09{v}.{ext}" for v in ("","2","3","4","5","6") for ext in ("md","json")],
        "docs/timer-audit.json","docs/repeated-v08.md","docs/repeated-v08.json",str(MODEL),
        *sorted(str(p) for p in Path("python/cuewise").rglob("*.py")),
    ]
    files={name:Path(name).read_bytes() for name in sources}
    meta=json.loads(files["docs/full-v096.json"])
    digest=hashlib.sha256(files[str(MODEL)]).hexdigest()
    if meta["trial"]["model"]!=digest or not meta["passed_counts"]:
        raise ValueError("unexpected candidate")
    for name,h in {**meta["files"],**meta["replay"]["code"]}.items():
        if name in files and hashlib.sha256(files[name]).hexdigest()!=h:
            raise ValueError("runtime changed: "+name)
    quick=Path("docs/late-quickstart.md").read_text()
    files["README.md"]=quick.replace("](full-v096.md)","](docs/full-v096.md)").replace("](../NOTICE)","](NOTICE)").encode()
    files["MODEL.sha256"]=f"{digest}  {MODEL}\n".encode()
    for path in ("js/voice.mjs","js/voice.test.mjs"):
        old=b"runs/full-v094/timed/cuewise-full.onnx"
        if files[path].count(old)!=1:
            raise ValueError("unexpected default model path")
        files[path]=files[path].replace(old,str(MODEL).encode())
    if any(re.search(rb"sk_[0-9a-fA-F]{24,}",data) for data in files.values()):
        raise ValueError("unexpected credential")
    with zipfile.ZipFile(ZIP,"x",zipfile.ZIP_DEFLATED) as z:
        for name,data in files.items():
            z.writestr(name,data)
    print(ZIP,ZIP.stat().st_size,hashlib.sha256(ZIP.read_bytes()).hexdigest())


if __name__=="__main__":
    main()
