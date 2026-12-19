"""Test a brand-new extraction from an unrelated working directory without repo imports."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile


def run(package):
    with tempfile.TemporaryDirectory() as root:
        home=Path(root).resolve()
        bundle=home/"Full evaluation"
        with zipfile.ZipFile(package) as z:
            if len(set(z.namelist()))!=len(z.namelist()) or any(
                    Path(name).is_absolute() or ".." in Path(name).parts or name.endswith((".wav",".flac",".mp3",".ogg",".parquet"))
                    for name in z.namelist()):
                raise ValueError("unsafe archive")
            z.extractall(bundle)
        files={p.relative_to(bundle).as_posix():p for p in bundle.rglob("*") if p.is_file()}
        manifest=dict(line.split("  ",1)[::-1] for line in files["SHA256SUMS"].read_text().splitlines())
        if set(manifest)!=set(files)-{"SHA256SUMS"}:
            raise ValueError("incomplete manifest")
        for name,digest in manifest.items():
            content=files[name].read_bytes()
            if hashlib.sha256(content).hexdigest()!=digest:
                raise ValueError("changed file")
            if name.endswith(".md"):
                for link in re.findall(r"\]\(([^)]+)\)",content.decode()):
                    if link.startswith(("https://","http://","#")):
                        continue
                    if not (files[name].parent/link.split("#")[0]).resolve().exists():
                        raise ValueError(f"broken link {name} {link}")
        if sum(p.endswith(".onnx") for p in files)!=1:
            raise ValueError("wrong model count")
        env={k:v for k,v in os.environ.items() if k in {"PATH","HOME","LANG","TMPDIR"}}
        env.update(PYTHON=sys.executable,PYTHONDONTWRITEBYTECODE="1",LANGUAGES="en-IN,hi,ta-IN")
        def execute(*args):
            result=subprocess.run(args,cwd=home,env=env,text=True,capture_output=True,timeout=120)
            if result.returncode:
                print(result.stdout[-1200:],result.stderr[-700:])
                raise RuntimeError("package smoke failed")
            return result.stdout
        test=execute("node","--test",str(files["js/live.test.mjs"]))
        if not re.search(r'(pass 4|✔ .*draft cancellation)',test) or not re.search(r"skipped 0",test):
            raise ValueError("expected all four JS tests to run\n"+test[-350:])
        sample=json.loads(execute("node",str(files["js/try-full.mjs"]),"--demo"))
        if (sample["outputs"]!=11 or sample["language_count"]!=48 or sample["barge_in_threshold"]!=.5
                or not Path(sample["model"]).samefile(files["cuewise-full.onnx"])
                or sample["cue"]["language"] not in ("hin","eng","tam")):
            raise ValueError("broken Node example")
        uri=files["js/voice.mjs"].as_uri()
        execute("node","--input-type=module","-e",
            "import {loadFull} from '"+uri+"';const e=await loadFull({python:process.env.PYTHON});"
            "try {if(!e.info.live_playback || e.info.languages.length!==48)throw Error('wrong default')}finally{await e.close()}")
        env["PYTHONPATH"]=str(bundle/"python")
        execute(sys.executable,"-c",
            "import cuewise,sys,pathlib; from cuewise import Cuewise; "
            "assert pathlib.Path(cuewise.__file__).is_relative_to(sys.argv[1]); "
            "m=Cuewise.load(sys.argv[2],languages=['en-IN','hi','ta'],turn_profile='general'); "
            "assert len(m.languages)==48 and m.policy.barge_threshold==.5; "
            "assert len(m.live().push(bytes(1024)))==1; "
            "assert m.predict(b'\\0\\1'*16000,silence_ms=200).language in ('hin','eng','tam')",
            str(bundle),str(files["cuewise-full.onnx"]))
        print(json.dumps(dict(bundle=package.name,sha=hashlib.sha256(package.read_bytes()).hexdigest(),
              model=manifest["cuewise-full.onnx"],files=len(files),javascript_tests=4,
              default_node_ok=True,python_ok=True,outputs=sample["outputs"],languages=sample["language_count"])))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("bundle",type=Path)
    run(p.parse_args().bundle)
