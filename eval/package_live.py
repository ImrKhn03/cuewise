"""Assemble one runnable local evaluation file plus its clients and measured scorecard."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import re
import zipfile

from live_lock import verify, MODEL, DEST, PARENT, SMART, WORK
from model.integrity import sha

SCORE=Path("docs/full-v097.json")
ZIP=WORK/"Cuewise-Full-v0.9.7-evaluation.zip"


def digest(b):
    return hashlib.sha256(b).hexdigest()


def report():
    seal=verify()
    result=dict(version="0.9.7",status="evaluation only",promoted=False,lock=seal,
                model=sha(MODEL),bytes=MODEL.stat().st_size,parent=sha(PARENT),smart_turn=sha(SMART),
                files={},replay={})
    index=json.loads((DEST/"locked.json").read_text())
    result["rules"]=index["rules"]
    for name in ("language-turns","overlap","turns","extra-spoken","extra-domain","paced-checked",
                 "timing","full-dev"):
        path=DEST/(name+".json")
        if name in ("extra-domain","paced-checked","timing","full-dev") and not path.exists():
            continue
        d=json.loads(path.read_text())
        token=d["protocol"]["lock"] if name=="turns" else d["lock"]
        if token!=seal:
            raise ValueError("changed evidence "+name)
        result["files"][str(path)]=sha(path)
        result["replay"][name]=d
    for p in (MODEL.parent/"numeric.json",MODEL.parent/"build.json"):
        result["files"][str(p)]=sha(p)
        result[p.stem]=json.loads(p.read_text())
    if (result["build"]["model"]!=result["model"] or len(result["build"]["heads"])!=11
            or len(result["build"]["codes"])!=48 or result["replay"]["language-turns"]["staged"]["passed"]):
        raise ValueError("inconsistent model or status")
    result["pending"]=[n for n in ("extra-domain","paced-checked","timing","full-dev") if n not in result["replay"]]
    return result


def files(model,score,report_path,guide,version):
    runtime=sorted(p.as_posix() for p in Path("python/cuewise").rglob("*.py"))
    include=["pyproject.toml","LICENSE","NOTICE","js/voice.mjs","js/cuewise.mjs","js/live.test.mjs",
             "js/try-full.mjs",str(score),str(report_path),str(guide),*runtime]
    data={k:Path(k).read_bytes() for k in include}
    data["cuewise-full.onnx"]=model.read_bytes()
    quick=data[str(guide)].decode()
    data["README.md"]=quick.replace("]("+report_path.name+")","]("+str(report_path)+")").replace(
        "](../NOTICE)","](NOTICE)").encode()
    data[str(report_path)]=data[str(report_path)].replace(" · [Roadmap](roadmap.md)".encode(),b"")
    orig=b"'runs/full-v094/timed/cuewise-full.onnx'"
    if data["js/voice.mjs"].count(orig)!=1:
        raise ValueError("unrecognized checkout default")
    data["js/voice.mjs"]=b"import { fileURLToPath } from 'node:url';\n"+data["js/voice.mjs"].replace(
        orig,b"fileURLToPath(new URL('../cuewise-full.onnx', import.meta.url))")
    for path in ["js/live.test.mjs","js/try-full.mjs"]:
        ref=b"../runs/full-v097/candidate/cuewise-full.onnx"
        if data[path].count(ref)!=1:
            raise ValueError("unrecognized example")
        data[path]=data[path].replace(ref,b"../cuewise-full.onnx")
    data["js/live.test.mjs"]=data["js/live.test.mjs"].replace(b"const check = { skip: !existsSync(model) };",
        b"assert.ok(existsSync(model), 'missing Full graph');\nconst check = {};")
    data["pyproject.toml"]=data["pyproject.toml"].replace(b'version = "0.0.1"',f'version = "{version}.dev0"'.encode())
    data["python/cuewise/__init__.py"]=data["python/cuewise/__init__.py"].replace(
        b'__version__ = "0.0.1"',f'__version__ = "{version}.dev0"'.encode())
    if sum(k.endswith(".onnx") for k in data)!=1 or any(
        re.search(rb"sk_[A-Za-z0-9]{24,}|/Users/[^/]+/",v) for v in data.values()):
        raise ValueError("unexpected model count, credential or local path")
    data["SHA256SUMS"]="".join(digest(data[k])+"  "+k+"\n" for k in sorted(data)).encode()
    return data


def archive(path,data):
    tmp=path.with_suffix(".part")
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for k in sorted(data):
            info=zipfile.ZipInfo(k,date_time=(2026,12,17,0,0,0))
            info.external_attr=0o100644<<16
            z.writestr(info,data[k],compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(tmp) as z:
        if (z.testzip() or len(z.namelist())!=len(data) or set(z.namelist())!=set(data)
                or any(z.read(k)!=b for k,b in data.items())):
            raise ValueError("archive verification failed")
    tmp.replace(path)
    print(path,path.stat().st_size,sha(path),flush=True)


def assemble():
    info=report()
    record=json.dumps(info,indent=2,allow_nan=False,ensure_ascii=False)+"\n"
    # Preserve file hashes without exposing the local workspace path in a portable bundle.
    root=str(Path.cwd().resolve())+"/"
    home=str(Path.home())+"/"
    record=record.replace(root,"").replace(home,"~/")
    SCORE.write_text(record)
    if json.loads(record)["model"]!=sha(MODEL):
        raise ValueError("wrong file")
    data=files(MODEL,SCORE,Path("docs/full-v097.md"),Path("docs/live-quickstart.md"),"0.9.7")
    archive(ZIP,data)


if __name__=="__main__":
    assemble()
