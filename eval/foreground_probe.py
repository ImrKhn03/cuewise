"""Replay browser microphone processing followed by the real packet detector."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import subprocess
import numpy as np
import onnxruntime as ort
from cuewise import Cuewise
from model import noise_skill as N
from model.integrity import sha
import foreground_cases as C

BROWSER = Path("examples/mic_console/static/realtime.js")
CONTROL = C.ROOT/"control.mjs"
EXPECTED = "9063a1ce268f0f0667098142113dd0fc12de459869e118f2fa6a122d87ded649"
NODE = """
import {pathToFileURL} from 'node:url';
import fs from 'node:fs';
const [module, length, split, config] = process.argv.slice(1);
const {RoomGuard} = await import(pathToFileURL(module));
const data = fs.readFileSync(0);
const count = data.length / 1024;
const flags = Buffer.alloc(count);
for (let i=0;i<count;i+=Number(length)) {
  const guard = new RoomGuard(JSON.parse(config));
  for (let j=0;j<Number(length);j++) {
    if(j===Number(split)) guard.resetTurn();
    const packet = {mic:new Int16Array(data.buffer,data.byteOffset+(i+j)*1024,512), playing:false};
    guard.filter(packet);
    guard.observe(packet.near);
    flags[i+j] = Number(guard.speech);
  }
}
process.stdout.write(Buffer.concat([flags,data]));
"""


def snapshot():
    C.ROOT.mkdir(exist_ok=True,parents=True)
    if not CONTROL.exists():
        text = BROWSER.read_text()
        start = text.index("export class RoomGuard")
        end = text.index("\n}",start)+2
        CONTROL.write_text(text[start:end]+"\n")


def apply(rows,module,config):
    args = ["node","--input-type=module","-e",NODE,str(module),str(C.LENGTH),str(C.SECOND),json.dumps(config)]
    data = b"".join(t.pcm.tobytes() for t in rows)
    got = subprocess.run(args,input=data,stdout=subprocess.PIPE,check=True).stdout
    n = len(rows)*C.LENGTH
    if len(got)!=n+len(data):
        raise ValueError("truncated guard result")
    flag = np.frombuffer(got,np.uint8,count=n).reshape(len(rows),C.LENGTH)
    val = np.frombuffer(got,"<i2",offset=n).reshape(len(rows),C.LENGTH,C.PACKET)
    return zip(val,flag,strict=True)


def measure(engine,pcm,flag):
    # One real packet at a time. The anchor and gap repeat across conditions,
    # so the detector can be restarted from exactly the same state.
    stream = engine.live()
    idx = []
    active = False
    for j,block in enumerate(pcm):
        row, = stream.push(block.tobytes())
        if j==C.SECOND-1:
            active = row["speaking"]
        if j>=C.SECOND and row["event"]=="speech_start":
            idx.append(j-C.SECOND)
    return dict(active=int(active),starts=int(bool(idx)),multiple=int(len(idx)>1),
                eligible=int(bool(idx) and (flag is None or flag[-1])),
                delay=(idx[0]+1)*32 if idx else None)


def summarize(rows,arms):
    result = {}
    for kind in C.KINDS:
        subset = [r for r in rows if r["kind"]==kind]
        item = dict(n=len(subset))
        for arm in arms:
            times = [r[arm]["delay"] for r in subset if r[arm]["delay"] is not None]
            counts = {k:sum(r[arm][k] for r in subset) for k in ("active","starts","eligible","multiple")}
            item[arm] = dict(**counts,p50=float(np.median(times)) if times else None)
        result[kind] = item
    return result


def run(part,name,candidate=None,config=None):
    ort.set_default_logger_severity(3)
    if sha(N.MODEL)!=EXPECTED:
        raise ValueError("changed detector")
    engine = Cuewise.load(N.MODEL,threads=1)
    snapshot()
    arms = ["raw","control"]
    if candidate:
        arms.append("candidate")
    specs = {"control":(CONTROL,None),"candidate":(candidate,config)}
    report = dict(graph=sha(N.MODEL),code=sha(__file__),source=sha(C.__file__),part=part,
                  index=sha(C.INDEX),control=sha(CONTROL),candidate=sha(candidate) if candidate else None,
                  config=config,rows=[])
    for i,(lang,items) in enumerate(C.batches(part)):
        results = [dict(lang=lang,group=trial.number,kind=trial.kind,level=round(trial.level,2),
                        relative=round(trial.relative,2)) for trial in items]
        for arm in arms:
            pair = ((r.pcm,None) for r in items) if arm=="raw" else apply(items,*specs[arm])
            for row,(x,flags) in zip(results,pair,strict=True):
                row[arm] = measure(engine,x,flags)
        report["rows"].extend(results)
        if (i+1)%8==0:
            print(i+1,len(report["rows"]),flush=True)
    report["summary"] = summarize(report["rows"],arms)
    for k,v in report["summary"].items():
        print(k,[(a,v[a]["starts"],v[a]["eligible"],v[a]["p50"]) for a in arms])
    with (C.ROOT/(name+".json")).open("x") as f:
        json.dump(report,f,allow_nan=False)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("part",choices=C.GROUPS)
    parser.add_argument("name")
    parser.add_argument("--candidate",type=Path)
    parser.add_argument("--weights",type=Path)
    args = parser.parse_args()
    run(args.part,args.name,args.candidate,json.loads(args.weights.read_text()) if args.weights else None)
