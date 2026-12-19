"""Compare faint sounds and nearby speech through the browser gate and streaming VAD."""
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import onnxruntime as ort

from cuewise import Cuewise
from live_dev import cases
from model.integrity import sha
from noise_check import N, pcm
from paired_device import outcome
sys.path.insert(0,"examples/mic_console")
import console_session as console

GUARD = Path("examples/mic_console/static/realtime.js")
# Run the actual browser code offline. Each response includes only local PCM and event flags.
NODE = """
import {RoomGuard} from './examples/mic_console/static/realtime.js';
import fs from 'node:fs';
const batch = JSON.parse(fs.readFileSync(0,'utf8'));
for (const [item,playing] of batch) {
  const g = new RoomGuard(), audio = Buffer.from(item, 'base64'), flags = [];
  for(let i=0; i<audio.length; i+=1024) {
    const packet={mic:new Int16Array(audio.buffer,audio.byteOffset+i,512),playing};
    g.filter(packet);
    flags.push(!packet.veto);
  }
  console.log(JSON.stringify([audio.toString('base64'),flags]));
}
"""


def guarded(items,playing=True):
    import base64
    payload = [[base64.b64encode(x).decode(),playing] for x in items]
    result = subprocess.run(["node","--input-type=module","-e",NODE],
                            input=json.dumps(payload),text=True,capture_output=True,check=True)
    for line in result.stdout.splitlines():
        value,flags = json.loads(line)
        yield base64.b64decode(value),flags


def fixtures():
    clips = list(N.signals("check"))
    for i,x in enumerate(clips):
        # Model a remote voice using attenuation only. No claim of room realism.
        ref = pcm(.04*clips[(i+1)%len(clips)])
        for name,level in (("faint",-59),("quiet",-39),("normal",-24)):
            yield name,pcm(x*10**(level/20)),ref,None
        noise = np.zeros_like(x)
        noise[32000:32040] = .2
        yield "click",pcm(noise),ref,None
    counts = Counter()
    for e in cases("device"):
        if counts[e.target]>=12:
            continue
        counts[e.target] += 1
        def tail(raw):
            buf = raw[2*e.warm:]
            return buf+bytes((-len(buf))%1024)
        yield e.target,tail(e.mic),tail(e.ref),e.onset/16
        if sum(counts.values())==24:
            break


def play(engine,raw,reference,onset,flags):
    stream = console.LiveDetector(engine.live())
    started,stopped,reads = False,None,0
    for i in range(0,len(raw),1024):
        x,r = raw[i:i+1024],reference[i:i+1024]
        stream.stream.clock.veto = flags is not None and not flags[i//1024]
        for event in stream.push(x,r,agent_speaking=True):
            started |= event["event"]=="speech_start"
            reads += int("read_ms" in event)
            if not stopped and event["action"]=="interrupt" and (flags is None or flags[i//1024]):
                stopped = event
    c = Counter(cases=1,starts=int(started),stops=int(bool(stopped)),reads=reads)
    if onset is not None:
        c["timely"] = int(outcome(True,False,onset,stopped)=="timely")
    return c


def waiting(engine):
    # Reproduce a pending reply. A fresh onset by itself used to cancel
    # pending batch transcription. These checks cover detector starts only.
    signals = list(N.signals("check"))
    pairs = []
    for i,caller in enumerate(signals):
        previous = pcm(caller*.06)+bytes(2*512*35)
        other = signals[(i+1)%len(signals)]
        for label,level in [("remote",-56),("soft",-39),("near",-24)]:
            pairs.append((label,previous,pcm(other*10**(level/20))))
    processed = guarded([first+later for _,first,later in pairs],playing=False)
    result = {}
    for (key,first,later),(filtered,_) in zip(pairs,processed,strict=True):
        counts = result.setdefault(key,Counter())
        counts["cases"] += 1
        for k,x in (("raw",first+later),("guarded",filtered)):
            stream = engine.live()
            seen = False
            for i in range(0,len(x),1024):
                for e in stream.push(x[i:i+1024]):
                    if i>=len(first) and e["event"]=="speech_start":
                        seen = True
            counts[k] += int(seen)
    return result


def run():
    ort.set_default_logger_severity(3)
    engine = Cuewise.load(N.MODEL,threads=3)
    samples = list(fixtures())
    filtered = list(guarded([x for _,x,_,_ in samples]))
    result = {}
    for (name,x,ref,onset),(y,flags) in zip(samples,filtered,strict=True):
        pair = result.setdefault(name,dict(raw=Counter(),guarded=Counter()))
        for arm,audio,mode in (("raw",x,None),("guarded",y,flags)):
            pair[arm].update(play(engine,audio,ref,onset if name=="take" else None,mode))
    print(result)
    pending = waiting(engine)
    print("waiting",pending)
    report = dict(graph=sha(N.MODEL),code=sha(__file__),browser=sha(GUARD),host=sha(console.__file__),
                  counts=result,waiting=pending)
    (N.OUT/"guard.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    run()
