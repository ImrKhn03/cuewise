"""Compare packet results and timings. Keep per-packet scores and audio in memory."""
import json
import os
import subprocess
import sys

from cuewise import Cuewise
from model.activity import streams, ROOT, read_window, WORK
from fold_activity import DEST as CLIENT
from model.integrity import sha
from vad_replay import pcm16


def main():
    cw=Cuewise.load(CLIENT,threads=1)
    row=streams("check")[0]
    x=read_window(ROOT/row["audio_path"],25.,41.)
    audio=pcm16(x)
    result=subprocess.run(["node","js/vad-replay.mjs"],input=audio,check=True,capture_output=True,
                          env={**os.environ,"PYTHON":sys.executable})
    data=json.loads(result.stdout)
    for with_ref,output in zip([False,True],data["packets"],strict=True):
        stream=cw.vad()
        if len(output)*1024!=len(audio):
            raise ValueError("packet count changed")
        for i,answer in enumerate(output):
            block=audio[i*1024:(i+1)*1024]
            reference=stream.push(block, block if with_ref else None)
            if any(abs(answer[k]-v)>1e-6 if isinstance(v,float) else answer[k]!=v for k,v in reference.items()):
                raise ValueError("client disagreement")
    report=dict(code=sha(__file__),node=sha("js/vad-replay.mjs"),client=sha(CLIENT),
                compared=2*len(audio)//1024,timing=data["timing"])
    with (WORK/"vad-node-final.json").open("x") as f:
        json.dump(report,f,indent=2)
    print(report)


if __name__=="__main__":
    main()
