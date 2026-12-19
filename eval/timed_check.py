"""Compare all 11 outputs of the default branch with the pinned intermediate export."""
import json
import numpy as np
from cuewise import Cuewise
from model.full_records import records, sample, waveform
from model.integrity import sha
from timed_full import PATH, FINAL, WORK
from voice_check import OUT, trimmed, SCRIPTS, VOICES, duplex


def main():
    a,b=[Cuewise.load(p,threads=4) for p in (PATH,FINAL)]
    if a.policy!=b.policy or a._outputs!=b._outputs or not b._timed_overlap:
        raise ValueError("incompatible interface")
    rows=[r for n in ("otospeech_task","open_yap","perit","otospeech_280h")
          for r in sample([r for r in records(n) if r.get("event")=="pause"],24)]
    counts=changed=0
    for i,row in enumerate(rows):
        x=waveform(row)
        if i%4==0:
            x=x[-16000:]
        ref=waveform(rows[(i+37)%len(rows)])
        for other in (None,ref):
            original=a._run(x,other)
            current=b._run(x,other)
            special=b._run(x,other,timed_overlap=True)
            for key in a._outputs:
                np.testing.assert_array_equal(original[key],current[key],err_msg=key)
                if other is None or key not in ("barge_in","backchannel"):
                    np.testing.assert_array_equal(current[key],special[key],err_msg=key)
            counts+=1
            changed+=int(not np.array_equal(current["barge_in"],special["barge_in"]))
    if not changed:
        raise ValueError("missing 500ms edit")
    files={(v,i):OUT/"elevenlabs"/f"{v}-{i}.wav" for v in range(len(VOICES)) for i in range(len(SCRIPTS))}
    check=duplex(b,{key:trimmed(p) for key,p in files.items()})
    if check!=json.loads((PATH.parent/"package.json").read_text())["scripted"]:
        raise ValueError("changed script scores")
    out=dict(code=sha(__file__),source=sha(PATH),final=sha(FINAL),paired=counts,
             modified_barge_scores=changed,scripted=check)
    with (WORK/"timed-check.json").open("x") as f:
        json.dump(out,f,indent=2)
    print(out)


if __name__=="__main__":
    main()
