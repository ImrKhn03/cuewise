"""Post-hoc stress test of the fixed 500ms edit with unrelated TTS playback."""
import json
import numpy as np
import onnx
from cuewise import runtime
from skill_screen import instrument
from model.pack_full import BASE, WORK
from model.integrity import sha,dataset_key
from model.overlap_cache import eligible
from model.full_records import records,sample,ROOT,guard
from model.data import read_window
from model.echoed import with_echo
from model.skill_blend import pair
from voice_check import OUT,trimmed


def main():
    rows=sample(eligible(records("otospeech_280h")),1505)
    guard(rows)
    config=json.loads((WORK/"selection.json").read_text())
    if (config["parent"]!=sha(BASE) or config["weights"]!=sha(WORK/"weights.npy")
            or dataset_key(rows,ROOT,paired=True)!=json.loads(open("docs/full-v093.json").read())["confirm"]["inputs"]):
        raise ValueError("changed input")
    clips=[OUT/"elevenlabs"/f"{v}-{i}.wav" for i in range(8) for v in range(2)]
    saved=json.loads((OUT/"elevenlabs.json").read_text())["wav_sha256"]
    if any(saved[p.name]!=sha(p) for p in clips):
        raise ValueError("changed playback")
    signals=[trimmed(p) for p in clips]
    delta=np.load(WORK/"weights.npy",allow_pickle=False)-pair(BASE)
    model=instrument(onnx.load(BASE))
    stats={k:dict(caught=0,stops=0,false_echo=0) for k in ("parent","echo","both")}
    for i,r in enumerate(rows):
        x=read_window(ROOT/r["audio_path"],r["audio_start"],r["audio_end"])
        agent=signals[i%len(signals)]
        # The agent continues speaking at the decision instant.
        ref=agent[:int(len(agent)*.75)]
        ref=np.pad(ref,(max(0,len(x)-len(ref)),0))[-len(x):]
        mic=with_echo(x,ref,np.random.default_rng((411,i)))
        values=model.run(["duplex.features","history.skip","short.direct","barge_in","echo"],
            {"input_features":runtime.features(mic),"agent_features":runtime.features(ref)})
        feat,skip,direct,p,e=values
        de,db=np.r_[feat[0],1.]@delta
        old=e.item()>=.5
        new=direct.item()>.5 or e.item()>=(1/(1+np.exp(de)))
        before=p.item()>=.5
        after=before if skip.item() else p.item()>=(1/(1+np.exp(db)))
        for k,echo,barge in (("parent",old,before),("echo",new,before),("both",new,after)):
            stats[k]["false_echo"]+=int(echo)
            stats[k]["caught" if r["overlap_class"]=="barge_in" else "stops"]+=int(barge and not echo)
        if (i+1)%500==0:
            print(i+1,flush=True)
    report=dict(code=sha(__file__),plan=sha(WORK/"late-plan.json"),n=len(rows),stats=stats,weights=config["weights"])
    with (WORK/"late.json").open("x") as f:
        json.dump(report,f,indent=2)
    print(report)


if __name__=="__main__":
    main()
