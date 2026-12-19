"""Separate the direct-copy regression from the harder speakerphone simulation."""
import json
import numpy as np
from cuewise import Cuewise
from fold_activity import DEST, WORK, sha
from vad_replay import replay, trimmed, OUT, VOICES, SCRIPTS, mixtures
from model.echo_data import echo_of, rms
from voice_check import duplex


def main():
    model=Cuewise.load(DEST,threads=1)
    wavs={(v,i):OUT/"elevenlabs"/f"{v}-{i}.wav" for v in range(len(VOICES)) for i in range(len(SCRIPTS))}
    if {p.name:sha(p) for p in wavs.values()}!=json.loads((OUT/"elevenlabs.json").read_text())["wav_sha256"]:
        raise ValueError("changed clips")
    clips={k:trimmed(p) for k,p in wavs.items()}
    report=dict(model=sha(DEST),code=sha(__file__),direct_full=duplex(model,clips))
    rng=np.random.default_rng(87142)
    for k in ("direct","room"):
        seen=started=stops=echoes=0
        for kind,x,ref in mixtures(clips):
            if kind!="playback_only":
                continue
            if k=="room":
                x=echo_of(ref,rng,max(.001,rms(ref)*10**(-15/20)))
                x+=rng.normal(0,.00015,len(ref)).astype(np.float32)
            _,events=replay(model,x,reference=ref)
            cue=model.predict(x,agent_audio=ref,agent_speaking=True)
            seen+=1
            started+=int(bool(events))
            echoes+=int(cue.echo>=.5)
            stops+=int(cue.action=="interrupt")
        report[k]=dict(n=seen,started=started,echo_flags_at_end=echoes,interrupt_at_end=stops)
    with (WORK/"playback.json").open("x") as f:
        json.dump(report,f,indent=2)
    print(report)


if __name__=="__main__":
    main()
