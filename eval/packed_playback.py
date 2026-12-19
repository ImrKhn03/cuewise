"""Replay the scripted direct and simulated room conditions against the final graph."""
import json
import numpy as np
from cuewise import Cuewise
from pack_check import PATH,WORK,sha
from vad_replay import replay, trimmed, OUT, VOICES, SCRIPTS, mixtures
from model.echo_data import echo_of,rms
from voice_check import duplex
from model.pack_full import BASE


def main():
    models=[Cuewise.load(path,threads=2) for path in (BASE,PATH)]
    wavs={(v,i):OUT/"elevenlabs"/f"{v}-{i}.wav" for v in range(len(VOICES)) for i in range(len(SCRIPTS))}
    if {p.name:sha(p) for p in wavs.values()}!=json.loads((OUT/"elevenlabs.json").read_text())["wav_sha256"]:
        raise ValueError("changed scripts")
    clips={k:trimmed(p) for k,p in wavs.items()}
    report=dict(model=sha(PATH),code=sha(__file__),duplex=duplex(models[-1],clips))
    rng=np.random.default_rng(87142)
    for kind in ("direct","room"):
        starts=[0,0]
        echoes=[0,0]
        stops=[0,0]
        n=0
        for label,x,ref in mixtures(clips):
            if label!="playback_only":
                continue
            if kind=="room":
                x=echo_of(ref,rng,max(.001,rms(ref)*10**(-15/20)))
                x+=rng.normal(0,.00015,len(ref)).astype(np.float32)
            n+=1
            for i,model in enumerate(models):
                _,events=replay(model,x,reference=ref)
                cue=model.predict(x,agent_audio=ref,agent_speaking=True)
                starts[i]+=int(bool(events))
                echoes[i]+=int(cue.echo>=.5)
                stops[i]+=int(cue.action=="interrupt")
        report[kind]=dict(n=n,starts=starts,echoes=echoes,stops=stops)
        if echoes[1]<echoes[0] or stops[1]>stops[0] or starts[1]>starts[0]:
            raise ValueError(f"regression {report}")
    with (WORK/"playback.json").open("x") as f:
        json.dump(report,f,indent=2)
    print(report)


if __name__=="__main__":
    main()
