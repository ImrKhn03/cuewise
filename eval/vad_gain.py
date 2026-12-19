"""Select the streaming level normalization on the 12 development calls only."""
import json
import numpy as np
import torch
from model.activity import WORK, RATE, ROOT, Silero, streams, stats, read_window, spectrogram, noise
from model.activity_build import load_activity
from model.integrity import sha, dataset_key


def main():
    torch.set_num_threads(1)
    net=load_activity()
    teacher=Silero()
    rows=streams("val")
    info=json.loads((WORK/"activity.json").read_text())
    if info["inputs"]["val"]!=dataset_key(rows,ROOT):
        raise ValueError("different validation")
    options=[(.02,-1.5),(.05,-1.5),(.02,-.4),(.05,-.4),(.02,-.25),(.05,-.25)]
    rng=np.random.default_rng(650)
    total={k:[[],[],[]] for k in options}
    for i,r in enumerate(rows):
        x=read_window(ROOT/r["audio_path"],25.,65.)
        p=teacher.probabilities(x)
        for j,clip in enumerate((x,noise(x,rng,(10.,10.)),x*.1)):
            # Compute only every fifth frame. Endings at multiples of 160 ms align with the mel grid.
            clip=np.pad(clip,(20480,0))
            power=np.cumsum(np.square(clip,dtype=float))
            pos=np.arange(20480+2560,len(clip)+1,2560)-1
            gain=np.sqrt((power[pos]-power[pos-20480])/20480+1e-7)
            mel=spectrogram(clip)
            ends=(pos+1)//160
            batch=np.stack([mel[:,t-32:t-1] for t in ends])
            for k in options:
                minimum,floor=k
                a=batch-.5*np.log10(np.maximum(gain,minimum))[:,None,None]
                a=np.maximum(a,np.maximum(floor,a.max((1,2),keepdims=True)-2.))
                with torch.no_grad():
                    y=net(torch.tensor(a,dtype=torch.float32)).sigmoid()[:,0,0].numpy()
                total[k][j].append(np.stack((y,p[4::5])))
        if (i+1)%6==0:
            print(i+1,flush=True)
    results=[]
    for (level,floor),groups in total.items():
        scores=[stats(*np.concatenate(g,axis=1)) for g in groups]
        utility=np.mean([s["f1"] for s in scores])
        results.append(dict(level=level,floor=floor,metrics=scores,utility=utility))
        print(level,floor,[(round(v["recall"],3),round(v["fpr"],3)) for v in scores],utility)
    with (WORK/"gain.json").open("x") as f:
        json.dump(dict(code=sha(__file__),activity=info["weights"],results=results,
                       selected=max(results,key=lambda r:r["utility"])),f,indent=2)


if __name__=="__main__":
    main()
