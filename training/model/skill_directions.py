"""Search the late readout with the earlier intervention constrained by each domain."""
import json
from itertools import product
import numpy as np
from .skill_blend import datasets, evaluate, pair, BASE, WORK, respects, sha


def main():
    initial=json.loads((WORK/"edits.json").read_text())
    if sha(WORK/"edit.npy")!=initial["edit"]:
        raise ValueError("changed transfer")
    candidate=np.load(WORK/"edit.npy",allow_pickle=False)
    old=pair(BASE)
    data=datasets()
    before=evaluate(data,old)
    assert before==initial["before"]
    # Mix only existing evidence for whether the speaker sustains a takeover:
    # 600 and 100ms similarity, contrast between two floor logits and the third logit.
    a=np.concatenate(list(data.values()))
    x=np.column_stack([a[:,164],a[:,165],a[:,162]-a[:,161],a[:,163],np.ones(len(a))])
    z=a[:,161:164]
    b=z[:,1]-np.logaddexp(z[:,0],z[:,2])+(a[:,:166]@old[:-1,1]+old[-1,1])*(a[:,166]==0)
    echo=(a[:,160]+a[:,:166]@candidate[:-1,0]+candidate[-1,0]>=0)|(a[:,167]>.5)
    allow=~(echo&(a[:,172]>0))
    y=a[:,170].astype(bool)
    rows=list(product((-.75,-.25,0,.25,.75),(-.75,-.25,0,.25,.75),(-.1,0,.1),(-.1,0,.1),
                      np.arange(-.6,.61,.04).round(2)))
    best=(-1,-1000)
    for index in range(0,len(rows),128):
        ops=np.array(rows[index:index+128])
        sent=(b[:,None]+(x@ops.T)*(a[:,166:167]==0)>=0)&allow[:,None]
        good=np.ones(len(ops),bool)
        rank=np.zeros(len(ops))
        start=0
        for k,group in data.items():
            end=start+len(group)
            positive=y[start:end]
            replies=sent[start:end]
            if k in ("echo","historical"):
                good &= replies[positive].sum(0)<=before[k]["playback_stops"]
            else:
                saved=before[k]["false_stops"]-replies[~positive].sum(0)
                gained=replies[positive].sum(0)-before[k]["interruptions"]
                good &= (saved>=0)&(gained>=0)
                rank+=gained+2*saved
            start=end
        for i in np.where(good)[0]:
            value=(float(rank[i]),-float(np.linalg.norm(ops[i])))
            if value>best:
                best,params=value,ops[i]
    w=candidate.copy()
    match,tail,contrast,third,bias=params
    w[161:,1]+=np.array([-contrast,contrast,third,match,tail,bias])
    current=evaluate(data,w)
    if not respects(before,current):
        raise ValueError("regression")
    # Freeze this edit and independent ablations before reading confirmation scores.
    with (WORK/"weights.npy").open("xb") as f:
        np.save(f,w)
    result=dict(code=sha(__file__),parent=sha(BASE),initial=sha(WORK/"edit.npy"),choice=params.tolist(),
                rank=best[0],checks=current,weights=sha(WORK/"weights.npy"),rooms=sha(WORK/"rooms.json"))
    with (WORK/"selection.json").open("x") as f:
        json.dump(result,f,indent=2)
    print(result)


if __name__=="__main__":
    main()
