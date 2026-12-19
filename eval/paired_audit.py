"""Check blind spots of the development scores. No selection, tuning or confirmation."""
import json
import numpy as np
from cuewise.languages import select,shortlist
from model import paired_build as B
from model.integrity import sha

A,L = B.A,B.A.L


def audit():
    lang,_,echo = B.weights()
    batch = L.W.assemble(True,True,("natural","short"))
    record = json.loads(A.OUT.with_suffix(".json").read_text())
    if record["inputs"]!=batch.inputs:
        raise ValueError("changed data")
    d = batch.data.select(batch.data.valid)
    codes = tuple(L.CODES)
    with np.load(A.G.PATH) as f:
        weights = [A.G.S.shipped(),dict(f),lang]
    logits = [L.logits(d,w) for w in weights]
    result = dict(graph=sha(B.MODEL),code=sha(__file__),models=["v097","development","paired"],
                  masks={}, shortlist={},echo={})
    masks = L.W.masks(d)
    for k in sorted(masks):
        m = masks[k]
        r = [(s[m].argmax(1)==d.y[m]) for s in logits]
        result["masks"][k] = dict(n=int(m.sum()),correct=[int(x.sum()) for x in r],
                                 lost=[int((x&~r[-1]).sum()) for x in r[:2]])
    prob = np.exp(logits[-1]-logits[-1].max(1,keepdims=True))
    prob /= prob.sum(1,keepdims=True)
    for title,languages in (("india",["en","hi","ta","te","bn","mr","kn"]),
                            ("europe",["en","es","fr","de","it","pt"])):
        allowed = shortlist(codes,languages)
        section = dict(allowed=allowed)
        for key in ("more-short","common","aug","phone"):
            tally = dict(covered=0,raw=0,restricted=0,excluded=0,excluded_flagged=0)
            for i in np.flatnonzero(masks[key]):
                choice = select(codes,prob[i],allowed)
                label = codes[d.y[i]]
                if label in allowed:
                    tally["covered"]+=1
                    tally["raw"]+=int(choice["unrestricted_language"]==label)
                    tally["restricted"]+=int(choice["language"]==label)
                else:
                    tally["excluded"]+=1
                    tally["excluded_flagged"]+=int(choice["outside_language_list"])
            section[key] = tally
        result["shortlist"][title] = section
    for name in ("live-double","live-pure"):
        g = B.P.P.C.read(name)
        flags = [B.P.P.C.predict(g,p,**cfg)>=.5 for p,cfg in [B.P.P.S.read(),B.D.M.echo(),echo]]
        result["echo"][name] = dict(n=len(g.y),flags=[int(x.sum()) for x in flags])
    print(result["echo"],result["shortlist"],flush=True)
    for k in ("more-short_indic","more-short_europe","common_english","phone_indic"):
        print(k,result["masks"].get(k))
    B.B.publish(B.OUT/"audit.json",json.dumps(result,indent=2).encode())


if __name__=="__main__":
    audit()
