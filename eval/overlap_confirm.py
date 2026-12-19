"""One frozen comparison on 43 previously used turn-validation calls. One read per onset per horizon."""
import json
import numpy as np
import onnx
import onnxruntime as ort
from cuewise import runtime
from model.activity_full import TRIAL, WORK, FINAL, PLAN
from model.overlap_cache import eligible
from model.full_records import ROOT, sample, records, guard
from model.full_skills import clips
from model.integrity import sha, dataset_key
from model.duplex_fit import floor_report


def compare(y,a,b,s):
    y,a,b,s=map(np.asarray,(y,a,b,s))
    report=dict(parent=floor_report(y,a),trial=floor_report(y,b))
    sessions,i=np.unique(s,return_inverse=True)
    rng=np.random.default_rng(101)
    weights=rng.multinomial(len(sessions),np.full(len(sessions),1/len(sessions)),4000)
    for name,mask in (("caught",y),("stops",~y)):
        diff=(b.astype(int)-a)*mask
        change=np.bincount(i,weights=diff)
        total=weights@np.bincount(i,weights=mask)
        delta=(weights@change)[total>0]/total[total>0]
        report[name]=dict(net=int(diff.sum()),gained=int((diff>0).sum()),lost=int((diff<0).sum()),
                          pp_95=np.percentile(100*delta,[2.5,97.5]).round(3).tolist())
    report["pass"]=report["caught"]["net"]>0 and report["stops"]["net"]<=0
    return report


def main():
    dest=WORK/"confirm.json"
    info=json.loads((WORK/"trial.json").read_text())
    if (dest.exists() or sha(TRIAL)!=info["candidate"] or sha(FINAL)!=info["source"]
            or sha(FINAL)!=json.loads(PLAN.read_text())["parent"]):
        raise ValueError("unverified graph or output")
    pool=eligible(records("otospeech_280h"))
    guard(pool)
    sessions={r["session"] for r in pool}
    if len(sessions)!=43 or len(pool)!=1505 or any(r["split"]!="val" for r in pool):
        raise ValueError("check validation pool")
    rows=sample(pool,len(pool))
    # Expose unchanged parent logits in the same inference. The two graphs share the echo branch.
    m=onnx.load(TRIAL)
    m.graph.output.append(onnx.helper.make_tensor_value_info("duplex.floor_logits",onnx.TensorProto.FLOAT,["batch",3]))
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=4
    model=ort.InferenceSession(m.SerializeToString(),opt,providers=["CPUExecutionProvider"])
    prior=runtime.Cuewise.load(FINAL,threads=2)
    results={300:[],500:[]}
    for i,(mic,ref,y) in enumerate(clips("floor_dense_mixed",rows)):
        for ms in (500,300):
            # Both decisions use the same echo and levels. Truncate 200 ms for the early read.
            end=len(mic)-(500-ms)*16
            x,r=mic[:end],ref[:end]
            barge,echo,z=model.run(["barge_in","echo","duplex.floor_logits"],
                            {"input_features":runtime.features(x),"agent_features":runtime.features(r)})
            old=np.exp(z[0]-z.max())
            p=float(old[1]/old.sum())
            allowed=not np.any(r) or echo.item()<.5
            if i<8:
                base=prior.predict(x,agent_audio=r,agent_speaking=True)
                if abs(base.barge_in-p)>1e-5 or abs(base.echo-echo.item())>1e-5:
                    raise ValueError("previous graph mismatch")
            results[ms].append((bool(y),allowed and p>=.5,allowed and barge.item()>=.5,rows[i]["session"]))
        if (i+1)%250==0:
            print(i+1,flush=True)
    report=dict(code=sha(__file__),trial=sha(TRIAL),parent=sha(FINAL),inputs=dataset_key(rows,ROOT,paired=True),
                calls=len(sessions),onsets=len(rows),results={str(k):compare(*zip(*v)) for k,v in results.items()})
    with dest.open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print(report)


if __name__=="__main__":
    main()
