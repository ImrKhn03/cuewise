"""Check both local graphs and publish only their measurements and provenance."""
import json
from pathlib import Path
from model.intent_copy import plan, sha, WORK, PARENT
from model.intent_build import TRIAL
from model.intent_conservative import CAUTIOUS


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def main():
    plan()
    def digest(key):
        return sha(WORK/(key+".json"))
    keys=("plan","screen","clean","selection","trial","replay","scripts","followup-plan",
          "conservative","followup","conservative-scripts","control1","control2","timing1","timing2","pair0","pair1")
    r={k:json.loads((WORK/(k+".json")).read_text()) for k in keys}
    prior=json.loads(Path("docs/full-v094.json").read_text())
    check(sha(PARENT)==prior["package"]["sha256"]==r["plan"]["parent"]==r["trial"]["parent"]
          ==r["conservative"]["parent"],"different Full parent")
    check(r["plan"]["sha256"]==r["screen"]["donor"] and r["screen"]["parity"]["max_error"]<1e-5,
          "donor parity")
    check(r["trial"]["outputs"]==prior["package"]["outputs"],"output contract")
    check(r["trial"]["bytes"]==TRIAL.stat().st_size,"size")
    for k,script in (("screen","eval/intent_screen.py"),("clean","eval/intent_clean.py"),
                     ("selection","training/model/intent_select.py"),("trial","training/model/intent_build.py"),
                     ("replay","eval/intent_replay.py"),("scripts","eval/intent_scripts.py"),
                     ("conservative","training/model/intent_conservative.py"),("followup","eval/intent_followup.py"),
                     ("conservative-scripts","eval/intent_scripts.py")):
        check(r[k]["code"]==sha(script),script)
    check(sha("training/model/intent_copy.py")==r["screen"]["copy"] and
          sha("python/cuewise/_intent.py")==r["clean"]["filter"] and
          sha("python/cuewise/runtime.py")==r["replay"]["runtime"],"changed runtime")
    for k,link,source in (("screen","plan","plan"),("clean","screen","screen"),
           ("selection","clean","clean"),("selection","screen","screen"),("trial","selection","selection"),
           ("replay","trial","trial"),("conservative","plan","followup-plan"),("followup","selection","conservative")):
        check(r[k][link]==digest(source),"broken link "+k)
    check(r["screen"]["cache"]==sha(WORK/"intent.npz"),"screen features")
    for name,v in r["clean"]["files"].items():
        check(v==sha(WORK/(name+".npz")),"feature change "+name)
    check(sha(TRIAL)==r["trial"]["model"]==r["scripts"]["model"]==r["replay"]["model"],"first export")
    check(sha(CAUTIOUS)==r["conservative"]["model"]==r["followup"]["model"]==
          r["conservative-scripts"]["model"],"second export")
    for label in ("partner","tts","shift","room"):
        a,b=r["replay"][label],r["followup"][label]
        check(b["n"]==a["positive"]+a["negative"] and a["echo_flags"]==b["echo_flags"],"different trials")
        check(a["parent"]["stops"]+a["new_stops"]-a["avoided_stops"]==a["candidate"]["stops"] and
              a["parent"]["caught"]+a["gained"]-a["lost"]==a["candidate"]["caught"],"paired score mismatch")
    for name in ("control1","control2","timing1","timing2"):
        t=r[name]
        timed=name.startswith("timing")
        check(t["inputs"]==prior["timing1"]["inputs"] and t["n"]==128 and t["threads"]==4,
              "different timing data")
        check(t["hashes"]["smart"]==prior["timing1"]["hashes"]["smart"] and
              t["hashes"]["full"]==sha(TRIAL if timed else PARENT) and
              t["hashes"]["prior"]==(sha(PARENT) if timed else prior["timing1"]["hashes"]["prior"]),
              "timing hashes")
        if timed:
            check(all(t["results"][k]["p50_ms"]>0 for k in ("raw","full","full_playback","timed","prior_timed")),
                  "missing playback timing")
    for i in (0,1):
        t=r["pair"+str(i)]
        check(t["inputs"]==r["timing1"]["inputs"] and t["n"]==128 and t["threads"]==4 and t["reverse"]==i
              and t["hashes"]["smart"]==r["timing1"]["hashes"]["smart"] and t["hashes"]["full"]==sha(TRIAL),
              "paired worker comparison")
    r["files"]={p:sha(p) for p in ("eval/intent_report.py","js/voice.mjs","js/cuewise.mjs","js/full-latency.mjs",
                                  "js/intent-pair.mjs","js/intent.test.mjs",
                                  "python/cuewise/worker.py","training/model/tests/test_intent_copy.py","NOTICE")}
    r["decisions"]={}
    for side in ("candidate","conservative"):
        ok=True
        for name in ("partner","tts","shift","room"):
            a=r["replay"][name]
            b=a["candidate"] if side=="candidate" else r["followup"][name]
            ok &= b["stops"]<=a["parent"]["stops"] and (name=="room" or b["caught"]>a["parent"]["caught"])
        r["decisions"][side]={"passed_replay":ok,"default":False}
    r["plan_files"]={key:(WORK/(key+".json")).read_text() for key in ("plan","followup-plan")}
    with Path("docs/full-v095.json").open("x") as f:
        json.dump(r,f,indent=2,allow_nan=False)
        f.write("\n")
    print(r["decisions"])


if __name__=="__main__":
    main()
