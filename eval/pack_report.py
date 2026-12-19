"""Join the recorded tests, weight hashes and two paired timing runs."""
import json
from pathlib import Path
from model.pack_full import BASE, WORK
from model.integrity import sha
from pack_check import PATH
from timed_full import FINAL
from confirm_blend import passes


def check(condition,what):
    if not condition:
        raise ValueError("invalid report input: "+what)


def main():
    report={n:json.loads((WORK/(n+".json")).read_text()) for n in
            ("plan","screen","edits","selection","confirm","late-plan","late","client/package",
             "speed1","speed2","playback","timed/package","timed-check","timing1","timing2")}
    package=report["first_export"]=report.pop("client/package")
    final=report["package"]=report.pop("timed/package")
    check(sha(FINAL)==final["sha256"]==report["timed-check"]["final"],"timed file")
    check(sha(PATH)==final["source"]==report["timed-check"]["source"],"timed source")
    check(sha("eval/timed_full.py")==final["code"] and sha("eval/timed_check.py")==report["timed-check"]["code"],"timed scripts")
    check(report["timed-check"]["paired"]==192 and final["outputs"]==package["outputs"],"output parity")
    check(final["defaults"]==package["defaults"] and len(final["outputs"])==11 and
          final["bytes"]==FINAL.stat().st_size and report["timed-check"]["modified_barge_scores"]>0,
          "final interface")
    check(report["timed-check"]["scripted"]==package["scripted"]==report["playback"]["duplex"],
          "scripted replay")
    check(final["results"]["tts"]==report["late"]["stats"]["both"],"timed stress")
    check(all(final["results"]["partner"][k]==report["confirm"]["data"]["both"]["500"][k]
              for k in ("caught","stops")),"timed read")
    report["plan_file"]=(WORK/"plan.json").read_text()
    report["late-plan_file"]=(WORK/"late-plan.json").read_text()
    check(report["late"]["plan"]==sha(WORK/"late-plan.json") and
          report["late"]["weights"]==sha(WORK/"weights.npy") and
          report["late"]["code"]==sha("eval/late_playback.py"),"secondary replay")
    prior=json.loads(Path("docs/full-v093.json").read_text())
    check(sha(BASE)==prior["package"]["sha256"]==report["plan"]["source"]==package["source"],"parent")
    check(sha(PATH)==package["sha256"]==report["playback"]["model"],"build")
    check(sha(WORK/"plan.json")==report["edits"]["plan"],"plan")
    check(sha(WORK/"screen.npz")==report["screen"]["sha256"]==report["edits"]["screen"],"features")
    check(sha(WORK/"edit.npy")==report["edits"]["edit"]==report["selection"]["initial"],"initial weights")
    check(sha(WORK/"weights.npy")==report["selection"]["weights"]==final["weights"],"edits")
    check(sha(BASE)==report["edits"]["source"]==report["selection"]["parent"]==report["screen"]["model"],
          "edit origin")
    check(final["inputs"]==prior["confirm"]["inputs"],"paired sources")
    check(sha(WORK/"rooms.json")==report["selection"]["rooms"],"cases")
    check(sha(WORK/"selection.json")==report["confirm"]["selection"],"selection")
    check(sha(WORK/"confirm.json")==package["confirmation"],"comparison")
    check(passes(report["confirm"]["data"]["parent"],package["actual"]),"observed regression")
    check(package["actual"]==report["confirm"]["data"][package["choice"]],"actual decisions")
    for k in ("speed1","speed2","timing1","timing2"):
        t=report[k]
        check(sha(FINAL if k.startswith("timing") else PATH)==t["hashes"]["full"] and sha(BASE)==t["hashes"]["prior"],"latency graphs")
        check(t["n"]==128 and t["threads"]==4 and t["inputs"]==report["speed1"]["inputs"],"workload")
        check(set(t["results"])=={"full","raw","full_playback","smart","prior"} and
              all(0 < v["p50_ms"] <= v["p95_ms"] and v["worker_p50_ms"]>0
                  for v in t["results"].values()), "latency samples")
        check(t["hashes"]["smart"]==json.loads(Path("docs/full-v092.json").read_text())["fresh-turns"]["graphs"][1],
              "Smart Turn")
    for k,file in (("screen","eval/skill_screen.py"),("edits","training/model/skill_blend.py"),
                   ("selection","training/model/skill_directions.py"),("confirm","eval/confirm_blend.py"),
                   ("first_export","eval/pack_check.py"),("playback","eval/packed_playback.py")):
        check(sha(file)==report[k]["code"],file)
    report["files"]={p:sha(p) for p in ("eval/room_cases.py","eval/pack_report.py","training/model/pack_full.py",
        "training/model/playback_branch.py","python/cuewise/runtime.py","python/cuewise/worker.py","js/voice.mjs",
        "js/cuewise.mjs","js/full-latency.mjs","eval/node_windows.py")}
    report["timing_protocol"]={"speed1":"intermediate, JSON base64","speed2":"intermediate, JSON base64",
                               "timing1":"final, PCM frames","timing2":"final, PCM frames"}
    with Path("docs/full-v094.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
