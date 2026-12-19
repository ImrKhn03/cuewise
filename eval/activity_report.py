"""Verify measurement lineage before building the v0.9.3 scorecard and runtime ZIP."""
import json
from pathlib import Path

from model.integrity import sha
from model.activity import WORK, FINAL
from fold_activity import DEST


def check(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    data={k:json.loads((WORK/(k+".json")).read_text()) for k in (
        "plan","activity","gain","overlap","trial","confirm","vad-check","vad-node-final","node-final","playback")}
    data["package"]=json.loads((DEST.parent/"package.json").read_text())
    data["first_attempts"]={p:json.loads((WORK/(p+".json")).read_text()) for p in
                            ("vad-initial","vad-val","vad-before-padding","node") if (WORK/(p+".json")).exists()}
    data["plan_file"]=(WORK/"plan.json").read_text()
    data["files"]={f:sha(f) for f in (
        "training/model/activity_build.py", "training/model/overlap_cache.py", "training/model/activity_select.py",
        "python/cuewise/vad.py","python/cuewise/runtime.py","python/cuewise/worker.py","js/voice.mjs","js/cuewise.mjs",
        "js/full-latency.mjs","js/vad-replay.mjs","eval/node_windows.py","eval/activity_report.py")}
    for key,script in {
        "activity":"training/model/activity.py","overlap":"training/model/overlap_fit.py",
        "trial":"training/model/activity_full.py","confirm":"eval/overlap_confirm.py",
        "gain":"eval/vad_gain.py","vad-check":"eval/vad_replay.py","playback":"eval/vad_playback.py",
        "package":"eval/fold_activity.py","vad-node-final":"eval/vad_node.py"}.items():
        check(data[key]["code"]==sha(script),f"code changed for {key}")
    check(data["activity"]["plan"]==data["overlap"]["plan"]==sha(WORK/"plan.json"),"changed plan")
    check(data["plan"]["parent"]==data["trial"]["source"]==data["confirm"]["parent"]==sha(FINAL),"changed source")
    check(data["activity"]["weights"]==data["gain"]["activity"]==data["trial"]["vad"]==
          data["overlap"]["activity"]==sha(WORK/"activity.npz"),"activity mismatch")
    check(data["overlap"]["weights"]==data["trial"]["weights"]==sha(WORK/"overlap.npz"),"floor mismatch")
    check(data["trial"]["candidate"]==data["confirm"]["trial"]==data["package"]["source"]==
          data["vad-check"]["model"]==sha(WORK/"trial.onnx"),"changed comparison")
    check(sha(DEST)==data["package"]["sha256"]==data["vad-node-final"]["client"]==
          data["playback"]["model"],"changed output")
    check(data["vad-check"]["runtime"]==sha("python/cuewise/vad.py"),"changed VAD runtime")
    check(data["confirm"]["inputs"]==data["package"]["inputs"],"different onsets")
    for k in ("300","500"):
        check(data["confirm"]["results"][k]["trial"]==data["package"]["results"][k],"fold drift")
    check(data["node-final"]["n"]==128 and data["vad-node-final"]["compared"]==1000,"missing timings")
    with Path("docs/full-v093.json").open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
