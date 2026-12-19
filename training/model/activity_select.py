"""Keep the original interruption path unless the frozen comparison clears both requirements."""
import json
import shutil
import onnx
from .activity_full import WORK, PLAN, TRIAL, FINAL, CLIENT
from .integrity import sha


def main():
    results=json.loads((WORK/"confirm.json").read_text())
    probe=WORK/"probe.onnx"
    if (results["trial"]!=sha(TRIAL) or results["parent"]!=sha(FINAL)
            or sha(FINAL)!=json.loads(PLAN.read_text())["parent"] or CLIENT.exists()):
        raise ValueError("changed joint model")
    winner=TRIAL if results["results"]["500"]["pass"] else probe
    m=onnx.load(winner)
    g=m.graph
    # Both variants must use exactly the same speech activity parameters.
    active=lambda graph:[p for p in graph.initializer if p.name.startswith("speech.") and
                         p.name.split(".")[1][0] in ("b","W") and p.name[-1].isdigit()]
    if active(onnx.load(TRIAL).graph)!=active(g) or len(active(g))!=12:
        raise ValueError("inconsistent activity weights")
    if winner==probe:
        base=onnx.load(FINAL).graph
        if list(g.node[:len(base.node)])!=list(base.node) or list(g.initializer[:len(base.initializer)])!=list(base.initializer):
            raise ValueError("fallback is not a pure extension")
    onnx.checker.check_model(m,full_check=True)
    CLIENT.parent.mkdir(exist_ok=True)
    with CLIENT.open("xb") as out,winner.open("rb") as f:
        shutil.copyfileobj(f,out)
    report=dict(sha256=sha(CLIENT),bytes=CLIENT.stat().st_size,source=sha(FINAL),code=sha(__file__),
                decision=sha(WORK/"confirm.json"),floor_edit=winner==TRIAL,outputs=[v.name for v in g.output],
                vad_parameters=sum(onnx.numpy_helper.to_array(v).size for v in active(g)))
    with (CLIENT.parent/"package.json").open("x") as f:
        json.dump(report,f,indent=2)
    print(report)


if __name__=="__main__":
    main()
