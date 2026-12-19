"""Score the entire development device set through the public streaming client."""
import json
from collections import Counter
import numpy as np
import onnxruntime as ort

from cuewise import Cuewise
from live_dev import cases
from model import paired_build as B
from model.integrity import sha


def outcome(take, read, onset, stop):
    if not stop:
        if not take:
            return "quiet"
        return "aligned_miss" if read else "other_miss"
    if not take:
        return "false"
    delay = stop["at_ms"]-onset
    start = stop["onset_ms"]-onset
    return "timely" if -150<=start<=350 and 0<=delay<=1000 else "mistimed"


def run():
    ort.set_default_logger_severity(3)
    checks = json.loads((B.OUT/"numeric.json").read_text())
    if checks["graph"]!=sha(B.MODEL):
        raise ValueError("graph changed")
    model = Cuewise.load(B.MODEL,threads=4)
    c = Counter()
    delays = []
    for ex in cases("device"):
        if ex.target not in ("ack","take") or ex.onset is None:
            raise ValueError("missing truth")
        s = model.live()
        if ex.warm:
            s.prime(ex.mic[:2*ex.warm], ex.ref[:2*ex.warm])
        reads = []
        for x,ref in ex.packets():
            reads.extend(r for r in s.push(x,ref,agent_speaking=True) if "read_ms" in r)
        # Only compare to the annotation after processing every packet.
        onset = ex.onset/16
        stop = next((r for r in reads if r["action"]=="interrupt"),None)
        aligned = any(-150<=r["onset_ms"]-onset<=350 and 0<=r["at_ms"]-onset<=1000 for r in reads)
        kind = outcome(ex.target=="take",aligned,onset,stop)
        c[ex.target]+=1
        c[kind]+=1
        c["reads"]+=len(reads)
        c["no_read"]+=int(not reads)
        if kind=="timely":
            delays.append(stop["at_ms"]-onset)
        if stop is not None:
            c["pre"]+=int(stop["at_ms"]<onset)
            if stop["read_ms"]==500:
                c[kind+"_500"]+=1
        c["cases"]+=1
        if c["cases"]%100==0:
            print(c["cases"],"cases",c["reads"],"reads",flush=True)
    print(c,flush=True)
    fields = ("timely","false","mistimed","pre","timely_500","false_500")
    if c["cases"]!=430 or [c[k] for k in fields]!=checks["counts"]["live"]["device"]["after"]:
        raise ValueError("disagrees with cached first decisions")
    record = dict(graph=sha(B.MODEL),code=sha(__file__),counts=dict(c),
                  timely_delay_ms=np.percentile(delays,[50,95]).tolist())
    B.B.publish(B.OUT/"device.json",json.dumps(record,indent=2).encode())
    print(record)


if __name__=="__main__":
    run()
