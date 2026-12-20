"""Test the exported release margin against the prior policy on a 32 ms clock.

Uses labelled pause origins, not a VAD simulation. A read sees only samples
available when the packet arrives. Never use audio after speech resumes.
"""
from functools import lru_cache
import json
import math

import numpy as np
import onnxruntime as ort
import soundfile as sf

from cuewise import Cuewise, Policy
from cuewise.cue import reply_after_ms
from model import turn_release_build as B, turn_prosody as A, turn_remaining as T
from model.integrity import sha
from model.repeated import Replay

READS = (200,500,800,1200)
EARLY = (200,480,800,1200)
CONTROL = Policy(max_hold_ms=1500, hold_threshold=.5, reply_timeout_ms=1500)
HISTORY = B.DEST / "legacy"


def tick(ms, packet):
    return math.ceil(ms/packet)*packet


def predict(evaluate, policy, pause, thresholds, reads=READS, packet=32):
    """Use the current console's due-before-next-read ordering."""
    due = policy.timeout_ms
    for j, scheduled in enumerate(reads):
        now = tick(scheduled, packet)
        if due <= scheduled or now/1000 >= pause:
            break
        p, q, margins = evaluate(now)
        due = reply_after_ms(dict(end_of_turn=p, will_continue=q),policy)
        if j and thresholds and due > now:
            short, held, final = thresholds
            threshold = final if j == 3 else short if due <= reads[j+1] else held
            if margins[j-1] >= threshold:
                return now
        if due <= now:
            return now
    return tick(due,packet)


def window(row):
    source = next(A.ROOT / row[k] for k in ("ihm_path","ihm_source","audio_path")
                  if row.get(k) and (A.ROOT / row[k]).is_file())
    boundary = round(row["decision_time"]*16000)
    first = max(0,boundary+16*200-128000)
    with sf.SoundFile(source) as f:
        if f.channels != 1 or f.samplerate != 16000 or boundary > len(f):
            raise ValueError("bad source")
        f.seek(first)
        audio = f.read(boundary-first+16*1216,dtype="float32")
    def read(ms):
        stop = boundary-first+ms*16
        return np.pad(audio[:stop], (0,max(0,stop-len(audio))))[-128000:]
    return read


def replay(model, data, rows, thresholds):
    outcomes = []
    count = 0
    for i,row in enumerate(rows):
        read = window(row)
        @lru_cache(None)
        def score(ms):
            nonlocal count
            count += 1
            out = model._run(read(ms),None)
            return (float(out["end_of_turn"][0]), float(out["will_continue"][0]),
                    out[B.OUTPUT][0].tolist())
        outcomes.append([predict(score,model.policy,data.pause[i],rule,times)
                         for times in (READS,EARLY) for rule in (None,thresholds)])
        if (i+1)%250 == 0:
            print(i+1, "/", len(rows), count, "reads",flush=True)
    return np.array(outcomes)


def stats(data, at):
    fired = at/1000 < data.pause
    # Same terminal penalty as the ideal 1500 ms clock, rounded to a packet.
    delay = np.where(fired,at,1504)[data.end]
    return dict(cuts=int((~data.end & fired).sum()), missed=int((data.end & ~fired).sum()),
                ceiling=int((data.end & fired & (at == 1504)).sum()), mean_ms=float(delay.mean()),
                p90_ms=float(np.percentile(delay,90)), by_500=int((delay<=500).sum()),
                by_512=int((delay<=512).sum()))


def run():
    ort.set_default_logger_severity(3)
    graph = json.loads((B.DEST/"build.json").read_text())
    if sha(B.MODEL) != graph["graph"] or B.build().SerializeToString()!=B.MODEL.read_bytes():
        raise ValueError("changed graph")
    model = Cuewise.load(B.MODEL, threads=3, policy=CONTROL)
    HISTORY.mkdir(exist_ok=True)
    rule = json.loads(model._session.get_modelmeta().custom_metadata_map["cuewise.late_turn"])["thresholds"]
    keys = ["parent","release","read_480","release_480"]
    conditions = {k:[] for k in keys}
    results = dict(graph=graph["graph"], rule=rule, policy=vars(model.policy), program=sha(__file__), sets={})
    for name in T.P.FIT:
        rows = T.P.select(A.ROOT/"manifests"/name/"val.jsonl")
        T.prepare("val-"+name,rows)
        d = Replay(np.array([np.inf if r.get("pause_s") is None else r["pause_s"] for r in rows]),
                   np.array([r["end_of_turn"] for r in rows]),None,
                   np.array([name+"/"+r["session"] for r in rows]))
        dest = HISTORY/(name+"-clock.npz")
        tag = dict(graph=graph["graph"], code=sha(__file__), input=sha(A.POOL/f"val-{name}.json"))
        if not dest.exists():
            table = replay(model,d,rows,rule)
            np.savez(dest, values=table)
            dest.with_suffix(".json").write_text(json.dumps(dict(tag,digest=sha(dest))))
        if json.loads(dest.with_suffix(".json").read_text())!=dict(tag,digest=sha(dest)):
            raise ValueError("stale playback")
        with np.load(dest,allow_pickle=False) as cached:
            table = cached["values"]
        results["sets"][name] = {}
        for key, at in zip(keys,table.T,strict=True):
            summary = stats(d,at)
            summary["new_cuts"] = int(np.sum((table[:,0]/1000 >= d.pause) & (at/1000 < d.pause) & ~d.end))
            results["sets"][name][key] = summary
            conditions[key].append((d,at))
            print(name,key,summary,flush=True)
    for key,pairs in conditions.items():
        d = Replay(np.concatenate([x.pause for x,_ in pairs]),np.concatenate([x.end for x,_ in pairs]),
                   None,np.concatenate([x.session for x,_ in pairs]))
        results.setdefault("total",{})[key] = stats(d,np.concatenate([y for _,y in pairs]))
    (HISTORY/"clock.json").write_text(json.dumps(results,indent=2))
    print(results["total"])


if __name__ == "__main__":
    run()
