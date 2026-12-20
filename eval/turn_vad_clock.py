"""Caller-only continuous playback on development tracks with adaptive live VAD.

The detector never sees labels. Replay all detected pauses and compare policies
on the same audio. Score one-to-one matched endpoint times and report missing
endpoints and unmatched replies separately. No training, devices or cloud.
"""
from collections import defaultdict
from functools import lru_cache
import json
import numpy as np
import onnxruntime as ort
import soundfile as sf

from cuewise import Cuewise
from turn_packets import A, B, T, READS, EARLY, CONTROL, HISTORY, predict, sha

OUT = HISTORY / "adaptive"
KEYS = ("parent","release","read_480","release_480")


def detect(engine, pcm):
    stream = engine.live(detector="adaptive")
    pending = None
    for at in range(0, len(pcm)-511, 512):
        row, = stream.push(pcm[at:at+512].tobytes())
        if row["event"] == "speech_start" and pending is not None:
            yield pending, int(row["at_ms"])
            pending = None
        elif row["event"] == "speech_end":
            pending = int(row["at_ms"] - row["silence_ms"])
    if pending is not None:
        yield pending, (len(pcm)//512)*32+1


def replay(engine, pcm, pauses, limits):
    events = []
    for end, until in pauses:
        if until-end <= 224:
            continue
        @lru_cache(None)
        def at(ms):
            pos = (end+ms)*16
            if pos > len(pcm) or end+ms >= until:
                raise ValueError("read after detected resumption")
            x = pcm[max(0,pos-128000):pos].astype(np.float32)/32768.
            out = engine._run(x,None)
            return float(out["end_of_turn"][0]),float(out["will_continue"][0]),out[B.OUTPUT][0].tolist()
        times = [predict(at,engine.policy,(until-end)/1000,r,t)
                 for t in (READS, EARLY) for r in (None,limits)]
        events.append((end, [end+a if end+a < until else None for a in times]))
    return events


def match(times, ends):
    # Minimise absolute alignment error first. Each label and detection may be
    # used once. Fix a symmetric 250 ms tolerance for all policies.
    pairs = sorted((abs(t-e), i, j) for i,t in enumerate(times)
                   for j,e in enumerate(ends) if abs(t-e) <= 250)
    assigned, used = {}, set()
    for _,i,j in pairs:
        if i not in assigned and j not in used:
            assigned[i] = j
            used.add(j)
    return assigned


def evaluate(rows, events, keys=KEYS):
    times = [r["decision_time"]*1000 for r in rows]
    which = match(times,[t for t,_ in events])
    used = set(which.values())
    stats = dict(labels=len(rows), matched=len(which), decisions=len(events),
                 ends=sum(r["end_of_turn"] for r in rows))
    for k,key in enumerate(keys):
        count = dict(cuts=0,missed=0,early=0,by_500=0,unmatched_replies=0,ceiling=0)
        waits = []
        for i,row in enumerate(rows):
            pause = row.get("pause_s")
            limit = np.inf if pause is None else pause*1000
            marked = events[which[i]] if i in which else None
            when = marked[1][k] if marked else None
            ms = when-times[i] if when is not None else np.inf
            if not row["end_of_turn"]:
                count["cuts"] += int(ms < limit)
            elif ms < 0:
                count["early"] += 1
            elif ms >= limit:
                count["missed"] += 1
            else:
                waits.append(ms)
                count["by_500"] += int(ms<=500)
                count["ceiling"] += int(when-marked[0] == 1504)
        count["unmatched_replies"] = sum(v[k] is not None for j,(_,v) in enumerate(events) if j not in used)
        count["valid"] = len(waits)
        count["wait_sum_ms"] = sum(waits)
        stats[key] = count
    return stats


def main():
    meta = json.loads((HISTORY/"clock.json").read_text())
    engine = Cuewise.load(B.MODEL, threads=3, policy=CONTROL)
    if meta["graph"] != sha(B.MODEL) or meta["policy"] != vars(engine.policy) or meta["program"] != sha(predict.__code__.co_filename):
        raise ValueError("changed inputs")
    ort.set_default_logger_severity(3)
    OUT.mkdir(exist_ok=True)
    report = dict(code=sha(__file__), graph=meta["graph"], policy=meta["rule"], sets={})
    for name in T.P.FIT:
        rows = T.P.select(A.ROOT/"manifests"/name/"val.jsonl")
        T.prepare("val-"+name,rows)
        tracks = defaultdict(list)
        for r in rows:
            src = next(A.ROOT/r[k] for k in ("ihm_path","ihm_source","audio_path")
                       if r.get(k) and (A.ROOT/r[k]).is_file())
            tracks[src].append(r)
        result = {}
        for number,(path,group) in enumerate(tracks.items()):
            dest = OUT / f"{name}-{number:02}.json"
            tag = dict(code=report["code"], graph=meta["graph"], pcm=sha(path), clock=sha(HISTORY/"clock.json"))
            if not dest.exists():
                pcm, rate = sf.read(path,dtype="int16")
                if rate != 16000 or pcm.ndim != 1:
                    raise ValueError("check track")
                events = replay(engine,pcm,detect(engine,pcm),meta["rule"])
                dest.write_text(json.dumps(dict(tag=tag,events=events)))
            saved = json.loads(dest.read_text())
            if saved["tag"] != tag:
                raise ValueError("stale replay")
            part = evaluate(group,saved["events"])
            for field,x in part.items():
                if isinstance(x,dict):
                    groupstats = result.setdefault(field,defaultdict(int))
                    for k,v in x.items():
                        groupstats[k] += v
                else:
                    result[field] = result.get(field,0)+x
            print(name,number+1,"/",len(tracks),"labels",result["labels"],flush=True)
        report["sets"][name] = result
        print(name,result,flush=True)
    (OUT/"result.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
