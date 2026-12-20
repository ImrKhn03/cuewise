"""Re-score the adaptive mic clock from the fixed Full activation recordings.

No labels enter the forward pass. Each output is a vector at a single read.
Labels and nearest-pause matches are used only for scoring.
"""
from dataclasses import dataclass
import json
import numpy as np

import turn_finish_reads as R
import turn_vad_clock as V
from model import turn_pool as P
from model.integrity import dataset_key, sha
from model.repeated import logit

TIMES = (224,480,800,1216)
REPORT = R.OUT/"adaptive.json"


@dataclass
class Calls:
    x: np.ndarray
    finish: np.ndarray
    until: np.ndarray
    offset: np.ndarray
    limit: np.ndarray
    label: np.ndarray
    calls: np.ndarray


def load(name):
    source = json.loads(REPORT.read_text())
    if source["graph"] != sha(R.B.SOURCE) or source["reader"] != sha(R.__file__):
        raise ValueError("expected original room-filter activations")
    tracks = R.tracks(name)
    if source["labels"][name] != dataset_key([r for group in tracks.values() for r in group], R.A.ROOT):
        raise ValueError("changed labels")
    parts = []
    for i,(path,rows) in enumerate(tracks.items()):
        events, values = R.read(name, i, path)
        origins = [r["decision_time"]*1000 for r in rows]
        matches = V.match(origins, events[:,0])
        # Retain every detection. Add missing labels as rows without observations.
        absent = len(rows)-len(matches)
        size = len(events)+absent
        labels = np.full(size, -1)
        offset = np.zeros(size)
        limit = np.full(size, np.inf)
        idx = iter(range(len(events),size))
        for j,r in enumerate(rows):
            k = matches[j] if j in matches else next(idx)
            labels[k] = int(r["end_of_turn"])
            if k < len(events):
                offset[k] = events[k,0]-origins[j]
            if r.get("pause_s") is not None:
                limit[k] = r["pause_s"]*1000
        ordered = values[:,[R.TICKS.index(t) for t in TIMES]]
        state = np.pad(ordered, ((0,absent),(0,0),(0,0)), constant_values=np.nan)
        until = np.pad(events[:,1]-events[:,0], (0,absent))
        call, = set(r["session"] for r in rows)
        parts.append((state[:,:,2:],state[:,:,0],until,offset,limit,labels,np.full(size,name+"/"+call)))
    return Calls(*(np.concatenate(v) for v in zip(*parts)))


def metrics(d, at):
    """A deadline fires only while a detected pause is still open."""
    t = np.where(at < d.until, at+d.offset, np.inf)
    end = d.label==1
    valid = end & (t>=0) & (t<d.limit)
    delay = np.where(valid,t,1504)[end]
    return dict(cuts=int(((d.label==0)&(t<d.limit)).sum()),
                missed=int((end & (t>=d.limit)).sum()), early=int((end & (t<0)).sum()),
                unmatched_replies=int(((d.label<0)&(at<d.until)).sum()),
                valid=int(valid.sum()), by_500=int((delay<=500).sum()),
                first=int((valid & (at==224)).sum()), ceiling=int((valid & (at==1504)).sum()),
                mean_ms=round(float(delay.mean()),2), p90_ms=round(float(np.percentile(delay,90)),2),
                valid_mean_ms=round(float(t[valid].mean()),2))


def current(d):
    # At 480 and 800 ms the packet and read coincide. The last read at 1216
    # is requested at 1200 so it may override a 1201-1216 deadline.
    due = np.full(len(d.finish),1500.)
    for j,ms in enumerate(TIMES):
        seen = d.finish[:,j].astype(float)
        new = np.ceil((logit(.81) - logit(seen))*1000/3)
        due = np.where(np.isfinite(seen) & (due > (200,480,800,1200)[j]), np.clip(new,ms,1500), due)
    return np.ceil(due/32).astype(int)*32


def checked():
    control = json.loads(REPORT.read_text())
    calls = {n:load(n) for n in P.FIT}
    for n,d in calls.items():
        actual = metrics(d,current(d))
        for k,v in control["sets"][n]["read_480"].items():
            if actual[k] != v:
                raise ValueError((n,k,v,actual[k]))
    return calls


def combine(calls):
    return Calls(*(np.concatenate([getattr(d,k) for d in calls.values()]) for k in Calls.__annotations__))


if __name__ == "__main__":
    calls = checked()
    for n,d in {**calls,"pooled":combine(calls)}.items():
        print(n, metrics(d,current(d)))

