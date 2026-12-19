"""Controlled gain changes on multilingual FLEURS training utterances, never release audio."""
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json

import numpy as np
import soundfile as sf

from model.integrity import sha
from regional_sources import CODES,verify
from wide_fleurs import PIN
from wide_sources import DATA,PLAN,WORK

ROOT = WORK/"foreground"
SOURCE = DATA/"fleurs-train"
INDEX = SOURCE.with_suffix(".json")
GROUPS = {"fit":(0,16),"select":(32,4),"check":(48,4),"stress":(64,4)}
PACKET = 512
PREFIX, GAP, ACTIVE, END = 48,35,44,16
SECOND = PREFIX+GAP
LENGTH = SECOND+ACTIVE+END
KINDS = ("near","soft","short","far","room","fan","knock","quiet")
SPEECH = KINDS[:3]


@dataclass
class Trial:
    lang: str
    number: int
    kind: str
    level: float
    relative: float
    pcm: np.ndarray


def index():
    menu = json.loads(INDEX.read_text())
    if menu["part"]!="train" or menu["plan"]!=sha(PLAN) or tuple(menu["source"])!=PIN:
        raise ValueError("unexpected FLEURS partition")
    rows = defaultdict(list)
    for r in menu["entries"]:
        rows[r["lang"]].append(r)
    if set(rows)!=set(CODES) or {len(v) for v in rows.values()}!={256}:
        raise ValueError("incomplete training set")
    if len(set(r["pcm"] for r in menu["entries"]))!=len(menu["entries"]):
        raise ValueError("duplicate speech")
    for group in rows.values():
        group.sort(key=lambda r:r["pcm"])
    return rows


def audio(row):
    verify(SOURCE,row)
    x,hz = sf.read(SOURCE/row["file"], dtype="float32")
    if hz!=16000 or x.shape!=(row["samples"],) or not np.isfinite(x).all():
        raise ValueError("bad speech track")
    return x


def rms(x):
    return float(np.sqrt(np.mean(x*x)+1.e-15))


def norm(x,level):
    return (x*(10.**(level/20)/rms(x))).astype("f")


def speech(x,n,rng):
    # Trim to an active word, then use only consecutive samples.
    levels = np.sqrt((x[:len(x)//PACKET*PACKET].reshape(-1,PACKET)**2).mean(1))
    choices = np.flatnonzero(levels[:len(levels)-n+1]>.55*np.max(levels[:len(levels)-n+1]))
    at = int(rng.choice(choices))*PACKET
    return x[at:at+n*PACKET]


def room(x,rng):
    # A low-pass, a reflection tail and attenuation vary independently.
    size = 1 << (len(x)+4095).bit_length()
    h = rng.normal(size=4096)*np.exp(-np.arange(4096)/rng.uniform(450,1800))
    h /= np.linalg.norm(h)
    h[0] += rng.uniform(.12,.65)
    roll = 1./(1+(np.fft.rfftfreq(size,1/16000)/rng.uniform(1400,4300))**4)
    return np.fft.irfft(np.fft.rfft(x,size)*np.fft.rfft(h,size)*roll,size)[:len(x)]


def variants(lang,num,source,other,rng,stress=False):
    length = PACKET*LENGTH
    # The conversation supplies its own level reference, including a
    # naturally softer combination of talker and microphone every fourth row.
    center = (-22.,-27.,-32.,-37.)[num%4]+rng.uniform(-1.5,1.5)
    if stress:
        center -= 4
    initial = norm(speech(source[:len(source)//2],PREFIX,rng),center)
    ambient = norm(rng.normal(size=length),rng.uniform(-72,-60) if not stress else rng.uniform(-57,-49))
    base = ambient.copy()
    base[:len(initial)] += initial
    fragment = speech(source[len(source)//2:],ACTIVE,rng)
    rival = speech(other,ACTIVE,rng)
    for kind in KINDS:
        if kind=="near":
            x,rel = fragment,rng.uniform(-4,3)
        elif kind=="soft":
            x,rel = fragment,rng.uniform(-16,-10)
        elif kind=="short":
            x,rel = speech(source[len(source)//2:],rng.integers(6,11),rng),rng.uniform(-10,-3)
        elif kind=="far":
            x,rel = rival,rng.uniform(-34,-25)
        elif kind=="room":
            x,rel = room(rival,rng),rng.uniform(-27,-18)
        elif kind=="fan":
            x = np.fft.irfft(np.fft.rfft(rng.normal(size=ACTIVE*PACKET))/
                             (1+(np.fft.rfftfreq(ACTIVE*PACKET,1/16000)/rng.uniform(450,2000))**2))
            rel = rng.uniform(-20,-10)
        elif kind=="knock":
            n = rng.integers(3,8)*PACKET
            x = rng.normal(size=n)*np.exp(-np.arange(n)/rng.uniform(80,500))
            rel = rng.uniform(-9,2)
        else:
            x,rel = np.zeros(ACTIVE*PACKET),-80.
        raw = base.copy()
        raw[SECOND*PACKET:SECOND*PACKET+len(x)] += norm(x,center+rel)
        y = np.clip(np.rint(raw*32768),-32768,32767).astype("<i2").reshape(LENGTH,PACKET)
        yield Trial(lang,num,kind,center,rel,y)


def batches(part):
    start,n = GROUPS[part]
    for lang,rows in sorted(index().items()):
        batch = []
        for num in range(n):
            anchor,rival = rows[2*(start+num):2*(start+num)+2]
            seed = int(hashlib.sha256(("room-19-"+anchor["pcm"]).encode()).hexdigest()[:12],16)
            batch.extend(variants(lang,num,audio(anchor),audio(rival),np.random.default_rng(seed),part=="stress"))
        yield lang,batch
