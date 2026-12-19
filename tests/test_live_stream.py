"""The packet timeline is defined by PCM samples, independently of host chunking."""
from pathlib import Path
import numpy as np
import pytest

from cuewise import Cue, Cuewise, Word, DraftTracker, RedactionStream, word_masks, suggested_settings
from cuewise import live, _streaming as clock
from cuewise.runtime import to_float, resample, WINDOW
from cuewise.worker import _Streams

FULL=Path("runs/full-v097/candidate/cuewise-full.onnx")


class Detector:
    def reset(self):
        pass

    def push(self,x,ref):
        return {"microphone_probability":float(any(x)),"playback_match":False}


class Engine:
    hears_agent=True
    skills=("voice_activity",)
    heads=("barge_in",)
    languages=("eng","hin","tam")
    _room_weights={}

    def __init__(self,stop=False):
        self.reads=[]
        self.stop=stop

    def _profile(self,profile):
        if profile not in ("general","indic"):
            raise ValueError("unknown profile")
        return profile

    def vad(self,room_guard=False):
        return Detector()

    def predict(self,x,**options):
        self.reads.append((x,options))
        return Cue(action="interrupt" if self.stop else "ignore")

    def _predict_live(self,x,y,delay,history,languages,turn_profile):
        return self.predict(x,agent_audio=y,overlap_ms=delay,history=history,languages=languages,turn_profile=turn_profile)

    def voice_activity(self,x):
        return float(any(x[-1024:]))

    def live(self,**kwargs):
        return live.LiveStream(self,**kwargs)


def packets(s,mic,ref,widths=(512,)):
    i=pos=0
    out=[]
    while pos<len(mic):
        n=2*widths[i%len(widths)]
        out.extend(s.push(mic[pos:pos+n],ref[pos:pos+n],agent_speaking=True))
        pos+=n
        i+=1
    return out


@pytest.mark.parametrize("widths",[(512,),(1,1024,127,320,801),(320,),(1024,)])
def test_no_sample_after_deadline_can_reach_a_read(widths):
    m=Engine()
    s=m.live(detector="legacy",languages=["hi","ta"],turn_profile="indic")
    prior=np.arange(WINDOW,dtype="<i2").tobytes()
    s.prime(prior)
    mic=np.arange(1,16001,dtype="<i2").tobytes()
    ref=np.arange(-16000,0,dtype="<i2").tobytes()
    events=packets(s,mic,ref,widths)
    reads=[r for r in events if "cue" in r]
    assert [r["at_ms"] for r in reads]==[512,800]
    assert [r["audio_end_ms"] for r in reads]==[500,800]
    for (x,options),ms in zip(m.reads,[500,800],strict=True):
        n=ms*32
        assert x==prior[n:]+mic[:n] and options["agent_audio"]==bytes(2*WINDOW-n)+ref[:n]
        assert options["turn_profile"]=="indic" and options["languages"]==("hin","tam")
    assert [e["event"] for e in events if e["event"]]==["speech_start"]


def test_no_crossing_packet_in_adaptive_history(monkeypatch):
    class Room:
        def reset(self):
            self.frame=0
        def observe(self,x,y):
            self.frame+=1
            return np.full(clock.WIDTH,self.frame,"f")
    monkeypatch.setattr(live,"Room",Room)
    monkeypatch.setattr(live,"score",lambda v,w:1.)
    m=Engine()
    s=m.live()
    x=b"\1\0"*16000
    packets(s,x,x)
    early,late=[options["history"] for _,options in m.reads]
    assert early.shape==(32,34)
    np.testing.assert_array_equal(early[-15:,1],np.arange(1,16))
    assert not early[:-15].any()
    np.testing.assert_array_equal(late[-25:,1],np.arange(1,26))
    assert not late[:-25].any()


def test_interrupt_cancels_pending_reads_and_rearms_only_after_playback_stops():
    m=Engine(stop=True)
    s=m.live(detector="legacy")
    x=(b"\1\0"*16384+bytes(8192))*2
    assert sum(e["action"]=="interrupt" for e in packets(s,x,x))==1
    assert len(m.reads)==1
    s.push(bytes(642))
    events=packets(s,x,x)
    assert sum(e["action"]=="interrupt" for e in events)==1
    assert events[0]["at_ms"]==(len(x)//2+321+512)/16
    s.reset()
    assert packets(s,x[:1024],x[:1024])[0]["at_ms"]==32


def test_short_last_packets_and_transitions_do_not_join_unrelated_frames():
    m=Engine()
    s=m.live(detector="legacy")
    x=b"\1\0"*1024
    assert s.push(x[:640])==[]
    assert s.push(x[:640],x[:640],agent_speaking=True)==[]
    assert s.push(x[:384],x[:384],agent_speaking=True)[0]["at_ms"]==52
    for _ in range(10):
        s.push(x[:1024],x[:1024],agent_speaking=True)
    for _ in range(10):
        s.push(bytes(2048))
    assert not m.reads


def test_clock_new_onsets_cannot_reorder_the_800ms_read():
    c=clock.Clock()
    due=[]
    for i in range(36):
        _,d=c.advance(1. if i in (0,1,10,11) else 0.,1.,active=True)
        if d:
            due.append(d)
    assert due==[(8000,0,500),(12800,0,800),(13120,5120,500),(17920,5120,800)]


def test_invalid_packet_never_advances_time_or_discards_pending_samples():
    s=Engine().live(detector="legacy")
    assert not s.push(bytes(100))
    for x,y,active in [(bytes(10),None,True),(b"1",None,False),(b"",b"",False),
                       (bytes(2050),None,False),(bytes(2),bytes(4),True),(bytes(2),bytes(2),1)]:
        with pytest.raises(ValueError):
            s.push(x,y,agent_speaking=active)
    assert s.push(bytes(924))[0]["at_ms"]==32
    with pytest.raises(ValueError):
        s.prime(b"\0\0")
    for reads in [(), (0,), (800,500), (500,500), (799,)]:
        with pytest.raises(ValueError):
            Engine().live(reads=reads)


def test_stream_worker_call_state_and_sequence_are_isolated():
    streams=_Streams(Engine())
    req=dict(stream_id=1,stream_op="push",sequence=0,detector="legacy",turn_profile="indic",languages=["hi"])
    assert streams.process(req,bytes(512),None)==dict(events=[])
    assert streams.process(dict(req,stream_id=2),bytes(1024),None)["events"][0]["at_ms"]==32
    with pytest.raises(ValueError,match="sequence"):
        streams.process(req,bytes(100),None)
    assert streams.sessions[1][0].turn_profile=="indic"
    assert streams.process(dict(req,sequence=1),bytes(512),None)["events"][0]["at_ms"]==32
    assert streams.process(dict(req,stream_op="close"),b"",None)==dict(closed=True)
    assert set(streams.sessions)=={2}


def test_host_features_accept_multilingual_tokens_without_speaking_a_draft():
    tracker=DraftTracker()
    hint=Cue(action="wait",will_continue=.1,sentence_complete=.94)
    assert tracker.update("कल दो",hint)=="wait"
    assert tracker.update("कल   दो",hint)=="start"
    assert tracker.update("कल तीन",hint)=="cancel"
    assert tracker.update("कल तीन",hint)=="start"
    assert tracker.update("कल तीन",Cue(action="end_turn"),final=True)=="use"
    words=[Word("नमस्ते",0,.1),Word("१२",.1,.2),Word("என்",.2,.3),Word("Élodie",.3,.4)]
    masks=word_masks(words,sensitive=[3],bleep=["என்"],padding_ms=0)
    rec=RedactionStream()
    rec.push(np.full(6400,256,"<i2").tobytes())
    out=np.frombuffer(rec.release(.15,masks)+rec.release(.4,[]),"<i2")
    assert (out[:1600]==256).all() and not out[1600:3200].any() and not out[4800:].any()
    assert out[3200:4800].max()>3000
    assert suggested_settings(words,"digits").stt_end_of_turn_ms==700


@pytest.mark.parametrize("x",[np.array([[0.]]),np.array([np.inf]),np.array([np.nan]),np.array(["silence"])])
def test_reject_invalid_waveform(x):
    with pytest.raises(ValueError):
        to_float(x)
    with pytest.raises(ValueError):
        resample(np.zeros(1,"f"),0)


@pytest.mark.skipif(not FULL.exists(),reason="experimental graph not in the source distribution")
def test_real_model_profiles_shortlists_and_muted_leading_audio():
    m=Cuewise.load(FULL,threads=2,languages=["ta-IN","en"])
    assert len(m.languages)==48 and m.turn_profiles==("general","indic")
    x=np.zeros(WINDOW,"f")
    x[-16000:]=np.sin(np.arange(16000)*.081)*.15
    z=m.predict(x)
    y=m.predict(x[-16000:])
    adapted=m.session(turn_profile="indic",languages=["hi"])
    adapted.push_audio(x)
    q=adapted.tick()
    assert z.language in ("eng","tam") and q.language=="hin"
    assert q.end_of_turn==m.predict(x,turn_profile="indic").end_of_turn
    for k in [*m.skills,*m.heads]:
        # The graph cannot distinguish padding from a caller muted for seven seconds.
        assert getattr(z,k)==getattr(y,k)
        if k!="end_of_turn":
            assert getattr(q,k)==getattr(z,k)
    with pytest.raises(ValueError):
        m.live(turn_profile="mixed")
    with pytest.raises(ValueError):
        m.predict(x,silence_ms=float("inf"))
