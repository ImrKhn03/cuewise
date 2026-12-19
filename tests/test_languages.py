"""Shortlists constrain one label. They cannot override the other audio heads."""
from pathlib import Path
import numpy as np
import pytest
from cuewise import Cuewise
from cuewise.languages import aliases, select, shortlist

CODES=("eng","hin","tam","mar","fra","deu","ori")
FULL=Path("runs/full-v096/candidate/cuewise-full.onnx")


def test_locale_codes_and_names_are_deduplicated_in_graph_order():
    assert shortlist(CODES, ["HI-in", "ta_IN", "eng", "Hindi", "hi", "Tamil"]) == ("eng","hin","tam")
    assert shortlist(CODES, ("fr-CA", "German", "en-GB", "Odia")) == ("eng","fra","deu","ori")
    assert shortlist(CODES, None) is None
    assert "pan" not in aliases(CODES)


@pytest.mark.parametrize("bad",[[],"hi","",["gu"],["en","hi-"],["en-in-"],["English-FR"],[None],[3],{"hi"}])
def test_invalid_and_unsupported_language_hints_fail(bad):
    with pytest.raises(ValueError):
        shortlist(CODES,bad)


def test_unrestricted_and_conditional_scores_are_distinct():
    scores=np.asarray([.6,.16,.04,.1,.01,.08,.01])
    q=select(CODES,scores,shortlist(CODES,["hi","ta"]))
    assert q["language"]=="hin" and q["unrestricted_language"]=="eng"
    assert q["language_probability"]==pytest.approx(.16)
    assert q["language_probability_in_list"]==pytest.approx(.8)
    assert q["language_list_mass"]==pytest.approx(.2)
    assert q["outside_language_list"] is True
    assert select(CODES,scores,("eng","fra"))["outside_language_list"] is False
    assert select(CODES,scores,None)==dict(language="eng",language_probability=.6)
    assert select(CODES,np.array([1,0,0,0,0,0,0]),("hin",))["language_probability_in_list"] is None


@pytest.mark.skipif(not FULL.exists(),reason="Full audio model unavailable")
def test_default_session_and_prediction_languages_are_isolated():
    m=Cuewise.load(FULL,threads=2,languages=["hi-IN","en"])
    a=m.session(languages=["English"])
    b=m.session(languages=["fr-CA"])
    x=np.sin(np.arange(8000)*.08).astype("f")*.2
    for session in a,b:
        session.push_audio(x)
    english=a.tick()
    french=b.tick()
    forced=m.predict(x,languages=["de"])
    regular=m.predict(x)
    assert (english.language,french.language,forced.language)==("eng","fra","deu")
    assert regular.language in ("eng","hin")
    assert m.language_list==tuple(c for c in m.languages if c in ("eng","hin"))
    for item in french,forced,regular:
        assert item.unrestricted_language==english.unrestricted_language
        for key in [*m.heads,*m.skills,"action","reply_after_ms"]:
            assert getattr(item,key)==getattr(english,key)
    with pytest.raises(ValueError):
        m.predict(x,languages=["ta"])
