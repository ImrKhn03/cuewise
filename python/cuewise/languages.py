"""Language hints for a fixed multilingual probability vector."""
from __future__ import annotations
import re
import numpy as np

# A code is enabled only if the loaded graph declares that output.
_KNOWN = """
ara ar arabic
ben bn bengali bangla
dan da danish
deu de german ger
eng en english
fin fi finnish
fra fr french fre
hin hi hindi
ind id indonesian
ita it italian
jpn ja japanese
kor ko korean
mar mr marathi
nld nl dutch dut
nor no norwegian nb nob
pol pl polish
por pt portuguese
rus ru russian
spa es spanish
tur tr turkish
ukr uk ukrainian
vie vi vietnamese
zho zh chinese cmn mandarin chi
asm as assamese
guj gu gujarati
kan kn kannada
mal ml malayalam
nep ne nepali npi
ori or odia oriya ory
pan pa punjabi panjabi
snd sd sindhi
tam ta tamil
tel te telugu
urd ur urdu
swe sv swedish
ces cs czech cze
ell el greek gre
hun hu hungarian
ron ro romanian rum
bul bg bulgarian
cat ca catalan
slk sk slovak slo
hrv hr croatian
srp sr serbian
slv sl slovenian slovene
lit lt lithuanian
lav lv latvian
est et estonian
"""


def aliases(codes):
    result = {}
    for line in _KNOWN.strip().splitlines():
        code, *names = line.split()
        if code in codes:
            result.update(dict.fromkeys(names, code))
    result.update({code.lower(): code for code in codes})
    return result


def shortlist(codes, languages):
    """Normalize ISO codes, common English names and locale tags into model order."""
    if languages is None:
        return None
    if not codes:
        raise ValueError("this model has no language output")
    if not isinstance(languages, (list, tuple)) or not languages:
        raise ValueError("languages must be a nonempty list")
    lookup = aliases(codes)
    selected = set()
    for item in languages:
        tag = item.strip().lower().replace("_", "-") if isinstance(item, str) else ""
        base = tag.split("-", 1)[0]
        if (base not in lookup or not re.fullmatch(r"[a-z]+(?:-[a-z0-9]{1,8})*", tag)
                or ("-" in tag and len(base) > 3)):
            raise ValueError(f"unsupported language {item!r} for this model")
        selected.add(lookup[base])
    return tuple(code for code in codes if code in selected)


def select(codes, scores, allowed):
    """Preserve the raw score and expose the conditional score separately."""
    best = int(scores.argmax())
    if allowed is None:
        return dict(language=codes[best], language_probability=float(scores[best]))
    indices = [i for i, code in enumerate(codes) if code in allowed]
    index = max(indices, key=lambda i: scores[i])
    mass = float(np.sum(scores[indices], dtype=np.float64))
    raw = float(scores[index])
    return dict(language=codes[index], language_probability=raw,
                language_probability_in_list=raw / mass if mass else None,
                language_list_mass=min(1., mass), unrestricted_language=codes[best],
                unrestricted_language_probability=float(scores[best]),
                outside_language_list=codes[best] not in allowed)
