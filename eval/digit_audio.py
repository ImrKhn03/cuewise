"""Local synthetic development fixtures. No provider traffic, call recordings or real numbers."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from model.integrity import sha

ROOT = Path("runs/full-v098/digit-experiment")
AUDIO = ROOT / "audio"
# Four development sentences, two calibration sentences, two untouched probes.
# All digits are sampled individually. No live identifiers are supplied.
SCRIPTS = {
    "en": ("zero one two three four five six seven eight nine",
           "check the account please|let me ask my friend|where can we meet|you can send it today|may I speak to someone|that sounds good to me|please change the booking|I can read that again"),
    "hi": ("शून्य एक दो तीन चार पाँच छह सात आठ नौ",
           "कृपया मेरा खाता देखें|मैं आपसे बात कर रहा हूँ|हम कहाँ मिलेंगे|आज ही भेज दीजिए|मुझे थोड़ी मदद चाहिए|मुझे यह ठीक लगता है|कृपया बुकिंग बदल दें|मैं फिर से बोल सकता हूँ"),
    "ta": ("பூஜ்ஜியம் ஒன்று இரண்டு மூன்று நான்கு ஐந்து ஆறு ஏழு எட்டு ஒன்பது",
           "கணக்கை பார்க்கவும்|நான் பேசுகிறேன்|எங்கே சந்திக்கலாம்|இன்றே அனுப்புங்கள்|எனக்கு உதவி வேண்டும்|அது சரியாக இருக்கும்|பதிவை மாற்றவும்|மீண்டும் சொல்கிறேன்"),
    "te": ("సున్నా ఒకటి రెండు మూడు నాలుగు ఐదు ఆరు ఏడు ఎనిమిది తొమ్మిది",
           "ఖాతాను చూడండి|నేను మాట్లాడుతున్నాను|ఎక్కడ కలుద్దాం|ఈరోజే పంపండి|నాకు సహాయం కావాలి|అది బాగుంది|బుకింగ్ మార్చండి|మళ్ళీ చెబుతాను"),
    "bn": ("শূন্য এক দুই তিন চার পাঁচ ছয় সাত আট নয়",
           "আমার হিসাব দেখুন|আমি কথা বলছি|কোথায় দেখা হবে|আজ পাঠিয়ে দিন|আমার সাহায্য চাই|আমার ভালো লাগছে|বুকিং বদলে দিন|আবার বলতে পারি"),
    "kn": ("ಸೊನ್ನೆ ಒಂದು ಎರಡು ಮೂರು ನಾಲ್ಕು ಐದು ಆರು ಏಳು ಎಂಟು ಒಂಬತ್ತು",
           "ಖಾತೆ ನೋಡಿ|ನಾನು ಮಾತನಾಡುತ್ತೇನೆ|ಎಲ್ಲಿ ಸಿಗೋಣ|ಇಂದು ಕಳುಹಿಸಿ|ನನಗೆ ಸಹಾಯ ಬೇಕು|ಚೆನ್ನಾಗಿದೆ|ಬುಕಿಂಗ್ ಬದಲಿಸಿ|ಮತ್ತೆ ಹೇಳುತ್ತೇನೆ"),
    "es": ("cero uno dos tres cuatro cinco seis siete ocho nueve",
           "revise la cuenta|hablo con mi amigo|dónde quedamos|puede enviarlo hoy|necesito ayuda|me parece bien|cambie la reserva|lo puedo repetir"),
    "fr": ("zéro un deux trois quatre cinq six sept huit neuf",
           "vérifiez mon compte|je parle à mon ami|on se retrouve où|envoyez cela ce soir|pouvez vous aider|ça me convient|modifiez la réservation|je peux répéter"),
    "de": ("null eins zwei drei vier fünf sechs sieben acht neun",
           "prüfen Sie mein Konto|ich frage meinen Freund|wo treffen wir uns|bitte heute senden|ich brauche Hilfe|das klingt gut|bitte die Buchung ändern|ich sage es noch einmal"),
    "it": ("zero uno due tre quattro cinque sei sette otto nove",
           "controlla il conto|parlo con un amico|dove ci vediamo|mandalo oggi|mi serve aiuto|mi sembra giusto|cambia la prenotazione|posso ripetere"),
    "pt": ("zero um dois três quatro cinco seis sete oito nove",
           "verifique a conta|vou falar com ele|onde nos encontramos|envie hoje|preciso de ajuda|parece bom|altere a reserva|posso repetir"),
}
# The final column is the probe voice. Some languages have only one local voice.
VOICES = {
    "en": (["Samantha","Daniel","Rishi","Karen","Aman"],"Tara","Tessa"),
    "hi": (["Lekha"],"Lekha","Lekha"), "ta": (["Vani"],"Vani","Vani"),
    "te": (["Geeta"],"Geeta","Geeta"), "bn": (["Piya"],"Piya","Piya"),
    "kn": (["Soumya"],"Soumya","Soumya"),
    "es": (["Mónica"],"Mónica","Paulina"), "fr": (["Thomas"],"Thomas","Amélie"),
    "de": (["Anna"],"Anna","Eddy (German (Germany))"),
    "it": (["Alice"],"Alice","Flo (Italian (Italy))"),
    "pt": (["Joana"],"Joana","Luciana"),
}


def make_plan():
    rng = np.random.default_rng(19122026)
    rows, seen = [], set()
    for lang, (tokens,text) in SCRIPTS.items():
        train, calibration, test = VOICES[lang]
        for part, voices, indices in (("fit",train,range(4)), ("calibrate",[calibration],range(4,6)),
                                      ("probe",[test],range(6,8))):
            for voice in voices:
                for i in indices:
                    width = (4,5,6,7,5,4,6,4)[i]
                    while True:
                        digits = tuple(rng.integers(10,size=width))
                        if digits not in seen:
                            seen.add(digits)
                            break
                    words = " ".join(tokens.split()[j] for j in digits)
                    for positive, phrase in enumerate((text.split("|")[i],words)):
                        rows.append(dict(key=f"{lang}-{part}-{len(rows)}",lang=lang,part=part,voice=voice,
                                         rate=int(rng.integers(145,209)),positive=positive,text=phrase))
    return rows


def render(row):
    out = AUDIO/(row["key"]+".npy")
    if not out.exists():
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"voice.wav"
            subprocess.run(["say","-v",row["voice"],"-r",str(row["rate"]),"-o",str(path),
                            "--data-format=LEI16@16000",row["text"]],check=True,timeout=20)
            raw = path.read_bytes()
            pos = raw.index(b"data")+4
            n = int.from_bytes(raw[pos:pos+4],"little")
            x = np.frombuffer(raw[pos+4:pos+4+n],"<i2")
            voiced = np.flatnonzero(np.abs(x.astype(int))>180)
            if len(voiced)<400:
                raise ValueError("empty speech "+row["key"])
            x = x[max(0,voiced[0]-160):voiced[-1]+161]
            if not 2000<len(x)<96000:
                raise ValueError("unexpected length "+row["key"])
            with out.open("xb") as f:
                np.save(f,x)
    return dict(**row,hash=sha(out))


def load(part):
    data = json.loads((ROOT/"fixtures.json").read_text())
    if data["code"]!=sha(__file__) or part not in ("fit","calibrate","probe"):
        raise ValueError("wrong source or partition")
    for r in data["rows"]:
        if r["part"]!=part:
            continue
        p = AUDIO/(r["key"]+".npy")
        if sha(p)!=r["hash"]:
            raise ValueError("clip changed")
        yield r,np.load(p,allow_pickle=False)


if __name__=="__main__":
    AUDIO.mkdir(exist_ok=True,parents=True)
    plan = make_plan()
    manifest = ROOT/"plan.json"
    body = dict(code=sha(__file__),rows=plan)
    if manifest.exists() and json.loads(manifest.read_text())!=body:
        raise ValueError("different fixture plan")
    manifest.write_text(json.dumps(body,indent=2))
    print("local clips",len(plan),flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(render,plan))
    if len({r["hash"] for r in rows})!=len(rows):
        raise ValueError("repeated synthetic audio")
    with (ROOT/"fixtures.json").open("x") as f:
        json.dump(dict(code=sha(__file__),rows=rows),f,indent=2)
    print("complete",len(rows))
