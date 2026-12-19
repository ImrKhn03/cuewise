"""New synthesized phrases for the local digit-mask study. Keep test phrases separate."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import subprocess
import tempfile

import numpy as np
from digit_audio import ROOT as ORIGINAL, SCRIPTS, VOICES
from model.integrity import sha

ROOT = ORIGINAL.parent/"digit-context"
AUDIO = ROOT/"audio"
# The last four phrases are for the final comparison only.
WORDS = {
    "en":"I missed the train|thanks for your help|could you call back|it has arrived|that is my code|hold on a moment|my internet stopped working|the delivery is late|the code you wanted is|please check the payment",
    "hi":"मैं घर पर हूँ|आपका धन्यवाद|वापस फोन करें|यह आ गया है|यह मेरा कोड है|थोड़ा रुकिए|मेरा इंटरनेट बंद है|मेरा सामान देर से आया|मेरा पासवर्ड है|भुगतान देखिए",
    "ta":"நான் வீட்டில் இருக்கிறேன்|மிக்க நன்றி|திரும்ப அழைக்கவும்|அது வந்து விட்டது|இது என் குறியீடு|சற்று பொறுங்கள்|இணையம் வேலை செய்யவில்லை|பொருள் வரவில்லை|எனது கடவுச்சொல்|பணம் வந்ததா",
    "te":"ఇంట్లో ఉన్నాను|ధన్యవాదాలు|తిరిగి కాల్ చేయండి|అది వచ్చింది|ఇది నా కోడ్|కాస్త ఆగండి|ఇంటర్నెట్ పనిచేయడం లేదు|వస్తువు రాలేదు|నా పాస్ వర్డ్|డబ్బులు వచ్చాయా",
    "bn":"আমি বাড়িতে আছি|অনেক ধন্যবাদ|পরে ফোন করুন|এটা এসেছে|এটি আমার কোড|একটু অপেক্ষা করুন|ইন্টারনেট চলছে না|জিনিসটি আসেনি|আমার পাসওয়ার্ড হল|টাকা এসেছে কি",
    "kn":"ನಾನು ಮನೆಯಲ್ಲಿದ್ದೇನೆ|ಧನ್ಯವಾದಗಳು|ಮತ್ತೆ ಕರೆ ಮಾಡಿ|ಅದು ಬಂದಿದೆ|ಇದು ನನ್ನ ಕೋಡ್|ಸ್ವಲ್ಪ ತಾಳಿ|ಇಂಟರ್ನೆಟ್ ಕೆಲಸ ಮಾಡುತ್ತಿಲ್ಲ|ವಸ್ತು ಬಂದಿಲ್ಲ|ನನ್ನ ಗುಪ್ತಪದ|ಹಣ ಬಂತೇ",
    "es":"estoy en casa|muchas gracias|llámame después|ya llegó|este es mi código|espere un momento|no funciona internet|el paquete tarda mucho|mi contraseña es|compruebe el pago",
    "fr":"je suis chez moi|merci beaucoup|rappelez moi demain|il est arrivé|voici mon code|attendez un moment|internet ne marche plus|la livraison est en retard|mon mot de passe est|vérifiez le paiement",
    "de":"ich bin zu Hause|vielen Dank|rufen Sie zurück|es ist hier|das ist mein Code|warten Sie bitte|mein Internet geht nicht|das Paket kommt zu spät|mein Passwort lautet|prüfen Sie die Zahlung",
    "it":"sono a casa|grazie mille|richiamami domani|è arrivato|questo è il codice|aspetti un momento|internet non funziona|il pacco è in ritardo|la mia password è|controlli il pagamento",
    "pt":"estou em casa|muito obrigado|ligue mais tarde|já chegou|este é meu código|espere um momento|a internet não funciona|o pacote está atrasado|a minha senha é|confira o pagamento",
}


def plan():
    old = json.loads((ORIGINAL/"fixtures.json").read_text())["rows"]
    used = {r["text"] for r in old}
    rng = np.random.default_rng(106038)
    rows = []
    for lang,sentences in WORDS.items():
        train,_,probe = VOICES[lang]
        for i,sentence in enumerate(sentences.split("|")):
            part = "fit" if i<6 else "probe"
            voice = train[i%len(train)] if i<6 else probe
            if lang=="en" and part=="probe":
                voice = "Moira"
            n = (3,5,4,6,7,4,4,6,3,5)[i]
            while True:
                words = " ".join(rng.choice(SCRIPTS[lang][0].split(),n))
                if words not in used:
                    break
            for label,txt in enumerate([sentence,words]):
                if txt in used:
                    raise ValueError("duplicate phrase "+lang)
                used.add(txt)
                rows.append(dict(key=f"{lang}-{i}-{label}",lang=lang,part=part,voice=voice,
                                 rate=int(rng.integers(140,215)),text=txt,positive=label))
    return rows


def render(row):
    path = AUDIO/(row["key"]+".npy")
    if not path.exists():
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp)/"s.wav"
            subprocess.run(["say","-v",row["voice"],"-r",str(row["rate"]),"-o",str(file),
                            "--data-format=LEI16@16000",row["text"]],timeout=25,check=True)
            raw = file.read_bytes()
            pos = raw.index(b"data")+4
            x = np.frombuffer(raw[pos+4:pos+4+int.from_bytes(raw[pos:pos+4],"little")],"<i2")
            ix = np.flatnonzero(abs(x.astype(int))>180)
            if len(ix)<400:
                raise ValueError("empty utterance "+row["key"])
            x = x[max(0,ix[0]-160):ix[-1]+161]
            with path.open("xb") as f:
                np.save(f,x)
    return dict(**row,hash=sha(path))


def load(part):
    manifest = json.loads((ROOT/"fixtures.json").read_text())
    if manifest["code"]!=sha(__file__) or part not in ("fit","probe"):
        raise ValueError("wrong manifest")
    for r in manifest["rows"]:
        if r["part"]==part:
            path = AUDIO/(r["key"]+".npy")
            if sha(path)!=r["hash"]:
                raise ValueError("changed audio")
            yield r,np.load(path,allow_pickle=False)


def tapes(part):
    """Synthesized phrases separated by short pauses, plus controls without digits."""
    rng = np.random.default_rng(591 if part=="fit" else 1940)
    all_rows = {}
    for row,pcm in load(part):
        all_rows.setdefault(row["lang"],[[],[]])[row["positive"]].append(pcm)
    for lang,(words,digits) in all_rows.items():
        for j in range(0,len(words),2):
            segments = [(words[j],0),(digits[j],1),(words[j+1],0),(digits[j+1],1)]
            if j==0:
                segments = segments[1:]+segments[:1]
            audio,labels = [],[]
            for seg,label in segments:
                gap = int(rng.integers(50,2250))
                audio.extend([np.zeros(gap),seg*rng.uniform(.4,.93)])
                labels.extend([np.full(gap,-1,"i1"),np.full(len(seg),label,"i1")])
            x = np.concatenate(audio)
            x += rng.normal(0,30.,len(x))
            yield lang,np.clip(np.rint(x),-32768,32767).astype("<i2"),np.concatenate(labels)


if __name__=="__main__":
    AUDIO.mkdir(exist_ok=True,parents=True)
    rows = plan()
    lock = ROOT/"plan.json"
    spec = dict(code=sha(__file__),rows=rows)
    if lock.exists() and json.loads(lock.read_text())!=spec:
        raise ValueError("different fixture plan")
    lock.write_text(json.dumps(spec,indent=2))
    with ThreadPoolExecutor(max_workers=3) as pool:
        items = list(pool.map(render,rows))
    previous = json.loads((ORIGINAL/"fixtures.json").read_text())["rows"]
    if len({r["hash"] for r in items+previous})!=len(items)+len(previous):
        raise ValueError("audio duplication")
    with (ROOT/"fixtures.json").open("x") as f:
        json.dump(dict(code=sha(__file__),rows=items),f,indent=2)
    print(len(items),"new synthetic clips")
