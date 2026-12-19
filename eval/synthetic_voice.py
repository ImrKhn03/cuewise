"""Private synthetic smoke test using fictional text and stock voices only.

Set ELEVENLABS_API_KEY in the local environment or use the hidden prompt.
Send no call recordings. Generated audio stays in ignored runs/. No training.
"""
import argparse
from getpass import getpass
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request
import urllib.error

OUT = Path("runs/full-v09/voice-check")
SCRIPTS = [
    ("eng", "end", "That is everything I needed. Thank you."),
    ("eng", "partial", "I need to change the delivery date because"),
    ("eng", "end", "Could you book a table for two?"),
    ("eng", "partial", "The address I want to change it to is"),
    ("hin", "end", "जी हाँ, बस इतना ही चाहिए। धन्यवाद।"),
    ("hin", "partial", "मुझे अपनी बुकिंग बदलनी है क्योंकि"),
    ("hin", "end", "क्या आप कल फिर से फ़ोन कर सकते हैं?"),
    ("hin", "partial", "मेरे घर का नया पता है"),
    ("eng", "barge", "Wait, stop. I meant next week."),
    ("eng", "ack", "Uh huh."),
    ("hin", "barge", "रुकिए, मुझे कुछ और कहना है।"),
    ("hin", "ack", "हाँ जी।"),
]
VOICES = ["JBFqnCBsd6RMkjVDRZzb", "EXAVITQu4vr4xnSDxMaL"]


def request(key, path, payload=None):
    req = urllib.request.Request("https://api.elevenlabs.io" + path,
                                 data=json.dumps(payload).encode() if payload else None,
                                 headers={"xi-api-key": key, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as res:
            return res.read(), res.headers
    except urllib.error.HTTPError as exc:
        try:
            detail = json.loads(exc.read()).get("detail", {})
            status = detail.get("status") or detail.get("code") or "rejected"
        except (ValueError, AttributeError):
            status = "rejected"
        raise RuntimeError(f"ElevenLabs HTTP {exc.code}, {status}") from None


def generate(provider):
    cloud = provider == "elevenlabs"
    if cloud:
        key = os.environ.get("ELEVENLABS_API_KEY") or getpass("Temporary key: ")
        if not key:
            raise ValueError("missing key")
        try:
            data, _ = request(key, "/v1/user/subscription")
            plan = json.loads(data)
            if plan.get("tier") != "free":
                raise ValueError("expected free plan")
            if plan.get("character_limit", 0) - plan.get("character_count", 0) < sum(len(s) for _, _, s in SCRIPTS)*2:
                raise ValueError("not enough free characters for this probe")
            print("free plan confirmed")
        except RuntimeError as exc:
            if "missing_permissions" not in str(exc):
                raise
            print("Subscription read unavailable. Limiting requests to the fixed test phrases.")
    folder = OUT / provider
    folder.mkdir(exist_ok=True, parents=True)
    for j, voice in enumerate(VOICES if cloud else ["Samantha", "Rishi"]):
        for i, (language, kind, text) in enumerate(SCRIPTS):
            path = folder / f"{j}-{i}.wav"
            if path.exists():
                continue
            if cloud:
                audio, _ = request(key, f"/v1/text-to-speech/{voice}?output_format=mp3_44100_128",
                                   {"text": text, "model_id": "eleven_multilingual_v2"})
            else:
                # macOS has one local Hindi voice. Do not duplicate it in the report.
                if language == "hin" and j:
                    continue
                audio = subprocess.check_output(["say", "-v", "Lekha" if language == "hin" else voice,
                                                 "--file-format=AIFF", "-o", "-", text])
            pcm = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-ar", "16000", "-ac", "1",
                                  "-f", "s16le", "pipe:1"], input=audio, capture_output=True, check=True).stdout
            if len(pcm) < 3200:
                raise ValueError("invalid audio")
            import wave
            with wave.open(str(path), "wb") as handle:
                handle.setparams((1, 2, 16000, 0, "NONE", ""))
                handle.writeframes(pcm)
            print(provider, j, i, language, kind, round(len(pcm) / 32000, 2), flush=True)
            if cloud:
                time.sleep(.4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("provider", choices=("elevenlabs", "local"))
    generate(parser.parse_args().provider)
