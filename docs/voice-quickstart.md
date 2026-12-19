# Cuewise Full v0.9.4

This local evaluation bundle contains a single ONNX model, the Python runtime and a Node.js client. Run all commands from the extracted folder. Use Python 3.11 or newer and a current version of Node.js. Testing used Node 24, Python 3.11, NumPy 2.4.6 and ONNX Runtime 1.32.0 on an Apple M2.

```bash
shasum -a 256 -c MODEL.sha256
python3 -m venv .venv-train
.venv-train/bin/python -m pip install -e .
node --test js/voice.test.mjs
```

All eight tests should pass. ONNX Runtime may log a warning about the optional inputs `raw_echo_when_silent` and `overlap_at_500ms`. These inputs are intentionally overridable so older two-input callers keep working. For a quick local prediction, choose an utterance trimmed to its final spoken sample. This command uses FFmpeg and adds 200 milliseconds of silence. The client keeps only the last eight seconds.

```bash
ffmpeg -v error -i utterance.wav -ac 1 -ar 16000 -f s16le - | node js/check-audio.mjs 200
```

The packaged model needs no cloud account. Start with predictions logged alongside the agent's existing decisions. Leave automatic playback cancellation and language routing disabled until you verify them on real calls. The accompanying study includes research commands for the full source checkout. The runtime bundle excludes training datasets, training scripts and test audio.

