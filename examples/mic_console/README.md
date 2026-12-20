# Test Cuewise in a browser

From the repository root, run `.venv-train/bin/python examples/mic_console/server.py --port 8788` and open [the console](http://127.0.0.1:8788/). Restart the Python process after backend changes. Use one active call per process. Opening a page only previews the model. Starting another call replaces the current one.

**Observe** runs Cuewise locally with the selected microphone. No API key is needed. Use this mode to compare decision timing across hosts. The optional macOS test voice is an input in place of your microphone.

**Agent** runs the call in a [Pipecat](https://github.com/pipecat-ai/pipecat) pipeline on this computer, and Cuewise makes every turn decision in it. Select Agent and enter an ElevenLabs key and the credential for your chosen reply provider in Settings. Secrets stay in server memory. Click Start when ready to send speech. The caller's speech goes to ElevenLabs and the transcript goes to the selected language model. Streams and voice requests may incur charges. The optional opening greeting is off by default.

For a Google Cloud key file, choose **Gemini on Vertex AI** under **Replies written by**. The Gemini option uses a separate Gemini API key. When you load the page or save credentials while idle, the console keeps a working selection or selects the only configured reply provider. With multiple alternatives, choose one explicitly. Check the provider shown beneath the microphone before starting. A saved credential still needs permission to use the selected model.

## How an Agent call runs

The console starts `pipecat_engine.py` in `.venv-pipecat` (Pipecat 1.17 and `onnx`) for each call, on a free local port, writes the keys to its stdin and stops it with the call. For Vertex AI the engine receives an access token for that call, not the key file. The page sends every 32 ms packet of the microphone with the agent's own playback beside it. `CuewiseTurnProcessor` in [the Pipecat integration](../../python/cuewise/integrations/pipecat.py) runs the selected file on both and drives Pipecat's external turn strategies:

- The model's own speech detector marks where the caller starts and stops. Pipecat's Silero detector is not used.
- At a pause the model is read at the silences under **When to reply**, and the reply comes when the score and the silence allow it. The continuation score never holds a reply in this console.
- At the reply the agent answers from the live transcript heard so far, without waiting for ElevenLabs to finalize it, so a late or lost final cannot hold the turn open. The log marks such turns "answered at the reply from the live transcript".
- While the agent speaks, the model is read 500 and 800 ms into the caller's speech. A real interruption stops the agent, and the caller's turn starts with their words from 300 ms before they began. An acknowledgement or the agent's own echo leaves the agent talking and never reaches speech-to-text. **Stop the agent when the model says you interrupted** turns the stopping off; the reads still show.
- With a room-filter file, speech-to-text hears the cleaned audio (8 ms later) and the model reads the raw microphone.
- **Match my speaking pace** sets the agent's voice speed from the caller's measured pace, between 0.85 and 1.15 of its usual speed.
- Language, noise, phone line and sentence complete show under **Model signals** and are kept in the journal.

ElevenLabs realtime speech-to-text (`scribe_v2_realtime`) hears the caller; batch speech-to-text is never called. `eleven_v3` and `eleven_v4` cannot use the live voice connection, so each sentence is a separate request. Changing an agent setting mid-call ends the call, because the engine took its settings at the start. With speakers, keep browser echo cancellation on.

Use synthetic or consented speech. The local event journal in `runs/mic-console/` includes text, timings and every model read. Calls are marked `"engine": "pipecat"`. Clearing the screen does not delete logs.

## Compare like with like

Keep the file hash, voice detector, packet size, read schedule and policy fixed. Feed the actual rendered speaker channel for echo tests. For other stacks, use the [Node and Python integration guide](../../docs/live-quickstart.md).

| Measurement | Meaning |
|---|---|
| Model read | Cuewise inference only |
| Silence | Audio from estimated speech end to the packet that triggered the reply |
| Decision | Silence plus time for that packet to reach the browser with a result. Processing already includes inference. |
| STT final | Remaining wait for the final transcript after the decision |
| LLM | Generation before the first voice request. Time to first token is part of this interval. |
| Total | Estimated speech end to scheduled playback. Speaker hardware and room acoustics are outside the measurement. |

Stop the call for medians and sample counts. The console reports p95 starting at 20 observations. Compare multiple calls and count missed replies, cut-ins and false interruptions alongside timing.

Run the offline checks with `PYTHONPATH=training:python:eval .venv-train/bin/python -m pytest -q tests/test_host.py tests/test_mic*.py`, `PYTHONPATH=python:examples/mic_console .venv-pipecat/bin/python -m pytest -q tests/test_mic_pipecat.py tests/test_pipecat_turns.py` and `node --test tests/mic-*.test.mjs`.
