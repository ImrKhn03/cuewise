# Test Cuewise in a browser

From the repository root, run `.venv-train/bin/python examples/mic_console/server.py --port 8788` and open [the console](http://127.0.0.1:8788/). Restart the Python process after backend changes. Use one active call per process. Opening a page only previews the model. Starting another call replaces the current one.

**Observe** runs Cuewise locally with the selected microphone. No API key is needed. Use this mode to compare decision timing across hosts. The optional macOS test voice is an input in place of your microphone.

**Agent** uses live services. Select Agent and enter an ElevenLabs key and the credential for your chosen reply provider in Settings. Secrets stay in server memory. Click Start when ready to send speech. The microphone goes to ElevenLabs and the transcript goes to the selected language model. Streams, retries and voice requests may incur charges. All spoken answers come from the live provider. The optional opening greeting is off by default.

For a Google Cloud key file, choose **Gemini on Vertex AI** under **Replies written by**. The Gemini option uses a separate Gemini API key. When you load the page or save credentials while idle, the console keeps a working selection or selects the only configured reply provider. With multiple alternatives, choose one explicitly. Check the provider shown beneath the microphone before starting. A saved credential still needs permission to use the selected model.

- With streaming enabled, detected caller speech is sent over the [ElevenLabs realtime connection](https://elevenlabs.io/docs/api-reference/speech-to-text/v-1-speech-to-text-realtime) using a [single-use token](https://elevenlabs.io/docs/api-reference/tokens/create). Only Cuewise's reply decision requests a final transcript. Partial words cannot start an answer.
- Masking and pace matching wait for word times. Requested entity labels must also arrive for masking. A failed stream or unavailable metadata switches to batch recognition for that call. Confirmed interruptions and unfinished turns requiring earlier audio can also use batch recognition. Batch requests use the configured batch model.
- A generated reply can start synthesis after its first complete sentence. The rest of the reply gets a second voice request. Resuming before playback cancels the pending reply. The interruption switch controls stopping during playback.
- Use synthetic or consented speech. The local event journal in `runs/mic-console/` includes text, timings and scores. Caller text is unmasked unless masking is enabled. Masking cannot guarantee removal of sensitive information. Use the separate option to hide masked words from the reply model. The original speech must still go to the transcription service. Clearing the screen does not delete logs.

## Room noise

In Agent mode, **Filter faint room sounds** checks the level in short intervals and requires at least four 32 ms packets of nearby sound before accepting a stop. The last 27 packets count during playback. It can miss a very quiet caller. Toggle it off to compare. Browser noise suppression is a separate setting. Saved browser settings take precedence. An unconfirmed speech start alone no longer cancels a pending answer. Confirmed speech can request a final transcript even if the provider sent no partial words.

For the [experimental spectral filter](../../docs/room-filter.md), select **Full v0.9.8 (room filter preview)**. It sends the same cleaned audio to batch and live transcription with an 8 ms signal delay. The filter does not remove personal information. Agent mode still sends speech to ElevenLabs. Observe mode has no transcription path. Keep microphone and playback synchronized for the interruption detector.

## Compare like with like

Keep the file hash, voice detector, packet size, read schedule and policy fixed. Feed the actual rendered speaker channel for echo tests. For other stacks, use the [Node and Python integration guide](../../docs/live-quickstart.md).

| Measurement | Meaning |
|---|---|
| Model read | Cuewise inference only |
| Silence | Audio from estimated speech end to the packet that triggered the reply |
| Decision | Silence plus time for that packet to reach the browser with a result. Processing already includes inference. |
| STT final | Remaining wait for a usable transcript after the decision, including any review or retry |
| First sentence or LLM | Generation before the first voice request. Time to first token is part of this interval. |
| Total | Estimated speech end to scheduled playback. Speaker hardware and room acoustics are outside the measurement. |

Stop the call for medians and sample counts. The console reports p95 starting at 20 observations. Compare multiple calls and count missed replies, cut-ins and false interruptions alongside timing.

Run the offline checks with `PYTHONPATH=training:python:eval .venv-train/bin/python -m pytest -q tests/test_mic*.py` and `node --test tests/mic-realtime.test.mjs`.
