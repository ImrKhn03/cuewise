// Observe or Agent mode. In Agent mode the Pipecat engine (pipecat.js) runs the call with the settings it started with.
import { $, S, on, emit, toast } from './core.js';
import { ready, keyHint } from './settings.js';

// Changing one of these mid-call ends the call: the engine took them at its start.
const ENGINE_SETTINGS = ['llm_provider', 'llm_model', 'vertex_location', 'voice', 'agent_prompt', 'greet', 'greeting', 'pace',
  'tts_model', 'stt_language', 'auto_stop'];

function setMode(mode, quietly) {
  if (!quietly && (S.mode === mode || S.starting)) return;
  if (S.running) emit('stop');
  S.mode = mode;
  $('stream_box').hidden = mode !== 'agent';
  $('mode_observe').setAttribute('aria-pressed', String(mode === 'observe'));
  $('mode_agent').setAttribute('aria-pressed', String(mode === 'agent'));
  if (!quietly && mode === 'agent' && !ready()) {
    emit('settings', 'group_agent');
    toast(keyHint());
  }
}

export function initTalk() {
  $('mode_observe').onclick = () => setMode('observe');
  $('mode_agent').onclick = () => setMode('agent');
  // A previous visit must never silently enable microphone uploads.
  setMode('observe', true);
  for (const id of ENGINE_SETTINGS) {
    $(id).addEventListener('change', () => {
      if (!S.running || S.mode !== 'agent') return;
      emit('stop');
      toast('Agent settings changed. Press start for a new call.');
    });
  }
  on('volume', (value) => { if (S.audio) S.audio.agentGain.gain.value = value; });
}
