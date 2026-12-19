// The settings drawer: the model's reply rule, the test call, the microphone, and the agent's keys and voice.
import { $, esc, S, on, emit, api, post, toast, kept } from './core.js';

// [setting, label, kind, what it does]
const REPLY = [
  ['end_of_turn_threshold', 'Reply when "finished" reaches', 'score', 'Lower replies sooner, and cuts into pauses more often.'],
  ['silence_slope', 'What silence is worth', 'slope', 'Silence makes up for a lower score: each second counts this much. 0 means the score alone decides.'],
  ['hold_threshold', 'Hold when "will continue" reaches', 'score', 'At or above this, the reply waits at least the hold time.'],
  ['max_hold_ms', 'Hold time', 'ms', 'How long a reply waits when the model expects you to go on.'],
  ['reply_timeout_ms', 'Always reply after', 'ms', 'At this much silence a reply is given whatever the scores say. 0 turns it off.'],
];
const OVERLAP = [
  ['barge_in_threshold', 'Stop when "interruption" reaches', 'score', 'Lower catches more interruptions, and stops for more acknowledgments.'],
  ['echo_threshold', "Ignore as the agent's echo at", 'score', 'At or above this, speech during playback counts as the agent hearing itself.'],
];
const POLICY = [...REPLY, ...OVERLAP];
const LIMIT = { score: [0, 1, 0.01], slope: [0, 100, 0.1], ms: [0, 10000, 50] };
const UNIT = { slope: 'per second', ms: 'ms' };
// The host settings docs/live-quickstart.md recommends. "Reset to model defaults" returns to these.
const HOST = { pause_reads: '200, 500, 800, 1200', overlap_reads: '500,800', detector: 'adaptive', threads: '4',
  turn_profile: 'general', languages: '' };
const HOST_CHECKS = { one_read: false, raw_echo: false };
const PROVIDERS = ['elevenlabs', 'gemini', 'openai'];
const WRITERS = { gemini: 'Gemini', openai: 'OpenAI', vertex: 'Gemini on Vertex AI' };

// The microphone lab opens on its latest measured preview. SDK defaults
// stay independent. Explicit comparison links always keep their selection.
export function consoleModels(models, requested) {
  const listed = [...models];
  const preview = m => m.id.startsWith('runs/full-v098/') && m.label.includes('preview');
  listed.sort((a,b) => Number(preview(b)) - Number(preview(a)));
  const first = requested ? `runs/full-v098/${requested}/cuewise-full.onnx` : listed[0]?.id;
  if (requested && !listed.some(m => m.id === first)) throw new Error('Requested preview unavailable. Open the testing page without the preview link to choose another model.');
  return { listed, first };
}

// Never guess between accounts, override a working preference or reroute a call.
export function availableWriter(keys, current, busy) {
  const options = Object.keys(WRITERS).filter(name => keys[name]);
  return !busy && !keys[current] && options.length === 1 ? options[0] : current;
}

export const ready = () => Boolean(S.keys.elevenlabs && S.keys[$('llm_provider').value]);
export const writerName = () => WRITERS[$('llm_provider').value];
export function keyHint() {
  const available = Object.keys(WRITERS).filter(name => S.keys[name]);
  if (!S.keys.elevenlabs) return available.length ? 'Add your ElevenLabs key in Settings.'
    : 'Add ElevenLabs and one reply provider in Settings.';
  if (!available.length) return 'Add a Gemini key, OpenAI key or Vertex AI file in Settings.';
  return `Choose ${available.map(name => WRITERS[name]).join(' or ')} under “Replies written by” or add credentials for ${writerName()}.`;
}
// Remembered in this browser between visits. None of it is secret: API keys are never stored by the page.
const KEPT = ['llm_provider', 'agent_prompt', 'greeting', 'tts_model', 'stt_model', 'stt_language', 'volume', 'source', 'sample_text',
  'vertex_location', 'mask_detect', 'mask_bleep', 'mask_padding'];
const KEPT_CHECKS = ['stream_stt', 'greet', 'auto_stop', 'word_stop', 'aec', 'ns', 'agc', 'room_guard', 'mask', 'mask_model', 'pace'];
const PRESETS = {
  default: () => ({}),
  fast: (b) => ({ end_of_turn_threshold: nudge(b.end_of_turn_threshold, -0.1), max_hold_ms: Math.min(b.max_hold_ms ?? 1000, 1000),
    reply_timeout_ms: b.reply_timeout_ms ? 1000 : b.reply_timeout_ms }),
  patient: (b) => ({ end_of_turn_threshold: nudge(b.end_of_turn_threshold, 0.1), max_hold_ms: Math.max(b.max_hold_ms ?? 2500, 2500),
    reply_timeout_ms: b.reply_timeout_ms ? 2500 : b.reply_timeout_ms }),
};

let base = {}, timer = 0, options = null, models = {}, preset = ['default', '{}'];

const tidy = (value) => Number(Number(value).toFixed(4));
const nudge = (value, by) => (typeof value === 'number' ? tidy(Math.min(0.95, Math.max(0.05, value + by))) : value);
const listed = (text) => text.split(/[\s,]+/).filter(Boolean);
const box = (name) => document.querySelector(`[data-field="${name}"]`);

function field([name, label, kind, help]) {
  const [low, high, step] = LIMIT[kind];
  const number = `<input id="p_${name}" type="text" inputmode="decimal" autocomplete="off" data-min="${low}" data-max="${high}" data-step="${step}" aria-label="${esc(label)}">`;
  const control = kind === 'score'
    ? `<span class="slider"><input type="range" min="0" max="1" step="0.01" data-for="${name}">${number}</span>`
    : `<span class="with-unit">${number}<span>${UNIT[kind]}</span></span>`;
  return `<label class="field" data-field="${name}"><span class="field-name">${esc(label)}<em class="tag changed" hidden>changed</em></span>`
    + `${control}<span class="help">${esc(help)}</span><span class="field-error" hidden></span></label>`;
}

function setField(name, value) {
  const text = value === null || value === undefined ? '' : String(tidy(value));
  $(`p_${name}`).value = text;
  const slider = document.querySelector(`[data-for="${name}"]`);
  if (slider) slider.value = text || 0;
}

const differs = (name) => {
  const raw = $(`p_${name}`).value.trim(), was = base[name];
  return raw !== '' && (was === null || was === undefined || Number(raw) !== tidy(was));
};

function policy() {     // only what you changed is sent: the rest stays exactly as the model file has it
  const out = {};
  for (const [name] of POLICY) if (differs(name)) out[name] = Number($(`p_${name}`).value);
  return out;
}

function times() {
  const parts = listed($('pause_reads').value).map(Number);
  const fine = parts.length >= 1 && parts.length <= 8
    && parts.every((v, i) => Number.isInteger(v) && v >= 50 && v <= 5000 && (i === 0 || v > parts[i - 1]));
  return fine ? parts : null;
}

function flagField(name, problem) {
  const line = box(name).querySelector('.field-error');
  box(name).classList.toggle('invalid', Boolean(problem));
  line.textContent = problem;
  line.hidden = !problem;
}

function check() {
  let fine = true;
  for (const [name, , kind] of POLICY) {
    const raw = $(`p_${name}`).value.trim(), value = Number(raw), [low, high] = LIMIT[kind];
    let problem = '';
    if (raw !== '' && (!Number.isFinite(value) || value < low || value > high)) problem = `Use a number from ${low} to ${high}.`;
    else if (raw !== '' && kind === 'ms' && !Number.isInteger(value)) problem = 'Use a whole number of milliseconds.';
    flagField(name, problem);
    fine = fine && !problem;
  }
  flagField('pause_reads', times() ? '' : 'List 1 to 8 rising times from 50 to 5000, such as 200, 500, 800, 1200.');
  const threads = Number($('threads').value);
  return fine && Boolean(times()) && Number.isInteger(threads) && threads >= 1 && threads <= 8;
}

// Shows which settings differ from the model defaults.
function mark() {
  let custom = 0, other = 0;
  for (const [name] of POLICY) {
    box(name).querySelector('.changed').hidden = !differs(name);
    custom += differs(name);
  }
  for (const [id, value] of Object.entries(HOST)) other += listed($(id).value).join() !== listed(value).join();
  for (const [id, value] of Object.entries(HOST_CHECKS)) other += $(id).checked !== value;
  $('settings_state').textContent = custom + other ? `${custom + other} changed` : 'model defaults';
  $('settings_state').classList.toggle('custom', custom + other > 0);
  const pressed = custom === 0 ? 'default' : JSON.stringify(policy()) === preset[1] ? preset[0] : null;
  document.querySelectorAll('[data-preset]').forEach((button) => button.setAttribute('aria-pressed', String(button.dataset.preset === pressed)));
}

// Settings apply by themselves a moment after the last change. `defaults` reloads the model file's own reply settings.
function schedule(defaults = false, wait = 450) {
  clearTimeout(timer);
  timer = setTimeout(() => {
    mark();
    if (check()) emit('apply', defaults);
  }, wait);
}

// Everything the server needs to open a test call.
export function payload(defaults = false) {
  const languages = listed($('languages').value);
  return { model: $('model').value, threads: Number($('threads').value), one_read: $('one_read').checked,
    languages: languages.length ? languages : null, turn_profile: $('turn_profile').value, policy: defaults ? {} : policy(),
    host: { pause_reads: times(), overlap_reads: listed($('overlap_reads').value).map(Number), detector: $('detector').value,
      raw_echo_when_silent: $('raw_echo').checked } };
}

// Shows what the server loaded. With `defaults`, the model file's own values fill the fields and become the baseline.
export function fill(info, defaults) {
  if (defaults) {
    base = { ...info.config.policy };
    for (const [name] of POLICY) setField(name, base[name]);
    preset = ['default', '{}'];
  }
  const profile = $('turn_profile'), model = info.model;
  profile.innerHTML = model.turn_profiles.map((name) => `<option>${esc(name)}</option>`).join('');
  profile.value = info.config.turn_profile;
  profile.disabled = model.turn_profiles.length < 2;
  $('language_hint').textContent = model.languages.length
    ? `Codes separated by commas. This model knows ${model.languages.length}: ${model.languages.slice(0, 8).join(', ')}${model.languages.length > 8 ? ', …' : ''}`
    : 'This model does not name the language.';
  $('languages').disabled = !model.languages.length;
  const chips = (names) => `<span class="chips">${names.map((name) => `<span>${esc(name)}</span>`).join('')}</span>`;
  $('model_info').innerHTML = `<span>${esc(model.label)} · ${model.megabytes} MB · loaded in ${info.load_ms} ms · file ${esc(model.sha256)}</span>`
    + `<span>Voice detector: ${esc(info.detector)}</span>${chips([...model.heads, ...model.skills])}`;
  for (const [name] of POLICY) flagField(name, '');
  mark();
}

// Puts a message from the server under the field it is about. False when it names no field.
export function problem(message) {
  const name = [...POLICY.map(([key]) => key), 'pause_reads'].find((key) => message.startsWith(key));
  if (name) flagField(name, message.replace(name, 'This').replace(/^This must/, 'Must'));
  return Boolean(name);
}

export const input = () => ({ source: $('source').value, device: $('device').value, aec: $('aec').checked, ns: $('ns').checked,
  agc: $('agc').checked, text: $('sample_text').value.trim() });

// What agent mode needs for one exchange. `mask` is null unless masking is on.
export function agent() {
  const padding = Number($('mask_padding').value);
  const mask = $('mask').checked ? { detect: $('mask_detect').value, bleep: listed($('mask_bleep').value).filter((word) => word.length <= 40).slice(0, 200),
    padding_ms: Number.isInteger(padding) && padding >= 0 && padding <= 500 ? padding : 50 } : null;
  return { provider: $('llm_provider').value, model: $('llm_model').value.trim(), location: $('vertex_location').value.trim(),
    voice: $('voice').value, prompt: $('agent_prompt').value.trim(), greet: $('greet').checked, greeting: $('greeting').value.trim(),
    tts_model: $('tts_model').value.trim(), stt_model: $('stt_model').value.trim(), language: $('stt_language').value.trim(),
    stream: $('stream_stt').checked,
    volume: Number($('volume').value), autoStop: $('auto_stop').checked, wordStop: $('word_stop').checked, mask, hideMasked: $('mask_model').checked, pace: $('pace').checked };
}

export function devices(list) {
  const select = $('device'), chosen = select.value;
  select.innerHTML = '<option value="">System default</option>'
    + list.map((d, i) => `<option value="${esc(d.deviceId)}">${esc(d.label || `Microphone ${i + 1}`)}</option>`).join('');
  select.value = list.some((d) => d.deviceId === chosen) ? chosen : '';
}

function keyError(message) {
  $('keys_error').textContent = message;
  $('keys_error').hidden = !message;
}

function showKeys(keys, project) {
  S.keys = keys;
  S.agentError = null;
  const select = $('llm_provider');
  select.value = availableWriter(keys, select.value, S.running || S.starting);
  showModels();
  $('vertex_name').textContent = keys.vertex ? `Google Cloud project ${project}` : 'Your Google Cloud service-account key (.json)';
  for (const name of [...PROVIDERS, 'vertex']) {
    $(`has_${name}`).textContent = keys[name] ? 'saved' : 'not set';
    $(`has_${name}`).classList.toggle('set', keys[name]);
    if (name !== 'vertex') $(`key_${name}`).placeholder = keys[name] ? '•••••••• saved · paste to replace' : 'Paste to set';
  }
}

function showVoices(list, wanted) {
  const known = list.some((voice) => voice.id === wanted);
  const label = S.defaults && wanted === S.defaults.voice ? 'Default voice' : 'Saved voice';
  const items = known || !wanted ? list : [{ id: wanted, name: label }, ...list];
  $('voice').innerHTML = items.map((voice) => `<option value="${esc(voice.id)}">${esc(voice.name)}</option>`).join('');
  $('voice').value = wanted || (items[0] ? items[0].id : '');
}

function showModels() {
  const provider = $('llm_provider').value;
  $('vertex_location_box').hidden = provider !== 'vertex';
  $('llm_model').value = models[provider] || '';
  $('llm_models').innerHTML = ((options && options.models[provider]) || []).map((name) => `<option value="${esc(name)}">`).join('');
}

// Asks each account whose key is set for its voices and model names. A key that is refused shows up here.
async function loadOptions() {
  try {
    options = await post('/api/agent/options');
  } catch (error) {
    keyError(error.message);
    return;
  }
  const standard = S.defaults.voice, mine = options.voices, saved = kept.get('voice');
  showVoices(mine, saved || (mine.length && !mine.some((voice) => voice.id === standard) ? mine[0].id : standard));
  $('voice_hint').textContent = mine.length ? `${mine.length} voices from your ElevenLabs account.`
    : 'Save an ElevenLabs key to list the voices of your account.';
  $('tts_models').innerHTML = options.tts_models.map((model) => `<option value="${esc(model.id)}">${esc(model.name)}</option>`).join('');
  showModels();
  keyError([...new Set(Object.values(options.problems))].join(' '));
}

async function saveKeys(remove) {
  const body = {};
  for (const name of PROVIDERS) {
    const value = $(`key_${name}`).value.trim();
    if (remove) body[name] = null;
    else if (value) body[name] = value;
  }
  if (remove) body.vertex = null;
  if (!Object.keys(body).length) return keyError('Paste at least one key first.');
  $('save_keys').disabled = true;
  try {
    const saved = await post('/api/agent/keys', body);
    showKeys(saved.keys, saved.vertex_project);
    for (const name of PROVIDERS) $(`key_${name}`).value = '';
    keyError('');
    toast(remove ? 'Keys removed' : ready() ? `Replies via ${writerName()}` : keyHint());
    await loadOptions();
  } catch (error) {
    keyError(error.message);
  } finally {
    $('save_keys').disabled = false;
  }
  return undefined;
}

// Reads the key status and the agent's defaults from the server, then restores what this browser remembered.
export async function loadAgent() {
  const status = await (await api('/api/agent')).json(), d = status.defaults, saved = kept.all();
  S.defaults = d;
  const standard = { llm_provider: d.provider, agent_prompt: d.prompt, greeting: d.greeting, tts_model: d.tts_model,
    stt_model: d.stt_model, stt_language: d.language, vertex_location: d.location };
  for (const id of KEPT) if (saved[id] !== undefined || standard[id] !== undefined) $(id).value = saved[id] ?? standard[id];
  for (const id of KEPT_CHECKS) if (saved[id] !== undefined) $(id).checked = saved[id];
  models = { ...d.models, ...(saved.models || {}) };
  showVoices([], saved.voice || d.voice);
  showKeys(status.keys, status.vertex_project);
  showInput();
  $('mask_options').hidden = !$('mask').checked;
  $('load_options').onclick = loadOptions;
}

// The key file is read here in the browser and handed to the local console, which keeps only what signing in needs.
async function saveVertex() {
  const file = $('vertex_file').files[0];
  $('vertex_file').value = '';
  if (!file) return;
  if (file.size > 32768) { keyError('That file is too large to be a service-account key.'); return; }
  try {
    const saved = await post('/api/agent/keys', { vertex: await file.text() });
    showKeys(saved.keys, saved.vertex_project);
    keyError('');
    toast(ready() ? `Vertex AI saved. Replies via ${writerName()}` : keyHint());
    await loadOptions();
  } catch (error) {
    keyError(error.message);
  }
}

function showInput() {
  const sample = $('source').value === 'sample';
  $('mic_options').hidden = sample;
  $('sample_options').hidden = !sample;
}

export function initSettings() {
  $('reply_fields').innerHTML = REPLY.map(field).join('');
  $('overlap_fields').innerHTML = OVERLAP.map(field).join('');
  $('pause_reads').value = HOST.pause_reads;
  const drawer = (open) => {
    $('drawer').hidden = !open;
    $('open_settings').setAttribute('aria-expanded', String(open));
    (open ? $('close_settings') : $('open_settings')).focus();
  };
  $('open_settings').onclick = () => drawer($('drawer').hidden);
  $('close_settings').onclick = () => drawer(false);
  document.addEventListener('keydown', (event) => { if (event.key === 'Escape' && !$('drawer').hidden) drawer(false); });
  on('settings', (group) => {
    drawer(true);
    $(group).open = true;
    $(group).scrollIntoView({ block: 'start' });
  });

  for (const [name] of POLICY) {
    const number = $(`p_${name}`), slider = document.querySelector(`[data-for="${name}"]`);
    number.addEventListener('input', () => { if (slider && number.value !== '') slider.value = number.value; schedule(); });
    number.addEventListener('change', () => { if (number.value.trim() === '') setField(name, base[name]); });   // empty: the file's value
    if (slider) slider.addEventListener('input', () => { number.value = slider.value; schedule(); });
  }
  for (const id of ['pause_reads', 'threads', 'languages']) $(id).addEventListener('input', () => schedule());
  for (const id of ['overlap_reads', 'detector', 'raw_echo', 'turn_profile']) $(id).addEventListener('change', () => schedule(false, 0));
  $('one_read').addEventListener('change', () => schedule(true, 0));   // the file holds other reply settings for such hosts
  $('model').addEventListener('change', () => schedule(true, 0));      // every model file brings its own settings
  $('defaults').onclick = () => {
    for (const [id, value] of Object.entries(HOST)) $(id).value = value;
    for (const [id, value] of Object.entries(HOST_CHECKS)) $(id).checked = value;
    schedule(true, 0);
  };
  document.querySelectorAll('[data-preset]').forEach((button) => {
    button.onclick = () => {
      const values = { ...base, ...PRESETS[button.dataset.preset](base) };
      for (const [name] of POLICY) setField(name, values[name]);
      preset = [button.dataset.preset, JSON.stringify(policy())];
      schedule(false, 0);
    };
  });

  for (const id of KEPT) $(id).addEventListener('change', () => kept.set(id, $(id).value));
  for (const id of KEPT_CHECKS) $(id).addEventListener('change', () => kept.set(id, $(id).checked));
  $('voice').addEventListener('change', () => kept.set('voice', $('voice').value));
  $('llm_provider').addEventListener('change', showModels);
  $('llm_model').addEventListener('change', () => {
    models[$('llm_provider').value] = $('llm_model').value.trim();
    kept.set('models', models);
  });
  $('volume').addEventListener('input', () => emit('volume', Number($('volume').value)));
  for (const id of ['source', 'device', 'aec', 'ns', 'agc', 'room_guard']) $(id).addEventListener('change', () => { showInput(); emit('input'); });
  $('pick_vertex').onclick = () => $('vertex_file').click();
  $('vertex_file').addEventListener('change', saveVertex);
  $('mask').addEventListener('change', () => { $('mask_options').hidden = !$('mask').checked; });
  $('save_keys').onclick = () => saveKeys(false);
  $('forget_keys').onclick = () => saveKeys(true);
  for (const name of PROVIDERS) {
    $(`key_${name}`).addEventListener('keydown', (event) => { if (event.key === 'Enter') saveKeys(false); });
  }
}
