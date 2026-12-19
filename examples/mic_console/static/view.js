// What the page shows: the live state, the model's scores, the timeline, the record and the health check.
import { $, esc, ms, span, prob, icon, S, emit, toast } from './core.js';
import { ready, keyHint, writerName } from './settings.js';

const SPAN = 15000, PACKET_MS = 32, HEIGHT = 120;
const ACTIONS = { end_turn: 'reply', hold: 'hold', wait: 'wait', interrupt: 'stop the agent', ignore: 'ignore' };
// [score, plain name, the setting it is compared with, colour once it passes]
const AT_PAUSE = [['end_of_turn', 'Finished speaking', 'end_of_turn_threshold', '--ok'],
  ['will_continue', 'Will continue', 'hold_threshold', '--primary'], ['sentence_complete', 'Sentence complete']];
const OVER_AGENT = [['barge_in', 'Real interruption', 'barge_in_threshold', '--bad'],
  ['backchannel', 'Acknowledgment ("mm-hm")'], ['echo', "Agent's own echo", 'echo_threshold', '--warn']];
const WHY = { 'score and silence': 'The "finished" score and your silence together were enough.',
  'reply deadline reached': 'You stayed silent for as long as the model asked.',
  'hard timeout': 'The longest allowed silence passed.' };
const rows = new WeakMap();
let palette = null, checkedAt = 0, shown = {};

function describe(e) {
  const c = e.cue || {};
  switch (e.type) {
    case 'you': {
      const m = e.masked, found = m ? [m.muted && `${m.muted} muted`, m.bleeped && `${m.bleeped} bleeped`].filter(Boolean).join(', ') : '';
      return { cls: 'you say', key: true, icon: 'user', title: 'You', quote: e.text,
        text: `${e.seconds} s of audio · ${e.streaming ? 'live transcript finalized in' : 'transcribed in'} ${span(e.hear_ms)}` + (m ? ` · ${found || 'nothing to mask'}` : '')
          + (m && m.withheld ? ` · recording withheld: ${m.withheld}` : ''), play: e.recording };
    }
    case 'continuation': return { cls: 'agent say', key: true, icon: 'bot', title: 'Agent continued',
      quote: e.text, text: 'Full generation took ' + span(e.think_ms) + ' including the first sentence.' };
    case 'agent': return { cls: 'agent say', key: true, icon: 'bot', title: 'Agent', quote: e.text, text: e.opening ? 'greeting' : '',
      lat: e.opening ? [['TTFB', e.speak_ms, '--ok', 'Voice: from the request to the first audio']] : [
        ['Turn', e.waited_ms, '--read', 'Cuewise: your silence before it said "reply now"'],
        ['Processing', e.processing_ms, '--read', 'Packet to browser decision, including inference and queue time'],
        [e.streaming ? 'STT final' : 'STT', e.stt_wait_ms, '--you', 'Additional wait after the decision, including any fallback'],
        ['TTFT', e.first_ms, '', 'Reply model: time to its first token'],
        [e.pipelined ? 'First sentence' : 'LLM', e.think_ms, '--agent', 'Generation before the first voice request'],
        ['TTFB', e.speak_ms, '--ok', 'Voice: from the request to the first audio'],
        ['Buffer', e.buffered_ms, '--warn', 'First audio bytes to scheduled playback'],
        ['Total', e.response_ms, 'total', 'Estimated speech end to scheduled playback, excluding speaker hardware']] };
    case 'reply': return { cls: 'reply', key: true, icon: 'reply', title: `Reply now · waited ${ms(e.waited_ms)}`,
      text: WHY[e.reason] || e.reason, lat: [
        ['Silence', e.waited_ms, '--read', 'Audio between estimated speech end and decision packet'],
        ['Processing', e.processing_ms, '--agent', 'Capture to result including inference, queues and transport'],
        ['Decision', e.decision_ms, 'total', 'Estimated speech end to result in the browser']] };
    case 'resumed': return { cls: 'held', key: true, icon: 'hold', title: `Waited for you · you went on after ${ms(e.silence_ms)}`,
      text: 'The model held its reply through your pause.' };
    case 'interrupt': return { cls: 'interrupt', key: true, icon: 'halt',
      title: `Interruption · decision in ${ms(e.decision_ms)}`, text: `Audio ${ms(e.after_ms)} · processing ${ms(e.processing_ms)}` };
    case 'ignored': return { cls: 'ignored', key: true, icon: 'dot', title: 'The agent kept talking over you', text: e.text };
    case 'cancelled': return { cls: 'cancelled', key: true, icon: 'alert', title: 'Reply dropped: you spoke again before the agent did',
      text: 'If you were not done, the model replied too early. What you say next is heard together with this.' };
    case 'early': return { cls: 'early', key: true, icon: 'alert', title: `You spoke again ${ms(e.after_ms)} after the reply`,
      text: 'If you were not done, that reply cut in too early.' };
    case 'call': return { cls: 'call', key: true, icon: 'dot', title: 'Call started', text: e.text };
    case 'problem': return { cls: 'problem', key: true, icon: 'alert', title: e.title, text: e.text };
    case 'info': return { cls: 'call', key: true, icon: 'dot', title: e.title, text: e.text };
    case 'pause_read': return { cls: 'read', icon: 'pulse',
      title: `Model read at ${ms(e.silence_ms)} of silence → ${ACTIONS[c.action] || c.action}`,
      text: `finished ${prob(c.end_of_turn)} · will continue ${prob(c.will_continue)}`
        + (typeof c.reply_after_ms !== 'number' ? '' : ` · reply due at ${ms(c.reply_after_ms)}`) + ` · took ${c.inference_ms} ms` };
    case 'overlap_read': return { cls: 'read', icon: 'pulse',
      title: `Model read ${e.read_ms} ms into your speech over the agent → ${ACTIONS[e.action] || e.action}`,
      text: `${e.reason} · interruption ${prob(c.barge_in)} · acknowledgment ${prob(c.backchannel)} · echo ${prob(c.echo)}`
        + ` · took ${c.inference_ms} ms` };
    case 'speech_start': return { icon: 'user', title: e.during_playback ? 'You started speaking over the agent' : 'You started speaking' };
    case 'speech_end': return { icon: 'user', title: 'You went quiet' };
    case 'agent_start': return { icon: 'bot', title: 'The agent started speaking' };
    case 'agent_end': return { icon: 'bot', title: 'The agent stopped speaking' };
    default: return { icon: 'dot', title: e.text || e.type };
  }
}

function refreshEmpty() {
  const list = $('log'), empty = !(list.classList.contains('key') ? list.querySelector('li.key') : list.firstChild);
  $('log_empty').hidden = !empty;
  list.hidden = empty;
}

// The latency of one reply: a chip per stage, and a bar that shows where the time went.
function latency(stages) {
  const timed = (stages || []).filter(([, value]) => typeof value === 'number');
  if (!timed.length) return '';
  const chips = timed.map(([label, value, tone, tip]) => `<span class="${tone === 'total' ? 'total' : ''}" data-tip="${esc(tip)}"`
    + `${tone.startsWith('--') ? ` style="--c:var(${tone})"` : ''}>${tone.startsWith('--') ? '<i></i>' : ''}${label} <strong>${span(value)}</strong></span>`).join('');
  const parts = timed.filter(([, , tone]) => tone.startsWith('--'));
  const bar = parts.length > 1 ? `<div class="lat-bar" aria-hidden="true">${parts.map(([, value, tone]) =>
    `<i style="flex:${Math.max(1, Math.round(value))};background:var(${tone})"></i>`).join('')}</div>` : '';
  return `<div class="lat">${chips}</div>${bar}`;
}

// Adds one line to the record. The newest line is at the bottom and stays in view unless you scrolled up.
export function log(e) {
  S.entries.push(e);
  S.outbox.push(e);         // also saved in the call's log file
  if (S.entries.length > 600) S.entries.shift();
  const d = describe(e), list = $('log'), item = document.createElement('li');
  item.className = `${d.cls || ''}${d.key ? ' key' : ''}`;
  item.innerHTML = `<time>${(e.t / 1000).toFixed(1)}s</time><span class="who">${icon(d.icon)}</span><div><b>${esc(d.title)}</b>`
    + `${d.quote ? `<q>${esc(d.quote)}</q>` : ''}${d.text ? `<p>${esc(d.text)}</p>` : ''}${latency(d.lat)}</div>`;
  if (d.play) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'ghost small play';
    button.textContent = 'Play the masked recording';
    button.onclick = () => emit('recording', d.play);
    item.lastChild.append(button);
  }
  if (e.cue) {
    const details = document.createElement('details');
    details.innerHTML = `<summary>all outputs</summary><pre>${esc(JSON.stringify(e.cue, null, 1))}</pre>`;
    item.lastChild.append(details);
  }
  const stick = list.scrollHeight - list.scrollTop - list.clientHeight < 80;
  list.append(item);
  while (list.children.length > 400) list.firstChild.remove();
  if (stick) list.scrollTop = list.scrollHeight;
  rows.set(e, item);
  refreshEmpty();
  return e;
}

export const note = (text) => log({ type: 'note', t: S.clock, text });

// Adds a remark to a line that is already shown, such as an agent reply that was cut short.
export function amend(e, remark, faded = false) {
  const item = rows.get(e);
  e.remark = remark;
  S.outbox.push({ type: 'amended', t: e.t, of: e.type, remark });
  if (!item) return;
  item.classList.toggle('faded', faded);
  let line = item.querySelector('p');
  if (!line) {
    line = document.createElement('p');
    item.querySelector('q').after(line);
  }
  line.textContent += `${line.textContent ? ' · ' : ''}${remark}`;
}

function fact(label, value) { return `<span>${esc(label)} <b>${esc(value)}</b></span>`; }

export function showCue(e) {
  const c = e.cue, policy = S.info ? S.info.config.policy : {}, over = e.type === 'overlap_read';
  $('cue_title').textContent = `${over ? 'over the agent' : 'at a pause'} · ${(e.t / 1000).toFixed(1)} s → ${ACTIONS[c.action] || c.action}`;
  const bars = (over ? OVER_AGENT : AT_PAUSE).filter(([key]) => typeof c[key] === 'number').map(([key, label, limit, tone]) => {
    const line = limit && typeof policy[limit] === 'number' ? policy[limit] : null;
    return `<div class="sig${line !== null && c[key] >= line ? ' on' : ''}"${tone ? ` style="--tone:var(${tone})"` : ''} `
      + `title="${key}${line === null ? '' : ` · compared with ${line}`}"><span>${esc(label)}</span><output>${c[key].toFixed(2)}</output>`
      + `<div class="bar"><b style="width:${Math.round(c[key] * 100)}%"></b>${line === null ? '' : `<i style="left:${line * 100}%"></i>`}</div></div>`;
  });
  const facts = [
    !over && typeof c.reply_after_ms === 'number' && fact('reply due at', ms(c.reply_after_ms)),
    c.outside_language_list && fact('Outside list', c.unrestricted_language),
    c.language && fact('language', `${c.language} (${prob(c.language_probability)})`),
    typeof c.speaking_rate === 'number' && fact('pace', `${c.speaking_rate.toFixed(1)} syllables/s`),
    typeof c.noise === 'number' && fact('noise', prob(c.noise)),
    typeof c.phone_line === 'number' && fact('phone line', prob(c.phone_line)),
    fact('read took', `${c.inference_ms} ms`)].filter(Boolean);
  $('cue').innerHTML = `${bars.join('')}<p class="facts">${facts.join('')}</p>`;
}

export function clearLog() {
  S.entries = [];
  $('log').innerHTML = '';
  refreshEmpty();
}

// [state, title, detail, how far the reply countdown has run (0 to 1)]
function stage() {
  const st = S.stats;
  if (S.starting) return ['working', 'Starting…', 'Loading the model and the microphone.', 0];
  if (!S.running) {
    return ['idle', 'Press to start', S.mode !== 'agent' ? 'Local only. Speak, pause mid-thought, then finish.'
      : ready() ? `Live call. Your transcript goes to ${writerName()}.` : keyHint(), 0];
  }
  if (S.playing) {
    return st.speaking ? ['overlap', "You're talking over the agent", 'The model is judging whether this is an interruption.', 0]
      : ['agent', 'Agent is speaking', 'Talk over it to test an interruption.', 0];
  }
  if (S.working) return ['working', S.working, 'The agent is preparing its answer.', 0];
  if (S.flash && performance.now() < S.flash.until) return [...S.flash.view, 0];
  if (st.speaking) return ['speech', "You're speaking", `${Math.max(0, (S.clock - S.spokeAt) / 1000).toFixed(1)} s`, 0];
  if (S.pause) {
    const silence = Math.max(0, S.clock - S.pause.ended), due = S.pause.deadline;
    return ['pause', 'Are you done?', due === null ? `${ms(silence)} of silence · asking the model`
      : `${ms(silence)} of silence · reply due at ${ms(due)}`, due ? Math.min(1, silence / due) : 0];
  }
  return ['listening', 'Listening', st.voiced ? 'Go ahead.' : 'Say something.', 0];
}


function health() {
  const st = S.stats, agent = S.mode === 'agent';
  const quiet = S.running && performance.now() - st.last > 1500;
  const silent = S.running && st.packets > 90 && st.peak < -70 && $('source').value !== 'sample';   // the test voice is silent until asked
  const slow = S.running && (st.trip > 150 || S.queue.length > 30);
  const off = (state) => (S.running ? state : 'idle');
  const list = [
    ['Console', S.server === 'connected' ? 'ok' : S.server === 'connecting' ? 'warn' : 'bad', S.server],
    ['Model', S.info ? 'ok' : 'warn', S.info ? `${S.info.model.label} · loaded in ${S.info.load_ms} ms` : 'not loaded yet'],
    ['Audio', off(quiet ? 'bad' : 'ok'), !S.running ? 'stopped' : quiet ? 'no audio is arriving' : `${st.packets} packets received`],
    ['Input level', off(silent ? 'bad' : 'ok'), !S.running ? 'stopped' : silent ? 'silent: check the microphone' : `peak ${st.peak.toFixed(0)} dB`],
    ['Voice detected', off(st.voiced ? 'ok' : 'warn'), st.voiced ? 'yes' : 'not yet'],
    ['Model reads', off(st.reads ? 'ok' : 'warn'), st.reads ? `${st.reads} · the last took ${st.inference} ms` : 'none yet: pause after speaking'],
    ['Round trip', off(slow ? 'warn' : 'ok'), S.running ? `${st.trip.toFixed(0)} ms · ${S.queue.length} packets waiting` : 'stopped'],
  ];
  list.push(['Session log', S.info && S.info.log ? 'ok' : 'warn', S.info && S.info.log ? S.info.log : 'not saved']);
  if (agent) {
    list.push(['Agent', S.agentError || !ready() ? 'bad' : 'ok', S.agentError || (ready() ? writerName() : keyHint())]);
  }
  let verdict = ['ok', 'Working'];
  if (S.server === 'not reachable') verdict = ['bad', 'Console not reachable'];
  else if (agent && (S.agentError || !ready())) verdict = ['bad', S.agentError ? 'Agent problem'
    : !S.keys.elevenlabs ? 'ElevenLabs key missing' : 'Set reply provider'];
  else if (!S.running) verdict = ['idle', S.info ? 'Ready' : 'Loading…'];
  else if (quiet) verdict = ['bad', 'No audio arriving'];
  else if (silent) verdict = ['bad', 'Input is silent'];
  else if (slow) verdict = ['warn', 'Running slow'];
  else if (!st.voiced) verdict = ['ok', 'Waiting for your voice'];
  else if (!st.reads) verdict = ['ok', 'Voice detected'];
  if (shown.health !== verdict.join()) {
    shown.health = verdict.join();
    $('health').className = `health ${verdict[0]}`;
    $('health').setAttribute('aria-label', `Status: ${verdict[1]}. Show the checks.`);
    $('health_text').textContent = verdict[1];
  }
  if (!$('checks_panel').hidden) {
    $('checks').innerHTML = list.map(([name, state, text]) => `<li><span class="mark ${state}">${icon(state === 'ok' ? 'check'
      : state === 'idle' ? 'dot' : 'alert')}</span><div><b>${name}</b> <span>${esc(text)}</span></div></li>`).join('');
  }
}

function colors() {
  if (!palette) {
    const css = getComputedStyle(document.documentElement);
    palette = Object.fromEntries(['you', 'agent', 'read', 'ok', 'bad', 'ink', 'faint'].map((name) => [name, css.getPropertyValue(`--${name}`).trim()]));
  }
  return palette;
}

function timeline() {
  const canvas = $('timeline'), w = canvas.clientWidth, h = HEIGHT, ratio = window.devicePixelRatio || 1;
  if (!w) return;
  if (canvas.width !== Math.round(w * ratio)) { canvas.width = Math.round(w * ratio); canvas.height = Math.round(h * ratio); }
  const g = canvas.getContext('2d'), c = colors(), top = 12, bottom = h - 18;
  g.setTransform(ratio, 0, 0, ratio, 0, 0);
  g.clearRect(0, 0, w, h);
  const x = (t) => w - (S.clock - t) / SPAN * w, y = (value) => bottom - value * (bottom - top - 2), step = w * PACKET_MS / SPAN + 1;
  while (S.frames.length && S.frames[0][0] < S.clock - SPAN) S.frames.shift();
  while (S.marks.length && S.marks[0].t < S.clock - SPAN) S.marks.shift();
  g.font = '11px ui-monospace, Menlo, monospace';
  g.textBaseline = 'bottom';
  g.fillStyle = c.faint;
  [[0, 'now', 'right'], [5, '5 s ago', 'center'], [10, '10 s ago', 'center'], [15, '15 s ago', 'left']].forEach(([seconds, label, align]) => {
    g.textAlign = align;
    g.fillText(label, Math.min(w - 4, Math.max(4, w - seconds / 15 * w)), h - 3);
  });
  for (const [t, , , speaking, agent] of S.frames) {
    if (speaking) { g.globalAlpha = 0.22; g.fillStyle = c.you; g.fillRect(x(t) - step, top, step, bottom - top); }
    if (agent) { g.globalAlpha = 0.95; g.fillStyle = c.agent; g.fillRect(x(t) - step, 3, step, 5); }
  }
  g.globalAlpha = 1; g.strokeStyle = c.ink; g.lineWidth = 1.5; g.lineJoin = 'round';
  g.beginPath();
  S.frames.forEach(([t, p], i) => (i ? g.lineTo(x(t), y(p)) : g.moveTo(x(t), y(p))));
  g.stroke();
  for (const mark of S.marks) {
    if (mark.kind === 'read') {
      g.fillStyle = c.read;
      g.beginPath(); g.arc(x(mark.t), y(mark.y), 4, 0, 2 * Math.PI); g.fill();
    } else {
      g.fillStyle = mark.kind === 'reply' ? c.ok : c.bad;
      g.fillRect(x(mark.t) - 1.5, top, 3, bottom - top);
    }
  }
}

function put(id, text) {   // writes only when the text changed, so nothing is laid out again for no reason
  if (shown[id] !== text) { shown[id] = text; $(id).textContent = text; }
}

function draw(time) {
  const st = S.stats, [state, title, detail, progress] = stage(), box = $('stage');
  if (shown.state !== state) { shown.state = state; box.dataset.state = state; }
  put('state_title', title);
  put('state_detail', detail);
  box.style.setProperty('--progress', progress.toFixed(3));
  box.style.setProperty('--level', (S.running ? Math.max(0, Math.min(1, (st.level + 55) / 45)) : 0).toFixed(2));
  put('stat_reply', st.replies ? ms(st.waited) : '–');
  const agent = S.mode === 'agent';
  put('stat_b_label', agent ? 'Answer time' : 'Model read');
  put('stat_b', agent ? (st.answer ? span(st.answer) : '–') : st.reads ? `${Math.round(st.inference)} ms` : '–');
  put('stat_c_label', agent ? 'Model read' : 'Good waits');
  $('stat_c_box').dataset.tip = agent ? 'Cuewise inference only' : 'Pauses where you continued speaking';
  put('stat_held', agent ? (st.reads ? ms(st.inference) : '–') : String(st.held));
  put('stat_d_label', agent ? 'Interruptions' : 'Cut-ins');
  put('stat_d', String(agent ? st.interrupts : st.cutins));
  timeline();
  if (time - checkedAt > 250) { checkedAt = time; health(); }
  requestAnimationFrame(draw);
}

export function initView() {
  const theme = () => document.documentElement.dataset.theme;
  const paint = () => { palette = null; $('theme_icon').setAttribute('href', theme() === 'dark' ? '#i-sun' : '#i-moon'); };
  $('theme').onclick = () => {
    document.documentElement.dataset.theme = theme() === 'dark' ? 'light' : 'dark';
    try { localStorage.setItem('cuewise-theme', theme()); } catch { /* storage is off */ }
    paint();
  };
  paint();
  const filter = (all) => {
    $('log').classList.toggle('key', !all);
    $('show_all').setAttribute('aria-pressed', String(all));
    $('show_key').setAttribute('aria-pressed', String(!all));
    refreshEmpty();
    $('log').scrollTop = $('log').scrollHeight;
  };
  refreshEmpty();
  $('show_all').onclick = () => filter(true);
  $('show_key').onclick = () => filter(false);
  $('clear').onclick = clearLog;
  $('copy').onclick = async () => {
    try {
      await navigator.clipboard.writeText(JSON.stringify(S.entries, null, 1));
      toast(`Copied ${S.entries.length} events`);
    } catch { toast('The browser blocked clipboard access.'); }
  };
  const panel = (open) => {
    $('checks_panel').hidden = !open;
    $('health').setAttribute('aria-expanded', String(open));
    checkedAt = 0;
  };
  $('health').onclick = (event) => { event.stopPropagation(); panel($('checks_panel').hidden); };
  document.addEventListener('click', (event) => { if (!$('checks_panel').contains(event.target)) panel(false); });
  document.addEventListener('keydown', (event) => { if (event.key === 'Escape') panel(false); });
  requestAnimationFrame(draw);
}
