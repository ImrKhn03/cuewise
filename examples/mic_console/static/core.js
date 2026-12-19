// Shared by every part of the page: the live state, small helpers and the calls to the local server.
export const $ = (id) => document.getElementById(id);
export const esc = (text) => String(text).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
export const ms = (value) => `${Math.round(value)} ms`;
export const span = (value) => (value >= 1000 ? `${(value / 1000).toFixed(1)} s` : `${Math.round(value)} ms`);
export const prob = (value) => (value === undefined || value === null ? 'n/a' : value.toFixed(2));
export const icon = (name) => `<svg class="icon" aria-hidden="true"><use href="#i-${name}"/></svg>`;

export const fresh = () => ({ packets: 0, reads: 0, replies: 0, held: 0, interrupts: 0, cutins: 0, voiced: false, trip: 0,
  inference: 0, waited: 0, answer: 0, level: -90, peak: -90, speaking: false, last: 0 });

// One object holds what the page knows right now. Every module reads it; app.js and talk.js write it.
export const S = {
  info: null, sid: null, mode: 'observe', running: false, starting: false, server: 'connecting',
  clock: 0, base: 0, frames: [], marks: [], entries: [], queue: [], outbox: [],
  pause: null, flash: null, replied: null, over: null, spokeAt: 0, playing: false, floor: false, working: null, agentError: null,
  audio: null, stats: fresh(), keys: { elevenlabs: false, gemini: false, openai: false, vertex: false }, defaults: null,
};

const listeners = {};
export const on = (name, handler) => { (listeners[name] ||= []).push(handler); };
export const emit = (name, detail) => (listeners[name] || []).map((handler) => handler(detail));

// A call to the local server. A body makes it a POST. An answer that is not OK becomes an Error with its status.
export async function api(path, body, signal) {
  const binary = body instanceof Uint8Array;
  const init = body === undefined ? { signal } : { method: 'POST', signal, body: binary ? body : JSON.stringify(body),
    headers: { 'Content-Type': binary ? 'application/octet-stream' : 'application/json' } };
  let response;
  try {
    response = await fetch(path, init);
  } catch (error) {
    if (error.name !== 'AbortError') S.server = 'not reachable';
    throw error;
  }
  S.server = 'connected';
  if (!response.ok) {
    const detail = await response.json().catch(() => ({}));
    const failure = new Error(detail.error || `The server answered ${response.status}`);
    failure.status = response.status;
    throw failure;
  }
  return response;
}

export const post = async (path, body, signal) => (await api(path, body ?? {}, signal)).json();

export function showError(message) {
  $('error').textContent = message;
  $('error').hidden = false;
}

export function clearError() { $('error').hidden = true; }

let toastTimer = 0;
export function toast(text) {
  $('toast').textContent = text;
  $('toast').hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { $('toast').hidden = true; }, 2600);
}

// Choices that are not secrets (mode, agent wording, microphone switches) are kept in this browser. Keys never are.
const KEPT = 'cuewise-console';
export const kept = {
  all() {
    try { return JSON.parse(localStorage.getItem(KEPT)) || {}; } catch { return {}; }
  },
  get(name, fallback) {
    const value = this.all()[name];
    return value === undefined ? fallback : value;
  },
  set(name, value) {
    try { localStorage.setItem(KEPT, JSON.stringify({ ...this.all(), [name]: value })); } catch { /* storage is off */ }
  },
};
