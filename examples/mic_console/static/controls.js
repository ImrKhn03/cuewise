// The page's own controls in place of the browser's: dropdowns, suggestion lists, number steppers, sliders and tooltips.
// Each one keeps the original element as the value the rest of the page reads and listens to, so no other code changes.
import { esc } from './core.js';

const CHEVRON = '<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M7 10l5 5 5-5"/></svg>';
let open = null, count = 0;

const fire = (element, ...names) => names.forEach((name) => element.dispatchEvent(new Event(name, { bubbles: true })));

// Puts a floating list under its anchor, or above it when there is more room there.
function place(list, anchor) {
  const box = anchor.getBoundingClientRect(), below = innerHeight - box.bottom - 12, above = box.top - 12;
  const up = below < Math.min(list.scrollHeight, 180) && above > below;
  list.style.maxHeight = `${Math.max(120, Math.min(320, up ? above : below))}px`;
  list.style.minWidth = `${box.width}px`;
  list.style.left = `${Math.max(8, Math.min(box.left, innerWidth - list.offsetWidth - 8))}px`;
  list.style.top = up ? '' : `${box.bottom + 4}px`;
  list.style.bottom = up ? `${innerHeight - box.top + 4}px` : '';
}

function close() {
  if (!open) return;
  open.list.hidden = true;
  open.anchor.setAttribute('aria-expanded', 'false');
  open.anchor.removeAttribute('aria-activedescendant');
  open = null;
}

// A floating list of choices: `items` are {value, label, note}. `pick(value)` is called with the chosen one.
function popup(anchor, pick) {
  const list = document.createElement('ul');
  list.className = 'dd-list';
  list.id = `dd-${++count}`;
  list.setAttribute('role', 'listbox');
  list.hidden = true;
  document.body.append(list);
  anchor.setAttribute('aria-controls', list.id);
  anchor.setAttribute('aria-expanded', 'false');
  let items = [], active = -1;
  const mark = (index) => {
    active = index;
    [...list.children].forEach((row, i) => row.classList.toggle('active', i === index));
    if (index < 0) return anchor.removeAttribute('aria-activedescendant');
    anchor.setAttribute('aria-activedescendant', list.children[index].id);
    return list.children[index].scrollIntoView({ block: 'nearest' });
  };
  list.addEventListener('mousedown', (event) => event.preventDefault());      // the anchor keeps the focus
  list.addEventListener('click', (event) => {
    const row = event.target.closest('li[data-index]');
    if (row && !row.hasAttribute('aria-disabled')) { close(); pick(items[Number(row.dataset.index)].value); }
  });
  return {
    list,
    get shown() { return open && open.list === list; },
    show(next, chosen) {
      items = next;
      list.innerHTML = items.map((item, i) => `<li role="option" id="${list.id}-${i}" data-index="${i}"`
        + ` aria-selected="${item.value === chosen}"${item.disabled ? ' aria-disabled="true"' : ''}>`
        + `<span>${esc(item.label)}</span>${item.note ? `<small>${esc(item.note)}</small>` : ''}</li>`).join('')
        || '<li class="none" aria-disabled="true">Nothing to choose from</li>';
      if (!this.shown) close();
      open = { list, anchor };
      list.hidden = false;
      anchor.setAttribute('aria-expanded', 'true');
      place(list, anchor);
      mark(items.findIndex((item) => item.value === chosen));
    },
    move(by) {
      if (!items.length) return;
      let next = active;
      for (let i = 0; i < items.length; i++) {
        next = (next + by + items.length) % items.length;
        if (!items[next].disabled) break;
      }
      mark(next);
    },
    edge(last) { mark(last ? items.length - 1 : 0); },
    seek(text) {
      const found = items.findIndex((item) => !item.disabled && item.label.toLowerCase().startsWith(text));
      if (found >= 0) mark(found);
    },
    choose() {
      if (active < 0 || !items[active] || items[active].disabled) return false;
      const value = items[active].value;
      close();
      pick(value);
      return true;
    },
  };
}

// A dropdown drawn by the page. The <select> stays in the page, hidden, as the value.
function dropdown(select) {
  const wrap = document.createElement('span'), button = document.createElement('button');
  wrap.className = `dd ${select.className}`.trim();
  button.type = 'button';
  button.className = 'dd-button';
  button.setAttribute('role', 'combobox');
  button.setAttribute('aria-haspopup', 'listbox');
  const label = select.closest('label'), name = label && label.querySelector('.field-name');
  button.setAttribute('aria-label', select.getAttribute('aria-label') || (name ? name.firstChild.textContent.trim() : 'Choose'));
  button.innerHTML = `<span class="dd-value"></span>${CHEVRON}`;
  wrap.append(button);
  select.before(wrap);
  select.hidden = true;
  // A click on the field's name or help text must not open the list.
  if (label) label.addEventListener('click', (event) => { if (!wrap.contains(event.target)) event.preventDefault(); });
  const own = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value');
  const options = () => [...select.options].map((o) => ({ value: o.value, label: o.textContent, disabled: o.disabled }));
  const sync = () => {
    const chosen = select.selectedOptions[0];
    button.firstChild.textContent = chosen ? chosen.textContent : '';
    button.disabled = select.disabled;
  };
  const menu = popup(button, (value) => {
    if (value === select.value) return;
    own.set.call(select, value);
    sync();
    fire(select, 'input', 'change');
  });
  // Code that sets select.value, fills its options or disables it shows up in the button at once.
  Object.defineProperty(select, 'value', { configurable: true, get() { return own.get.call(this); },
    set(value) { own.set.call(this, value); sync(); } });
  new MutationObserver(sync).observe(select, { childList: true, subtree: true, attributes: true, characterData: true });
  select.addEventListener('change', sync);
  button.addEventListener('click', () => (menu.shown ? close() : menu.show(options(), select.value)));
  let typed = '', typedAt = 0;
  button.addEventListener('keydown', (event) => {
    const key = event.key, shown = menu.shown;
    if (key === 'Escape' && shown) { event.stopPropagation(); close(); return; }
    if (key === 'Tab') { if (shown) menu.choose(); return; }
    if (key === 'ArrowDown' || key === 'ArrowUp') {
      event.preventDefault();
      if (shown) menu.move(key === 'ArrowDown' ? 1 : -1); else menu.show(options(), select.value);
    } else if ((key === 'Home' || key === 'End') && shown) {
      event.preventDefault();
      menu.edge(key === 'End');
    } else if ((key === 'Enter' || key === ' ') && shown) {
      event.preventDefault();
      menu.choose();
    } else if (key.length === 1 && key !== ' ') {
      typed = (performance.now() - typedAt < 700 ? typed : '') + key.toLowerCase();
      typedAt = performance.now();
      if (!shown) menu.show(options(), select.value);
      menu.seek(typed);
    }
  });
  button.addEventListener('blur', () => { if (menu.shown) close(); });
  sync();
}

// Suggestions under a text field, taken from its <datalist>, which the browser no longer draws.
function suggest(input) {
  const source = document.getElementById(input.dataset.suggest);
  input.setAttribute('role', 'combobox');
  input.setAttribute('aria-autocomplete', 'list');
  const menu = popup(input, (value) => { input.value = value; fire(input, 'input', 'change'); });
  const matching = (all) => {
    const typed = input.value.trim().toLowerCase();
    const items = [...source.options].map((o) => ({ value: o.value, label: o.value, note: o.textContent !== o.value ? o.textContent : '' }));
    return all ? items : items.filter((item) => `${item.label} ${item.note}`.toLowerCase().includes(typed));
  };
  const show = (all) => { const items = matching(all); if (items.length) menu.show(items, input.value); else close(); };
  input.addEventListener('focus', () => show(true));
  input.addEventListener('click', () => { if (!menu.shown) show(true); });
  input.addEventListener('input', () => show(false));
  input.addEventListener('blur', () => { if (menu.shown) close(); });
  input.addEventListener('keydown', (event) => {
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault();
      if (menu.shown) menu.move(event.key === 'ArrowDown' ? 1 : -1); else show(true);
    } else if (event.key === 'Enter' && menu.shown) {
      if (menu.choose()) event.preventDefault();
    } else if (event.key === 'Escape' && menu.shown) {
      event.stopPropagation();
      close();
    }
  });
}

// A number field with the page's own up and down buttons. The arrow keys step it too.
function stepper(input) {
  const wrap = document.createElement('span'), low = Number(input.dataset.min), high = Number(input.dataset.max);
  const step = Number(input.dataset.step) || 1, places = (String(step).split('.')[1] || '').length;
  wrap.className = 'num';
  input.before(wrap);
  wrap.append(input);
  const move = (by) => {
    if (input.disabled) return;
    const now = Number(input.value), next = (Number.isFinite(now) && input.value.trim() !== '' ? now : low) + by * step;
    input.value = String(Number(Math.min(high, Math.max(low, next)).toFixed(places)));
    fire(input, 'input', 'change');
  };
  for (const [by, label, path] of [[1, 'Increase', 'M7 14l5-5 5 5'], [-1, 'Decrease', 'M7 10l5 5 5-5']]) {
    const button = document.createElement('button');
    button.type = 'button';
    button.tabIndex = -1;
    button.setAttribute('aria-label', label);
    button.innerHTML = `<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="${path}"/></svg>`;
    button.addEventListener('click', () => move(by));
    wrap.append(button);
  }
  input.addEventListener('keydown', (event) => {
    if (event.key !== 'ArrowUp' && event.key !== 'ArrowDown') return;
    event.preventDefault();
    move(event.key === 'ArrowUp' ? 1 : -1);
  });
}

// A slider's filled part follows its value, including when code sets it.
function slider(range) {
  const own = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value');
  const paint = () => {
    const low = Number(range.min || 0), high = Number(range.max || 100);
    range.style.setProperty('--fill', `${((Number(own.get.call(range)) - low) / (high - low || 1)) * 100}%`);
  };
  Object.defineProperty(range, 'value', { configurable: true, get() { return own.get.call(this); },
    set(value) { own.set.call(this, value); paint(); } });
  range.addEventListener('input', paint);
  paint();
}

function tooltips() {
  const tip = document.createElement('div');
  tip.className = 'tip';
  tip.setAttribute('role', 'tooltip');
  tip.hidden = true;
  document.body.append(tip);
  let timer = 0;
  const hide = () => { clearTimeout(timer); tip.hidden = true; };
  const show = (target) => {
    clearTimeout(timer);
    timer = setTimeout(() => {
      tip.textContent = target.dataset.tip;
      tip.hidden = false;
      const box = target.getBoundingClientRect(), below = box.bottom + tip.offsetHeight + 12 < innerHeight;
      tip.style.left = `${Math.max(8, Math.min(box.left + box.width / 2 - tip.offsetWidth / 2, innerWidth - tip.offsetWidth - 8))}px`;
      tip.style.top = `${below ? box.bottom + 8 : box.top - tip.offsetHeight - 8}px`;
    }, 350);
  };
  for (const [name, handler] of [['mouseover', show], ['focusin', show]]) {
    document.addEventListener(name, (event) => {
      const target = event.target.closest && event.target.closest('[data-tip]');
      if (target) handler(target);
    });
  }
  for (const name of ['mouseout', 'focusout', 'mousedown', 'keydown']) document.addEventListener(name, hide);
}

// Turns every browser control under `root` into the page's own. Safe to call again after new fields are added.
export function enhance(root = document) {
  const fresh = (selector) => [...root.querySelectorAll(selector)].filter((element) => {
    const done = element.dataset.own;
    element.dataset.own = '1';
    return !done;
  });
  fresh('select').forEach(dropdown);
  fresh('input[data-suggest]').forEach(suggest);
  fresh('input[data-step]').forEach(stepper);
  fresh('input[type="range"]').forEach(slider);
  fresh('input[type="checkbox"]').forEach((box) => box.setAttribute('role', 'switch'));
}

export function initControls() {
  tooltips();
  document.addEventListener('mousedown', (event) => {
    if (open && !open.list.contains(event.target) && !open.anchor.contains(event.target)) close();
  });
  addEventListener('resize', close);
  // Only a scroll that moves the field closes its list: the record scrolling by itself during a call does not.
  document.addEventListener('scroll', (event) => { if (open && event.target.contains(open.anchor)) close(); }, true);
}
