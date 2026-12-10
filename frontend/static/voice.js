const RATE = 24000, FRAME = 480;  // 20 ms of 24 kHz PCM16, matching the server

const worklets = `
class Capture extends AudioWorkletProcessor {
  constructor() { super(); this.step = sampleRate / ${RATE}; this.pos = 0; this.prev = 0; this.buf = new Int16Array(${FRAME}); this.n = 0; this.level = 0; }
  process(inputs) {
    const ch = inputs[0][0];
    if (!ch) return true;
    for (let i = 0; i < ch.length; i++) this.level = Math.max(this.level * 0.999, Math.abs(ch[i]));
    while (this.pos < ch.length) {
      const i = Math.floor(this.pos), f = this.pos - i;
      const a = i === 0 ? this.prev : ch[i - 1], b = ch[i];
      const s = Math.max(-1, Math.min(1, a + (b - a) * f));
      this.buf[this.n++] = s * 32767;
      if (this.n === ${FRAME}) { this.port.postMessage({ pcm: this.buf.buffer, level: this.level }, [this.buf.buffer]); this.buf = new Int16Array(${FRAME}); this.n = 0; }
      this.pos += this.step;
    }
    this.pos -= ch.length; this.prev = ch[ch.length - 1];
    return true;
  }
}
class Playback extends AudioWorkletProcessor {
  constructor() {
    super(); this.q = []; this.cur = null; this.idx = 0; this.frac = 0; this.step = ${RATE} / sampleRate; this.queued = 0;
    this.port.onmessage = (e) => {
      const s = new Int16Array(e.data), f = new Float32Array(s.length);
      for (let i = 0; i < s.length; i++) f[i] = s[i] / 32768;
      this.q.push(f); this.queued += f.length;
      while (this.queued > ${RATE} * 0.4 && this.q.length > 1) this.queued -= this.q.shift().length;
    };
  }
  next() { if (this.cur && this.idx < this.cur.length) return this.cur[this.idx++];
           this.cur = this.q.shift() || null; this.idx = 0; if (!this.cur) return 0; this.queued -= this.cur.length; return this.cur[this.idx++]; }
  process(_, outputs) {
    const out = outputs[0][0];
    for (let i = 0; i < out.length; i++) {
      this.frac += this.step;
      while (this.frac >= 1) { this.last = this.next(); this.frac -= 1; }
      out[i] = this.last || 0;
    }
    return true;
  }
}
registerProcessor('capture', Capture);
registerProcessor('playback', Playback);
`;

const $ = (id) => document.getElementById(id);
const NAMES = { cascade: 'Cascade', live: 'Live' };
let ctx, ws, stream, inCall = false;

async function api(path, opts = {}) {
  const r = await fetch(path, { headers: { 'Content-Type': 'application/json' }, ...opts });
  if (r.status === 401) { location.href = '/login'; throw new Error('signed out'); }
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || 'Something went wrong.');
  return data;
}

function callLabel(text) { $('call').querySelector('span').textContent = text; }

function setStatus(text, err) { $('status').textContent = text; $('status').className = err ? 'err' : 'muted'; }

function el(tag, text, cls) { const e = document.createElement(tag); if (text) e.textContent = text; if (cls) e.className = cls; return e; }

// ---------------------------------------------------------------- account, memory and history
async function loadMe() {
  const me = await api('/api/me');
  $('who').textContent = me.name;
  $('avatar').textContent = (me.name || '?').trim().charAt(0).toUpperCase();
  for (const m of ['cascade', 'live']) $(`left-${m}`).textContent = `${Math.floor(me.minutes_left_today[m])} min left today`;
}

function renderMemory(mem) {
  $('notes').innerHTML = '';
  if (!mem.notes.length) $('notes').appendChild(el('li', 'Nothing yet. Tell the agent "Remember…" during a call.', 'muted'));
  for (const n of mem.notes) {
    const li = el('li'); li.appendChild(el('span', n.text));
    const b = el('button', 'Forget', 'link');
    b.onclick = async () => renderMemory(await api(`/api/memories/${n.id}`, { method: 'DELETE' }));
    li.appendChild(b); $('notes').appendChild(li);
  }
  $('topics').innerHTML = '';
  if (!mem.topics.length) $('topics').appendChild(el('span', 'None yet.', 'muted'));
  for (const t of mem.topics) $('topics').appendChild(el('span', t.text, 'chip'));
}

async function loadMemory() { renderMemory(await api('/api/memories')); }

const money = (x) => x == null ? '–' : '$' + Number(x).toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const shares = (n) => `${Number(n).toLocaleString('en-US')} share${n === 1 ? '' : 's'}`;
const ORDER_WORDS = { filled: 'done', open: 'waiting for price', needs_confirmation: 'waiting for your yes',
  cancelled: 'cancelled', not_confirmed: 'not placed', rejected: 'not possible' };

function renderAccount(a) {
  $('total').textContent = money(a.total); $('cash').textContent = money(a.cash);
  const list = (id, items, empty, row) => {
    $(id).innerHTML = '';
    if (!items.length) $(id).appendChild(el('li', empty, 'muted'));
    for (const it of items) $(id).appendChild(row(it));
  };
  list('holdings', a.holdings, 'No shares yet, all cash.', (h) => {
    const li = el('li'), left = el('span');
    left.appendChild(el('span', h.ticker, 'tick')); left.appendChild(el('span', shares(h.shares), 'muted')); li.appendChild(left);
    const g = h.gain_pct == null ? '' : ` (${h.gain_pct >= 0 ? '+' : ''}${h.gain_pct.toFixed(1)}%)`;
    li.appendChild(el('span', money(h.value) + g, h.gain_pct > 0 ? 'up' : h.gain_pct < 0 ? 'down' : 'muted'));
    return li;
  });
  list('orders', a.orders.slice(0, 5), 'No orders yet.', (o) => {
    const li = el('li');
    const at = o.fill_price ? ` at ${money(o.fill_price)}` : o.limit_price ? ` at ${money(o.limit_price)} or better` : '';
    const left = el('span'); left.appendChild(el('span', o.ticker, 'tick'));
    left.appendChild(el('span', `${o.side === 'buy' ? 'Buy' : 'Sell'} ${Number(o.quantity).toLocaleString('en-US')}${at}`)); li.appendChild(left);
    li.appendChild(el('span', ORDER_WORDS[o.status] || o.status, o.status === 'filled' ? 'st up' : 'st'));
    return li;
  });
  $('watch').innerHTML = '';
  if (!a.watchlist.length) $('watch').appendChild(el('span', 'Nothing yet.', 'muted'));
  for (const t of a.watchlist) $('watch').appendChild(el('span', t, 'chip'));
  list('alerts', a.alerts, 'None yet.', (x) => el('li', `Tell me if ${x.ticker} ${x.direction === 'below' ? 'drops below' : 'rises above'} ${money(x.price)}`));
}

async function loadAccount() { renderAccount(await api('/api/account')); }

$('reset').onclick = async () => {
  if (!confirm('Clear your portfolio and start again with $100,000?')) return;
  renderAccount(await api('/api/account', { method: 'POST', body: JSON.stringify({ action: 'reset' }) }));
};

function when(iso) {
  return new Date(iso).toLocaleString(undefined, { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' });
}

async function loadCalls() {
  const { calls } = await api('/api/calls');
  $('calls').innerHTML = '';
  if (!calls.length) $('calls').appendChild(el('li', 'No calls yet.', 'muted'));
  for (const c of calls) {
    const li = el('li');
    li.appendChild(el('span', `${NAMES[c.mode] || c.mode} · ${when(c.started_at)}${c.topics.length ? ' · ' + c.topics.join(', ') : ''}`));
    li.appendChild(el('span', `${Math.max(1, Math.round(c.seconds / 60))} min`, 'muted'));
    $('calls').appendChild(li);
  }
}

$('add').onsubmit = async (e) => {
  e.preventDefault();
  const text = $('note').value.trim();
  if (!text) return;
  try { renderMemory(await api('/api/memories', { method: 'POST', body: JSON.stringify({ text }) })); $('note').value = ''; }
  catch (err) { alert(err.message); }
};

$('logout').onclick = async () => { await fetch('/api/logout', { method: 'POST' }); location.href = '/login'; };

// ---------------------------------------------------------------- the call
function renderLog(events) {
  // Live speaks in small word pieces; join pieces that arrive close together into one line.
  const lines = [];
  let last = null;
  for (const e of events) {
    if (e.kind === 'live' && last && last.kind === 'live' && e.t_ms - last.end < 1500) { last.text += e.text; last.end = e.t_ms; continue; }
    last = { kind: e.kind, text: e.kind === 'live' ? e.text.trimStart() : e.text, end: e.t_ms };
    lines.push(last);
  }
  $('log').innerHTML = '';
  if (!lines.length) $('log').appendChild(el('p', 'Listening…', 'empty'));
  for (const l of lines) $('log').appendChild(el('p', l.text));
  $('log').scrollTop = $('log').scrollHeight;
}

async function start() {
  const mode = document.querySelector('input[name=mode]:checked').value;
  $('call').disabled = true;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 } });
  } catch (e) {
    setStatus('Please allow the microphone to talk to the agent.', true); $('call').disabled = false; return;
  }
  ctx = new AudioContext({ latencyHint: 'interactive' });
  await ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([worklets], { type: 'application/javascript' })));
  const capture = new AudioWorkletNode(ctx, 'capture');
  const playback = new AudioWorkletNode(ctx, 'playback', { outputChannelCount: [1] });
  ctx.createMediaStreamSource(stream).connect(capture);
  playback.connect(ctx.destination);

  $('log').innerHTML = '';
  $('log').appendChild(el('p', 'Connecting…', 'empty'));
  inCall = true;
  document.body.dataset.state = 'connecting';
  ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws?mode=${mode}`);
  ws.binaryType = 'arraybuffer';
  let ready = false;
  capture.port.onmessage = (e) => {
    $('mic').style.width = Math.min(100, e.data.level * 300) + '%';
    $('orb').style.setProperty('--lvl', Math.min(1, e.data.level * 3).toFixed(3));
    if (ready && ws.readyState === 1) ws.send(e.data.pcm);
  };
  ws.onopen = () => {
    setStatus('Connecting… one moment before you speak.');
    callLabel('End call'); $('call').className = 'primary stop'; $('call').disabled = false; $('call').onclick = stop;
  };
  ws.onmessage = (e) => {
    if (typeof e.data !== 'string') { playback.port.postMessage(e.data, [e.data]); return; }
    const m = JSON.parse(e.data);
    if (m.type === 'ready') { ready = true; document.body.dataset.state = 'listening'; setStatus(`${NAMES[mode]} is listening. Go ahead.`); }
    else if (m.type === 'text') { renderLog(m.log); if (!accountTimer) accountTimer = setTimeout(() => { accountTimer = null; loadAccount(); }, 1500); }
    else if (m.type === 'status') { if (ready) document.body.dataset.state = m.busy ? 'thinking' : 'listening'; setStatus(`${NAMES[mode]} · ${Math.floor(m.t_ms / 60000)}:${String(Math.floor(m.t_ms / 1000) % 60).padStart(2, '0')} · ${m.busy ? 'thinking…' : 'listening'}`); }
    else if (m.type === 'error') setStatus(m.message, true);
    else if (m.type === 'ended') setStatus(m.reason === 'time limit reached' ? 'Call ended: time limit reached.' : 'Call ended.');
  };
  ws.onclose = () => cleanup();
  ws.onerror = () => setStatus('Lost the connection to the server.', true);
}

function cleanup() {
  if (stream) stream.getTracks().forEach((t) => t.stop());
  if (ctx) ctx.close();
  stream = ctx = null; $('mic').style.width = '0'; $('orb').style.setProperty('--lvl', 0);
  delete document.body.dataset.state;
  callLabel('Start call'); $('call').className = 'primary'; $('call').disabled = false; $('call').onclick = start;
  if (inCall) {
    inCall = false;
    // the server saves what was discussed when the call closes
    setTimeout(() => { loadMemory(); loadCalls(); loadMe(); loadAccount(); }, 800);
  }
}

function stop() {
  if (ws) ws.close();
  cleanup();
  if ($('status').className !== 'err') setStatus('Call ended.');
}

$('call').onclick = start;
let accountTimer = null;
loadMe(); loadMemory(); loadCalls(); loadAccount();
