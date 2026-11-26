/* Axle Stage-1 workflow — UI/UX mock. Everything is simulated client-side. */
(() => {
'use strict';

/* ---------------------------------------------------------------- data */
const STEPS = [
  { id: 'upload',  g: 'Data',            t: 'Upload Data' },
  { id: 'prep',    g: 'Preprocessing',   t: 'H5 / PT Conversion' },
  { id: 'script',  g: 'Model Training',  t: 'Script & Arguments' },
  { id: 'sweep',   g: 'Model Training',  t: 'Parametrize' },
  { id: 'launch',  g: 'Model Training',  t: 'Launch & Schedule' },
  { id: 'runs',    g: 'Runs',            t: 'Run Monitor' },
  { id: 'results', g: 'Post Processing', t: 'Results & Compare' },
  { id: 'report',  g: 'Post Processing', t: 'Report' },
];

const EXISTING_DIRS = [
  ['LearningData1', 'VTK', 1, 3], ['fine_mesh_9_subset', 'VTU_MULTI', 10, 7],
  ['cleanroom_new', 'NPZ', 90, 7], ['rust_vtu_rs', 'VTU', 1, 6],
];
const SAMPLE_FIELDS = [
  ['x', 'in'], ['y', 'in'], ['z', 'in'], ['inlet_velocity', 'in'], ['heat_load', 'in'],
  ['velocity', 'out'], ['temperature', 'out'], ['pressure', 'out'], ['cell_id', 'skip'],
];

const SAMPLE_SCRIPT = `import argparse

def get_args():
    parser = argparse.ArgumentParser(description="Train a neural PDE surrogate")
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Path to the preprocessed PT dataset")
    parser.add_argument("--model", type=str, default="transolver",
                        choices=["transolver", "fno", "unet", "gnot"],
                        help="Model architecture")

    arch = parser.add_argument_group("architecture")
    arch.add_argument("--n_layers", type=int, default=8, help="Number of blocks")
    arch.add_argument("--n_hidden", type=int, default=256, help="Hidden width")
    arch.add_argument("--n_head", type=int, default=8)
    arch.add_argument("--dropout", type=float, default=0.0)
    arch.add_argument("--slice_num", type=int, default=32,
                      help="Physics-attention slices (Transolver only)")

    opt = parser.add_argument_group("optimisation")
    opt.add_argument("--lr", type=float, default=1e-3, help="Peak learning rate")
    opt.add_argument("--batch_size", type=int, default=8)
    opt.add_argument("--epochs", type=int, default=200)
    opt.add_argument("--optimizer", default="adamw", choices=["adam", "adamw", "sgd"])
    opt.add_argument("--scheduler", default="cosine",
                     choices=["cosine", "onecycle", "step", "none"])
    opt.add_argument("--weight_decay", type=float, default=1e-5)

    parser.add_argument("--noise_level", type=float, default=0.01,
                        help="Gaussian noise augmentation, fraction of feature std")
    parser.add_argument("--residual", action="store_true",
                        help="Predict per-step delta instead of absolute state")
    parser.add_argument("--use_amp", action="store_true", help="Mixed precision")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()
`;

const COLORS = ['#f5b83d', '#6c8cff', '#4cc66a', '#e5534b', '#c678dd', '#56b6c2',
  '#d19a66', '#98c379', '#e06c75', '#61afef', '#be5046', '#a3a3ff'];

const fresh = () => ({
  step: 0, visited: { 0: true },
  files: [], dataset: null,
  prep: { h5: 0, pt: 0, running: false, norm: 'zscore', dtype: 'float32' },
  scriptSrc: SAMPLE_SCRIPT, scriptTab: 'paste', args: [],
  seeds: 1, strategy: 'grid', randomN: 8,
  sched: { mode: 'now', at: tomorrowAt(2), recur: 'daily', recurTime: '02:00', cron: '0 2 * * 1-5',
           after: 'Ri Outlier Exclusion Efficacy', target: 'gpu-a100-x4', conc: 3, priority: 'normal',
           notify: true, autoReport: true },
  runs: [], batches: [], selRun: null, notes: '',
});
let S = fresh();
let ticker = null;

/* ---------------------------------------------------------------- utils */
const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
function tomorrowAt(h) { const d = new Date(); d.setDate(d.getDate() + 1); d.setHours(h, 0, 0, 0); return toLocalInput(d); }
function toLocalInput(d) { const p = n => String(n).padStart(2, '0'); return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}T${p(d.getHours())}:${p(d.getMinutes())}`; }
function fmtBytes(b) { const u = ['B', 'KB', 'MB', 'GB']; let i = 0; while (b >= 1024 && i < 3) { b /= 1024; i++; } return b.toFixed(i ? 1 : 0) + ' ' + u[i]; }
function fmtNum(v) { if (typeof v !== 'number') return String(v); if (v !== 0 && (Math.abs(v) < 1e-3 || Math.abs(v) >= 1e5)) return v.toExponential(1); return +v.toPrecision(4) + ''; }
function hash(str) { let h = 2166136261; for (const c of str) { h ^= c.charCodeAt(0); h = Math.imul(h, 16777619); } return (h >>> 0) / 4294967295; }
function toast(msg) { const t = $('#toast'); t.textContent = msg; t.classList.add('show'); clearTimeout(t._h); t._h = setTimeout(() => t.classList.remove('show'), 2600); }

/* ---------------------------------------------------------------- argparse parser */
function splitTop(s) {
  const out = []; let depth = 0, q = null, cur = '';
  for (let i = 0; i < s.length; i++) {
    const c = s[i];
    if (q) { cur += c; if (c === '\\') { cur += s[++i] ?? ''; continue; } if (c === q) q = null; continue; }
    if (c === '"' || c === "'") { q = c; cur += c; continue; }
    if ('([{'.includes(c)) depth++;
    if (')]}'.includes(c)) depth--;
    if (c === ',' && depth === 0) { out.push(cur.trim()); cur = ''; continue; }
    cur += c;
  }
  if (cur.trim()) out.push(cur.trim());
  return out;
}
function pyVal(v) {
  v = v.trim();
  if (/^(['"]).*\1$/s.test(v)) return v.slice(1, -1);
  if (v === 'True') return true; if (v === 'False') return false; if (v === 'None') return null;
  if (/^[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$/i.test(v)) return Number(v);
  if (/^[\[(].*[\])]$/s.test(v)) return splitTop(v.slice(1, -1)).filter(Boolean).map(pyVal);
  return v; // expression we can't evaluate (e.g. type=float)
}
function parseArgparse(src) {
  const args = []; const KEY = 'add_argument('; let idx = 0;
  // track argument groups for nicer layout
  const groups = {};
  src.replace(/(\w+)\s*=\s*\w+\.add_argument_group\(\s*(['"])(.*?)\2/g, (_, v, __, title) => { groups[v] = title; });
  while ((idx = src.indexOf(KEY, idx)) !== -1) {
    const owner = (src.slice(Math.max(0, idx - 40), idx).match(/(\w+)\.$/) || [])[1];
    let i = idx + KEY.length, depth = 1, q = null; const start = i;
    for (; i < src.length && depth > 0; i++) {
      const c = src[i];
      if (q) { if (c === '\\') { i++; continue; } if (c === q) q = null; continue; }
      if (c === '"' || c === "'") q = c;
      else if ('([{'.includes(c)) depth++;
      else if (')]}'.includes(c)) depth--;
    }
    const parts = splitTop(src.slice(start, i - 1)); idx = i;
    const flags = [], kw = {};
    for (const p of parts) {
      const m = p.match(/^(\w+)\s*=\s*([\s\S]+)$/);
      if (m) kw[m[1]] = m[2].trim(); else flags.push(pyVal(p));
    }
    const longFlag = flags.find(f => String(f).startsWith('--')) || flags[0];
    const name = kw.dest ? pyVal(kw.dest) : String(longFlag).replace(/^-+/, '').replace(/-/g, '_');
    const action = kw.action ? pyVal(kw.action) : null;
    let type = kw.type || null; let def = kw.default !== undefined ? pyVal(kw.default) : null;
    const choices = kw.choices ? pyVal(kw.choices) : null;
    let kind;
    if (action === 'store_true' || action === 'store_false') { kind = 'bool'; def = action === 'store_false'; }
    else if (choices) kind = 'choice';
    else if (type === 'int' || (type == null && Number.isInteger(def))) kind = 'int';
    else if (type === 'float' || (type == null && typeof def === 'number')) kind = 'float';
    else kind = 'str';
    if (def === null && kind === 'choice') def = choices[0];
    args.push({
      name, flag: String(longFlag), kind, def, value: def ?? '', choices,
      help: kw.help ? pyVal(kw.help) : '', required: kw.required === 'True',
      group: groups[owner] || 'general',
      sw: { on: false, mode: 'list', list: '', a: '', b: '', n: 3, sel: choices ? [def] : [true, false] },
    });
  }
  return args;
}

/* ---------------------------------------------------------------- sweep expansion */
function sweepValues(a) {
  if (!a.sw.on) return [a.value];
  if (a.kind === 'bool') return a.sw.sel.length ? a.sw.sel : [a.value];
  if (a.kind === 'choice') return a.sw.sel.length ? a.sw.sel : [a.value];
  const cast = v => a.kind === 'int' ? Math.round(v) : a.kind === 'float' ? v : String(v);
  let vals;
  if (a.sw.mode === 'list' || a.kind === 'str') {
    vals = a.sw.list.split(',').map(s => s.trim()).filter(Boolean).map(s => a.kind === 'str' ? s : Number(s)).filter(v => a.kind === 'str' || !isNaN(v));
  } else {
    const lo = Number(a.sw.a), hi = Number(a.sw.b), n = Math.max(1, Math.min(20, Number(a.sw.n) || 1));
    if (isNaN(lo) || isNaN(hi)) return [a.value];
    vals = Array.from({ length: n }, (_, i) => {
      const t = n === 1 ? 0 : i / (n - 1);
      if (a.sw.mode === 'log' && lo > 0 && hi > 0) return Math.exp(Math.log(lo) + t * (Math.log(hi) - Math.log(lo)));
      return lo + t * (hi - lo);
    }).map(v => +v.toPrecision(3));
  }
  vals = [...new Set(vals.map(cast))];
  return vals.length ? vals : [a.value];
}
function expandConfigs() {
  let combos = [{}];
  for (const a of S.args) {
    const vs = sweepValues(a); const next = [];
    for (const c of combos) for (const v of vs) next.push({ ...c, [a.name]: v });
    combos = next;
  }
  if (S.strategy === 'random' && combos.length > S.randomN) {
    combos = combos.map(c => [hash(JSON.stringify(c)), c]).sort((x, y) => x[0] - y[0]).slice(0, S.randomN).map(x => x[1]);
  }
  const seedArg = S.args.find(a => a.name === 'seed');
  if (S.seeds > 1) {
    const out = [];
    for (const c of combos) for (let k = 0; k < S.seeds; k++) out.push({ ...c, seed: (seedArg ? Number(c.seed) : 0) + k });
    combos = out;
  }
  return combos;
}
const sweptArgs = () => S.args.filter(a => a.sw.on && sweepValues(a).length > 1);
function cliFor(cfg) {
  const parts = ['python train.py'];
  for (const a of S.args) {
    const v = cfg[a.name];
    if (a.kind === 'bool') { if (v) parts.push(a.flag); continue; }
    if (v === '' || v == null) continue;
    if (!a.required && v === a.def && !(a.sw.on)) continue;
    parts.push(`${a.flag} ${typeof v === 'string' && /\s/.test(v) ? JSON.stringify(v) : v}`);
  }
  return parts.join(' \\\n    ');
}

/* ---------------------------------------------------------------- fake training model */
function finalLoss(cfg) {
  let L = 0.018;
  if ('lr' in cfg) L *= 1 + 1.6 * Math.abs(Math.log10(cfg.lr) + 3.2) ** 1.4;
  if ('n_layers' in cfg) L *= 1 + 2.5 / cfg.n_layers;
  if ('n_hidden' in cfg) L *= 1 + 40 / cfg.n_hidden;
  if ('dropout' in cfg) L *= 1 + cfg.dropout * 1.5;
  if ('batch_size' in cfg) L *= 1 + Math.abs(Math.log2(cfg.batch_size) - 3) * 0.08;
  if (cfg.model && cfg.model !== 'transolver') L *= { fno: 1.35, unet: 1.6, gnot: 1.15 }[cfg.model] || 1.2;
  if (cfg.residual) L *= 0.82;
  L *= 0.9 + 0.2 * hash(JSON.stringify(cfg));
  return L;
}
const diverges = cfg => ('lr' in cfg) && cfg.lr >= 9e-3 && cfg.optimizer !== 'sgd';

/* ---------------------------------------------------------------- runs */
function createRuns() {
  const cfgs = expandConfigs();
  const mode = S.sched.mode;
  const batchId = 'B' + (S.batches.length + 1);
  const when = mode === 'now' ? 'now'
    : mode === 'at' ? new Date(S.sched.at).toLocaleString()
    : mode === 'recurring' ? recurText()
    : `after "${S.sched.after}" completes`;
  S.batches.push({ id: batchId, n: cfgs.length, mode, when, created: new Date().toLocaleString() });
  const base = S.runs.length;
  cfgs.forEach((cfg, i) => {
    const swept = sweptArgs().map(a => `${a.name}=${fmtNum(cfg[a.name])}`).join(' ');
    S.runs.push({
      id: `run-${String(base + i + 1).padStart(3, '0')}`, batch: batchId, cfg, label: swept || 'baseline' + (S.seeds > 1 ? ` seed=${cfg.seed}` : ''),
      status: mode === 'now' ? 'queued' : 'scheduled', when, progress: 0, curve: [], final: finalLoss(cfg),
      epochs: Number(cfg.epochs) || 100, color: COLORS[(base + i) % COLORS.length],
      speed: 2 + 2.2 * hash(JSON.stringify(cfg) + 's'),
    });
  });
  startTicker();
  return cfgs.length;
}
function recurText() {
  const s = S.sched;
  if (s.recur === 'cron') return `cron "${s.cron}"`;
  return `${s.recur} at ${s.recurTime}`;
}
function startTicker() {
  if (ticker) return;
  ticker = setInterval(tick, 250);
}
function tick() {
  const running = S.runs.filter(r => r.status === 'running');
  let free = S.sched.conc - running.length;
  for (const r of S.runs) if (free > 0 && r.status === 'queued') { r.status = 'running'; r.started = Date.now(); free--; }
  let changed = false;
  for (const r of S.runs) {
    if (r.status !== 'running') continue;
    changed = true;
    r.progress = Math.min(100, r.progress + r.speed);
    const t = r.progress / 100;
    const noise = (hash(r.id + r.curve.length) - 0.5) * 0.06;
    let loss = r.final + (0.9 - r.final) * Math.exp(-t * 6) ;
    loss *= 1 + noise;
    if (diverges(r.cfg) && t > 0.35) { loss = NaN; r.status = 'failed'; r.error = 'Loss became NaN at epoch ' + Math.round(t * r.epochs) + ' (lr too high?)'; }
    r.curve.push(loss);
    if (r.progress >= 100 && r.status === 'running') { r.status = 'done'; r.duration = ((Date.now() - r.started) / 1000 * 37).toFixed(0); }
  }
  updateQueuePill();
  if (!S.runs.some(r => r.status === 'running' || r.status === 'queued')) { clearInterval(ticker); ticker = null; }
  if (changed && STEPS[S.step].id === 'runs') renderRunsLive();
  if (changed) renderNav();
}
function updateQueuePill() {
  const run = S.runs.filter(r => r.status === 'running').length;
  const q = S.runs.filter(r => r.status === 'queued').length;
  const sc = S.runs.filter(r => r.status === 'scheduled').length;
  const p = $('#queue-pill');
  if (run || q) { p.className = 'pill run'; p.textContent = `● ${run} running · ${q} queued${sc ? ` · ${sc} scheduled` : ''}`; }
  else if (sc) { p.className = 'pill acc'; p.textContent = `◷ ${sc} scheduled`; }
  else { p.className = 'pill'; p.textContent = '● Idle: no live tasks'; }
}

/* ---------------------------------------------------------------- nav */
function isDone(id) {
  return {
    upload: !!S.dataset, prep: S.prep.pt >= 100, script: S.args.length > 0, sweep: S.visited[3] && S.args.length > 0,
    launch: S.runs.length > 0, runs: S.runs.length > 0 && S.runs.every(r => r.status === 'done' || r.status === 'failed'),
    results: !!S.visited[6] && S.runs.some(r => r.status === 'done'), report: !!S.visited[7] && S.runs.some(r => r.status === 'done'),
  }[id];
}
function renderNav() {
  let html = '', g = '';
  STEPS.forEach((s, i) => {
    if (s.g !== g) { g = s.g; html += `<div class="group">${g}</div>`; }
    html += `<div class="step ${i === S.step ? 'active' : ''} ${isDone(s.id) ? 'done' : ''}" onclick="App.go(${i})"><span class="dot"></span>${s.t}</div>`;
  });
  $('#steps').innerHTML = html;
  $('#crumb-step').textContent = STEPS[S.step].t;
  $('#prev').disabled = S.step === 0;
  $('#next').textContent = S.step === STEPS.length - 1 ? 'Finish' : `Next: ${STEPS[S.step + 1].t} →`;
}
function go(i) {
  if (i < 0 || i >= STEPS.length) { if (i >= STEPS.length) toast('End of the flow. That\'s the full stage-1 loop.'); return; }
  S.step = i; S.visited[i] = true; render(); window.scrollTo(0, 0);
}

/* ---------------------------------------------------------------- views */
const V = {};

V.upload = () => `
  <h1>Upload Data</h1>
  <p class="sub">Bring raw simulation output into the experiment. Axle detects the format, cases and fields automatically.</p>
  <div class="grid2">
    <div class="card">
      <h2>1 · Add files</h2>
      <div class="drop" id="drop" onclick="document.getElementById('fileIn').click()">
        <div style="font-size:26px">⇪</div>
        <b>Drop a folder or files here</b><br>
        <span class="hint">.vtk · .vtu · .npz · .h5 · .csv · .zip (any size; resumable chunked upload)</span>
      </div>
      <input type="file" id="fileIn" multiple hidden onchange="App.addFiles(this.files)">
      <div class="filelist" id="filelist">${fileListHtml()}</div>
      <div style="display:flex;gap:8px;margin-top:14px;flex-wrap:wrap">
        <button class="btn" onclick="App.sampleData()">Use sample dataset</button>
        <button class="btn ghost" onclick="App.toast('Mock: would open an S3 / SFTP / shared-drive connector')">Import from S3 / server path…</button>
      </div>
    </div>
    <div class="card">
      <h2>…or reuse an existing directory</h2>
      <table><tr><th>Directory</th><th>Format</th><th>Cases</th><th>Fields</th><th></th></tr>
      ${EXISTING_DIRS.map(d => `<tr><td>${d[0]}</td><td><span class="pill">${d[1]}</span></td><td>${d[2]}</td><td>${d[3]}</td>
        <td><button class="btn sm" onclick="App.pickDir('${d[0]}','${d[1]}',${d[2]})">Use</button></td></tr>`).join('')}
      </table>
    </div>
  </div>
  ${S.dataset ? datasetCard() : ''}
`;
function fileListHtml() {
  return S.files.map(f => `<div class="file"><span>📄 ${esc(f.name)}</span><span class="hint">${fmtBytes(f.size)}</span>
    <div class="bar ${f.pct >= 100 ? 'ok' : ''}"><i style="width:${f.pct}%"></i></div></div>`).join('');
}
function datasetCard() {
  const d = S.dataset;
  const nin = d.fields.filter(f => f[1] === 'in').length, nout = d.fields.filter(f => f[1] === 'out').length;
  return `<div class="card">
    <div style="display:flex;justify-content:space-between;align-items:center"><h2>2 · Detected dataset: <span class="mono">${esc(d.name)}</span></h2><span class="pill ok">✓ validated</span></div>
    <div class="grid3" style="margin-bottom:16px">
      <div class="stat"><small>Format</small><b>${d.format}</b></div>
      <div class="stat"><small>Cases</small><b>${d.cases}</b></div>
      <div class="stat"><small>Points / case</small><b>${d.points}</b></div>
    </div>
    <h2>3 · Assign field roles <span class="hint">(click a chip to cycle input → target → ignore)</span></h2>
    <table><tr><th>Field</th><th>Shape</th><th>Range</th><th>Role</th></tr>
    ${d.fields.map((f, i) => `<tr><td class="mono">${f[0]}</td><td class="hint">${['x', 'y', 'z', 'cell_id'].includes(f[0]) || f[0].includes('load') || f[0].includes('inlet') ? '[N]' : f[0] === 'velocity' ? '[N, 3]' : '[N]'}</td>
      <td class="hint mono">${(hash(f[0]) * -3).toFixed(2)} … ${(hash(f[0] + 'x') * 30).toFixed(2)}</td>
      <td><span class="chip ${f[1]}" onclick="App.cycleRole(${i})">${{ in: 'input', out: 'target', skip: 'ignore' }[f[1]]}</span></td></tr>`).join('')}
    </table>
    <p class="hint">${nin} inputs → ${nout} targets</p>
    <h2 style="margin-top:14px">4 · Split</h2>
    <div class="row" style="align-items:center">
      <div><label class="f">Train / Val / Test: <b id="splitLbl">${d.split}/${(100 - d.split) / 2}/${(100 - d.split) / 2}</b></label>
      <input type="range" min="50" max="90" step="2" value="${d.split}" oninput="App.setSplit(this.value)"></div>
      <div><label class="f">Exclude cases (outliers)</label><input placeholder="e.g. case_017, case_044" value="${esc(d.exclude)}" onchange="App.ds('exclude',this.value)"></div>
    </div>
  </div>`;
}

V.prep = () => {
  const p = S.prep;
  const node = (lbl, v, prev) => `<div class="node ${v >= 100 ? 'ok' : (v > 0 || (p.running && prev >= 100 && v === 0)) ? 'run' : ''}">${lbl}</div>`;
  return `
  <h1>H5 / PT Conversion</h1>
  <p class="sub">Raw files are converted to chunked HDF5 (inspectable), then to PyTorch tensors ready for training.</p>
  ${!S.dataset ? emptyState('No dataset yet.', 'Use sample dataset', 'App.sampleData(true)') : ''}
  <div class="card"><h2>Pipeline progress</h2>
    <div class="pipe">${node('Raw uploaded', S.dataset ? 100 : 0, 100)}${node('H5 converted', p.h5, 100)}${node('PT converted', p.pt, p.h5)}${node('Ready to train', p.pt >= 100 ? 100 : 0, 0)}</div>
  </div>
  <div class="grid2">
    <div class="card"><h2>Options</h2>
      <div class="row">
        <div><label class="f">Normalisation</label><select onchange="App.prepOpt('norm',this.value)">
          ${['zscore', 'minmax', 'none'].map(o => `<option ${p.norm === o ? 'selected' : ''}>${o}</option>`).join('')}</select></div>
        <div><label class="f">Tensor dtype</label><select onchange="App.prepOpt('dtype',this.value)">
          ${['float32', 'bfloat16', 'float16'].map(o => `<option ${p.dtype === o ? 'selected' : ''}>${o}</option>`).join('')}</select></div>
      </div>
      <div class="row" style="margin-top:10px">
        <div><label class="f">Mesh resample</label><select><option>keep native</option><option>uniform 64³</option><option>random 32k pts</option></select></div>
        <div><label class="f">Workers</label><input type="number" value="8"></div>
      </div>
      <div style="margin-top:16px"><button class="btn primary" ${p.running || !S.dataset ? 'disabled' : ''} onclick="App.runPrep()">${p.pt >= 100 ? 'Re-run conversion' : 'Run conversion'}</button></div>
      <div style="margin-top:14px"><label class="f">H5 conversion</label><div class="bar ${p.h5 >= 100 ? 'ok' : ''}"><i style="width:${p.h5}%"></i></div>
      <label class="f" style="margin-top:8px">PT conversion</label><div class="bar ${p.pt >= 100 ? 'ok' : ''}"><i style="width:${p.pt}%"></i></div></div>
    </div>
    <div class="card"><h2>H5 viewer <span class="hint">(preview)</span></h2>
      ${p.h5 >= 100 ? `<table><tr><th>Dataset</th><th>Shape</th><th>dtype</th></tr>
        ${S.dataset.fields.filter(f => f[1] !== 'skip').map(f => `<tr><td class="mono">/cases/*/${f[0]}</td><td class="mono">(${S.dataset.cases}, 163842${f[0] === 'velocity' ? ', 3' : ''})</td><td class="hint">${p.dtype}</td></tr>`).join('')}
        </table>` : '<p class="hint">Available once H5 conversion finishes.</p>'}
    </div>
  </div>`;
};

V.script = () => `
  <h1>Script & Arguments</h1>
  <p class="sub">Point Axle at your training script. Its <span class="mono">argparse</span> definitions become a form, so nobody edits code to change a hyperparameter.</p>
  <div class="card">
    <div class="seg" style="margin-bottom:12px">
      ${[['paste', 'Paste code'], ['upload', 'Upload .py'], ['git', 'From Git repo']].map(([k, l]) => `<button class="${S.scriptTab === k ? 'on' : ''}" onclick="App.scriptTab('${k}')">${l}</button>`).join('')}
    </div>
    ${S.scriptTab === 'paste' ? `<textarea id="src" rows="14" spellcheck="false">${esc(S.scriptSrc)}</textarea>` : ''}
    ${S.scriptTab === 'upload' ? `<div class="drop" onclick="document.getElementById('pyIn').click()"><b>Choose a .py file</b><br><span class="hint">Read locally in your browser. Try it with any real argparse script.</span></div>
      <input type="file" id="pyIn" accept=".py" hidden onchange="App.loadPy(this.files[0])">` : ''}
    ${S.scriptTab === 'git' ? `<div class="row"><div><label class="f">Repository</label><input value="git@github.com:ank/axle-models.git"></div>
      <div><label class="f">Branch / commit</label><input value="main"></div><div><label class="f">Entrypoint</label><input value="train.py"></div></div>
      <p class="hint">Mock: would clone and read the entrypoint. Using the sample script below.</p>` : ''}
    <div style="margin-top:12px;display:flex;gap:10px;align-items:center">
      <button class="btn primary" onclick="App.parse()">Parse arguments</button>
      ${S.args.length ? `<span class="pill ok">✓ ${S.args.length} arguments found in ${new Set(S.args.map(a => a.group)).size} groups</span>` : '<span class="hint">Reads every add_argument(...) call: type, default, choices, help, required, store_true.</span>'}
    </div>
  </div>
  ${S.args.length ? argForm() : ''}
`;
function argForm() {
  const groups = [...new Set(S.args.map(a => a.group))];
  return `<div class="card"><div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px">
      <h2>Generated configuration form</h2><span class="hint">Widget is picked from argparse type: int/float → number · choices → dropdown · store_true → toggle · str → text</span></div>
    ${groups.map(g => `<div class="group" style="margin-left:0">${esc(g)}</div>
      <div class="grid3">${S.args.map((a, i) => a.group === g ? fieldHtml(a, i, false) : '').join('')}</div>`).join('')}
    <h2 style="margin-top:18px">Command preview</h2><div class="cmd" id="cmdprev">${esc(cliFor(Object.fromEntries(S.args.map(a => [a.name, a.value]))))}</div>
  </div>`;
}
function inputFor(a, i) {
  const on = `onchange="App.setArg(${i},this)"`;
  if (a.kind === 'bool') return `<label class="toggle"><input type="checkbox" ${a.value ? 'checked' : ''} ${on}> ${a.value ? 'enabled' : 'disabled'}</label>`;
  if (a.kind === 'choice') return `<select ${on}>${a.choices.map(c => `<option ${c === a.value ? 'selected' : ''}>${esc(c)}</option>`).join('')}</select>`;
  if (a.kind === 'int' || a.kind === 'float') return `<input type="number" step="${a.kind === 'int' ? 1 : 'any'}" value="${esc(a.value)}" ${on}>`;
  return `<input type="text" value="${esc(a.value)}" placeholder="${a.name === 'data_dir' ? 'auto-filled from PT conversion' : ''}" ${on}>`;
}
function fieldHtml(a, i, sweepable) {
  return `<div class="argfield ${a.sw.on && sweepable ? 'swept' : ''}">
    <div class="top"><span class="name">${esc(a.flag)}${a.required ? ' <span style="color:var(--bad)">*</span>' : ''}<span class="type">${a.kind}</span></span>
    ${sweepable ? `<button class="sweepbtn ${a.sw.on ? 'on' : ''}" onclick="App.toggleSweep(${i})">${a.sw.on ? '⇶ sweeping' : '⇶ sweep'}</button>` : ''}</div>
    ${sweepable && a.sw.on ? sweepEditor(a, i) : inputFor(a, i)}
    ${a.help ? `<div class="help">${esc(a.help)}</div>` : ''}
  </div>`;
}
function sweepEditor(a, i) {
  const set = (k) => `onchange="App.setSw(${i},'${k}',this.value)"`;
  if (a.kind === 'bool') return `<div class="checks">${[true, false].map(v => `<label><input type="checkbox" ${a.sw.sel.includes(v) ? 'checked' : ''} onchange="App.selSw(${i},${v},this.checked)"> ${v}</label>`).join('')}</div>`;
  if (a.kind === 'choice') return `<div class="checks">${a.choices.map(c => `<label><input type="checkbox" ${a.sw.sel.includes(c) ? 'checked' : ''} onchange="App.selSw(${i},'${esc(c)}',this.checked)"> ${esc(c)}</label>`).join('')}</div>`;
  if (a.kind === 'str') return `<input placeholder="comma separated values" value="${esc(a.sw.list)}" ${set('list')}>`;
  return `<div style="display:flex;gap:6px;margin-bottom:6px"><select style="width:auto" ${set('mode')}>
      ${[['list', 'values'], ['lin', 'linspace'], ['log', 'logspace']].map(([k, l]) => `<option value="${k}" ${a.sw.mode === k ? 'selected' : ''}>${l}</option>`).join('')}</select>
      ${a.sw.mode === 'list' ? `<input placeholder="e.g. 1e-4, 5e-4, 1e-3" value="${esc(a.sw.list)}" ${set('list')}>` :
      `<input placeholder="from" value="${esc(a.sw.a)}" ${set('a')}><input placeholder="to" value="${esc(a.sw.b)}" ${set('b')}><input style="width:60px" type="number" min="1" max="20" value="${a.sw.n}" ${set('n')}>`}
    </div><div class="hint mono">→ ${sweepValues(a).map(fmtNum).join(', ')}</div>`;
}

V.sweep = () => {
  if (!S.args.length) return `<h1>Parametrize</h1>${emptyState('Parse a training script first.', 'Load sample script & parse', 'App.quickParse()')}`;
  return `
  <h1>Parametrize</h1>
  <p class="sub">Click <b>⇶ sweep</b> on any argument to give it several values. Axle expands every combination into its own run config.</p>
  <div style="display:grid;grid-template-columns:1fr 320px;gap:16px;align-items:start" class="sweep-layout">
    <div class="card">
      <div class="grid2">${S.args.map((a, i) => fieldHtml(a, i, true)).join('')}</div>
    </div>
    <div style="position:sticky;top:16px">
      <div class="card" id="sweepSummary">${sweepSummary()}</div>
      <div class="card"><h2>Presets</h2>
        <div style="display:flex;flex-direction:column;gap:6px">
          <button class="btn sm" onclick="App.preset('lr')">LR scan (logspace 1e-4…1e-2 ×4)</button>
          <button class="btn sm" onclick="App.preset('arch')">Width × depth (2×2)</button>
          <button class="btn sm" onclick="App.preset('models')">Compare architectures</button>
          <button class="btn sm ghost" onclick="App.preset('clear')">Clear all sweeps</button>
        </div></div>
    </div>
  </div>
  <div class="card"><h2>Config preview <span class="hint" id="cfgCount"></span></h2><div class="tablewrap" id="cfgTable">${cfgTable()}</div></div>`;
};
function sweepSummary() {
  const cfgs = expandConfigs(); const sw = sweptArgs();
  const full = S.args.reduce((n, a) => n * sweepValues(a).length, 1) * S.seeds;
  return `<h2>Run configs</h2>
    <div class="bigcount">${cfgs.length}</div>
    <p class="hint">${sw.length ? sw.map(a => `${a.name} (${sweepValues(a).length})`).join(' × ') : 'no swept arguments'}${S.seeds > 1 ? ` × ${S.seeds} seeds` : ''}</p>
    <label class="f">Strategy</label>
    <div class="seg" style="margin-bottom:10px"><button class="${S.strategy === 'grid' ? 'on' : ''}" onclick="App.setStrategy('grid')">Full grid</button><button class="${S.strategy === 'random' ? 'on' : ''}" onclick="App.setStrategy('random')">Random subset</button></div>
    ${S.strategy === 'random' ? `<label class="f">Sample N of ${full}</label><input type="number" min="1" value="${S.randomN}" onchange="App.setN(this.value)" style="margin-bottom:10px">` : ''}
    <label class="f">Repeat each config with seeds</label>
    <input type="number" min="1" max="10" value="${S.seeds}" onchange="App.setSeeds(this.value)">
    <p class="hint" style="margin-top:10px">≈ ${(cfgs.length * 0.6).toFixed(1)} GPU-hours estimated</p>`;
}
function cfgTable() {
  const cfgs = expandConfigs(); const sw = sweptArgs();
  const cols = sw.map(a => a.name).concat(S.seeds > 1 ? ['seed'] : []);
  if (!cols.length) return '<p class="hint">One config (all defaults). Turn on a sweep to see the expansion.</p>';
  return `<table><tr><th>#</th>${cols.map(c => `<th class="mono">${c}</th>`).join('')}<th></th></tr>
    ${cfgs.slice(0, 40).map((c, i) => `<tr><td class="hint">${i + 1}</td>${cols.map(k => `<td class="mono">${fmtNum(c[k])}</td>`).join('')}
    <td><button class="btn sm ghost" onclick='App.showCli(${i})'>CLI</button></td></tr>`).join('')}
    </table>${cfgs.length > 40 ? `<p class="hint">…and ${cfgs.length - 40} more</p>` : ''}`;
}

V.launch = () => {
  const n = S.args.length ? expandConfigs().length : 0; const s = S.sched;
  const modes = [['now', 'Run now'], ['at', 'At a time'], ['recurring', 'Recurring'], ['after', 'After another experiment']];
  return `
  <h1>Launch & Schedule</h1>
  <p class="sub">Send all ${n} configs to the queue in one click, now or later.</p>
  ${!S.args.length ? emptyState('No configs yet.', 'Load sample script & parse', 'App.quickParse()') : ''}
  <div class="grid2">
    <div class="card"><h2>When</h2>
      <div class="seg" style="margin-bottom:14px;flex-wrap:wrap">${modes.map(([k, l]) => `<button class="${s.mode === k ? 'on' : ''}" onclick="App.sched('mode','${k}')">${l}</button>`).join('')}</div>
      ${s.mode === 'now' ? '<p class="hint">Runs are queued immediately and start as GPUs free up.</p>' : ''}
      ${s.mode === 'at' ? `<label class="f">Start at</label><input type="datetime-local" value="${s.at}" onchange="App.sched('at',this.value)"><p class="hint">e.g. overnight when the cluster is quiet.</p>` : ''}
      ${s.mode === 'recurring' ? `<div class="row"><div><label class="f">Repeat</label><select onchange="App.sched('recur',this.value)">
          ${['daily', 'weekly', 'cron'].map(o => `<option ${s.recur === o ? 'selected' : ''}>${o}</option>`).join('')}</select></div>
          ${s.recur === 'cron' ? `<div><label class="f">Cron expression</label><input class="mono" value="${esc(s.cron)}" onchange="App.sched('cron',this.value)"></div>`
          : `<div><label class="f">Time</label><input type="time" value="${s.recurTime}" onchange="App.sched('recurTime',this.value)"></div>`}</div>
          <p class="hint">Useful for re-training when new data lands in the raw directory.</p>` : ''}
      ${s.mode === 'after' ? `<label class="f">Start when this completes</label><select onchange="App.sched('after',this.value)">
          ${['Ri Outlier Exclusion Efficacy', 'e2e_split_proof', 'Experiment Tulsi'].map(o => `<option ${s.after === o ? 'selected' : ''}>${o}</option>`).join('')}</select>` : ''}
    </div>
    <div class="card"><h2>Where & how</h2>
      <div class="row">
        <div><label class="f">Compute target</label><select onchange="App.sched('target',this.value)">
          ${['gpu-a100-x4', 'gpu-h100-x8', 'gpu-l4-x2', 'cpu-pool'].map(o => `<option ${s.target === o ? 'selected' : ''}>${o}</option>`).join('')}</select></div>
        <div><label class="f">Max concurrent runs</label><input type="number" min="1" max="12" value="${s.conc}" onchange="App.sched('conc',+this.value)"></div>
      </div>
      <div class="row" style="margin-top:10px">
        <div><label class="f">Priority</label><select onchange="App.sched('priority',this.value)">${['low', 'normal', 'high'].map(o => `<option ${s.priority === o ? 'selected' : ''}>${o}</option>`).join('')}</select></div>
        <div><label class="f">On failure</label><select><option>continue others</option><option>retry once</option><option>stop batch</option></select></div>
      </div>
      <div class="checks" style="margin-top:12px">
        <label><input type="checkbox" ${s.notify ? 'checked' : ''} onchange="App.sched('notify',this.checked)"> Notify me when batch finishes</label>
        <label><input type="checkbox" ${s.autoReport ? 'checked' : ''} onchange="App.sched('autoReport',this.checked)"> Auto-generate report</label>
      </div>
    </div>
  </div>
  <div class="card" style="display:flex;justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap">
    <div><div class="bigcount" style="font-size:30px">${n} run${n === 1 ? '' : 's'}</div>
      <span class="hint">${s.target} · ${s.conc} at a time · ${s.mode === 'now' ? 'starting now' : s.mode === 'at' ? 'at ' + new Date(s.at).toLocaleString() : s.mode === 'recurring' ? recurText() : 'after ' + s.after}</span></div>
    <button class="btn primary" style="font-size:16px;padding:12px 26px" ${n ? '' : 'disabled'} onclick="App.launch()">${s.mode === 'now' ? `▶ Launch ${n} runs` : `◷ Schedule ${n} runs`}</button>
  </div>
  ${S.batches.length ? `<div class="card"><h2>Batches</h2><table><tr><th>Batch</th><th>Runs</th><th>Trigger</th><th>Created</th><th></th></tr>
    ${S.batches.map(b => `<tr><td class="mono">${b.id}</td><td>${b.n}</td><td>${esc(b.when)}</td><td class="hint">${b.created}</td>
    <td>${S.runs.some(r => r.batch === b.id && r.status === 'scheduled') ? `<button class="btn sm" onclick="App.startNow('${b.id}')">Start now (demo)</button> <button class="btn sm ghost" onclick="App.cancelBatch('${b.id}')">Cancel</button>` : '<span class="pill">dispatched</span>'}</td></tr>`).join('')}
  </table></div>` : ''}`;
};

V.runs = () => {
  if (!S.runs.length) return `<h1>Run Monitor</h1>${emptyState('Nothing launched yet.', 'Go to Launch', 'App.go(4)')}`;
  return `<h1>Run Monitor</h1><p class="sub">Live status of every config in the batch. Click a finished run to inspect it.</p><div id="runsLive"></div>`;
};
function renderRunsLive() {
  const el = $('#runsLive'); if (!el) return;
  const c = st => S.runs.filter(r => r.status === st).length;
  const done = c('done') + c('failed'); const total = S.runs.length;
  const statusPill = r => ({ queued: '<span class="pill">queued</span>', running: '<span class="pill run">running</span>', done: '<span class="pill ok">complete</span>',
    failed: '<span class="pill warn" title="' + esc(r.error) + '">needs attention</span>', scheduled: `<span class="pill acc">◷ ${esc(r.when)}</span>` }[r.status]);
  el.innerHTML = `
    <div class="card"><div style="display:grid;grid-template-columns:repeat(5,1fr);gap:12px">
      <div class="stat"><small>Overall</small><b>${Math.round(S.runs.reduce((s, r) => s + (r.status === 'failed' ? 100 : r.progress), 0) / total)}%</b></div>
      <div class="stat"><small>Running</small><b style="color:var(--run)">${c('running')}</b></div>
      <div class="stat"><small>Queued / scheduled</small><b>${c('queued') + c('scheduled')}</b></div>
      <div class="stat"><small>Complete</small><b style="color:var(--ok)">${c('done')}</b></div>
      <div class="stat"><small>Needs attention</small><b style="color:var(--warn)">${c('failed')}</b></div>
    </div></div>
    <div class="grid2">
      <div class="card"><h2>Live training loss</h2>${lossChart(S.runs.filter(r => r.curve.length), 420, 220)}</div>
      <div class="card"><h2>Activity</h2><div class="mono" style="font-size:11.5px;line-height:1.7;max-height:250px;overflow:auto;color:var(--muted)">
        ${S.runs.filter(r => r.status !== 'queued' && r.status !== 'scheduled').slice(-10).reverse().map(r =>
          r.status === 'failed' ? `<div style="color:var(--warn)">✗ ${r.id} ${esc(r.error)}</div>` :
          r.status === 'done' ? `<div style="color:var(--ok)">✓ ${r.id} finished · val_loss ${r.final.toFixed(4)}</div>` :
          `<div>▸ ${r.id} epoch ${Math.round(r.progress / 100 * r.epochs)}/${r.epochs} · loss ${(r.curve.at(-1) || 0).toFixed(4)}</div>`).join('') || 'waiting for first run…'}
      </div></div>
    </div>
    <div class="card"><div class="tablewrap"><table><tr><th>Run</th><th>Swept params</th><th>Status</th><th style="width:22%">Progress</th><th>Epoch</th><th>Loss</th><th></th></tr>
      ${S.runs.map(r => `<tr class="${r.status === 'done' ? 'click' : ''}" ${r.status === 'done' ? `onclick="App.openRun('${r.id}')"` : ''}>
        <td class="mono"><i style="display:inline-block;width:8px;height:8px;border-radius:2px;background:${r.color};margin-right:6px"></i>${r.id}</td>
        <td class="mono hint">${esc(r.label)}</td><td>${statusPill(r)}</td>
        <td><div class="bar ${r.status === 'done' ? 'ok' : ''}"><i style="width:${r.progress}%;${r.status === 'failed' ? 'background:var(--warn)' : ''}"></i></div></td>
        <td class="hint">${Math.round(r.progress / 100 * r.epochs)}/${r.epochs}</td>
        <td class="mono">${r.curve.length ? (isNaN(r.curve.at(-1)) ? 'NaN' : r.curve.at(-1).toFixed(4)) : '—'}</td>
        <td>${r.status === 'running' ? `<button class="btn sm ghost" onclick="event.stopPropagation();App.toast('Mock: would pause ${r.id}')">Pause</button>` :
              r.status === 'failed' ? `<button class="btn sm ghost" onclick="event.stopPropagation();App.toast('${esc(r.error)}')">Logs</button>` : ''}</td></tr>`).join('')}
    </table></div></div>`;
}

V.results = () => {
  const done = S.runs.filter(r => r.status === 'done');
  if (!done.length) return `<h1>Results & Compare</h1>${emptyState(S.runs.length ? 'Runs still in progress. Results appear as they complete.' : 'No completed runs yet.', S.runs.length ? 'Open Run Monitor' : 'Simulate a quick sweep', S.runs.length ? 'App.go(5)' : 'App.demoSweep()')}`;
  const sorted = [...done].sort((a, b) => a.final - b.final); const best = sorted[0];
  const sel = S.runs.find(r => r.id === S.selRun) || best;
  const sw = sweptArgs();
  return `
  <h1>Results & Compare</h1>
  <p class="sub">${done.length} completed runs. Best: <b class="mono">${best.id}</b> with val loss <b>${best.final.toFixed(4)}</b>.</p>
  <div class="grid2">
    <div class="card"><h2>Validation loss curves</h2>${lossChart(done, 480, 240, sel.id)}</div>
    <div class="card"><h2>Parameter impact <span class="hint">(mean final loss per value)</span></h2>${impactHtml(done, sw)}</div>
  </div>
  <div class="card"><h2>Leaderboard</h2><div class="tablewrap"><table>
    <tr><th>Rank</th><th>Run</th>${sw.map(a => `<th class="mono">${a.name}</th>`).join('')}<th>Val loss</th><th>Rel. L2</th><th>Train time</th></tr>
    ${sorted.map((r, i) => `<tr class="click ${i === 0 ? 'best' : ''}" onclick="App.selRun('${r.id}')" style="${r.id === sel.id ? 'outline:1px solid var(--accent)' : ''}">
      <td>${i === 0 ? '🏆' : i + 1}</td><td class="mono">${r.id}</td>${sw.map(a => `<td class="mono">${fmtNum(r.cfg[a.name])}</td>`).join('')}
      <td class="mono">${r.final.toFixed(4)}</td><td class="mono">${(Math.sqrt(r.final) * 0.9).toFixed(3)}</td><td class="hint">${Math.round(r.duration / 60)} min</td></tr>`).join('')}
  </table></div></div>
  <div class="card"><div style="display:flex;justify-content:space-between;align-items:center"><h2>Field visualization: <span class="mono">${sel.id}</span></h2>
    <div style="display:flex;gap:8px"><select style="width:auto" onchange="App.drawFields(this.value)"><option>temperature</option><option>velocity</option><option>pressure</option></select>
    <button class="btn sm" onclick="App.toast('Mock: would open the 3D viewer')">Open 3D viewer</button></div></div>
    <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-top:10px">
      ${['Ground truth', 'Prediction', '|Error|'].map((t, k) => `<div><div class="hint" style="margin-bottom:4px">${t}</div><canvas id="fc${k}" width="260" height="170" style="width:100%;border-radius:6px;background:#000"></canvas></div>`).join('')}
    </div>
    <p class="hint">Mid-plane slice, test case 07. Config: <span class="mono">${esc(sel.label)}</span></p>
  </div>`;
};
function impactHtml(done, sw) {
  if (!sw.length) return '<p class="hint">No swept parameters.</p>';
  return sw.map(a => {
    const vals = sweepValues(a);
    const means = vals.map(v => { const rs = done.filter(r => r.cfg[a.name] === v); return [v, rs.length ? rs.reduce((s, r) => s + r.final, 0) / rs.length : null]; });
    const mx = Math.max(...means.map(m => m[1] || 0));
    return `<div style="margin-bottom:12px"><div class="mono" style="font-size:12px;margin-bottom:4px">${a.name}</div>
      ${means.map(([v, m]) => `<div style="display:grid;grid-template-columns:80px 1fr 60px;gap:8px;align-items:center;font-size:12px;margin:2px 0">
        <span class="mono hint">${fmtNum(v)}</span><div class="bar"><i style="width:${m ? m / mx * 100 : 0}%"></i></div><span class="mono">${m ? m.toFixed(4) : '—'}</span></div>`).join('')}</div>`;
  }).join('');
}

V.report = () => {
  const done = S.runs.filter(r => r.status === 'done');
  if (!done.length) return `<h1>Report</h1>${emptyState('A report needs at least one completed run.', 'Simulate a quick sweep', 'App.demoSweep()')}`;
  const sorted = [...done].sort((a, b) => a.final - b.final); const best = sorted[0]; const sw = sweptArgs();
  const failed = S.runs.filter(r => r.status === 'failed');
  return `
  <div class="noprint" style="display:flex;justify-content:space-between;align-items:center;margin-bottom:16px">
    <div><h1>Report</h1><p class="sub" style="margin:0">Auto-generated from the sweep. Edit the notes, then export or share.</p></div>
    <div style="display:flex;gap:8px"><button class="btn" onclick="App.downloadJson()">⬇ Configs + results (.json)</button>
    <button class="btn" onclick="App.toast('Mock: share link copied')">Share link</button><button class="btn primary" onclick="window.print()">Export PDF</button></div>
  </div>
  <div class="report">
    <div class="muted" style="font-size:12px">AXLE · Cleanroom Step 2 · ${new Date().toLocaleDateString()}</div>
    <h1 style="margin-top:6px">sweep_demo_01: hyperparameter study</h1>
    <p class="muted">Dataset <b>${esc(S.dataset?.name || 'cleanroom_new')}</b> (${S.dataset?.cases || 90} cases, split ${S.dataset?.split || 80}/${(100 - (S.dataset?.split || 80)) / 2}/${(100 - (S.dataset?.split || 80)) / 2}).
      ${S.runs.length} runs launched, ${done.length} completed, ${failed.length} diverged.
      Swept: ${sw.map(a => `<b>${a.name}</b> ∈ {${sweepValues(a).map(fmtNum).join(', ')}}`).join('; ') || 'none'}.</p>
    <h2 style="margin-top:22px">Key result</h2>
    <p>Best configuration <b>${best.id}</b> reached validation loss <b>${best.final.toFixed(4)}</b>
      (${((1 - best.final / sorted.at(-1).final) * 100).toFixed(0)}% lower than the worst completed run).</p>
    <div style="display:grid;grid-template-columns:1.3fr 1fr;gap:24px;margin-top:10px">
      <div>${lossChart(done, 440, 200, best.id, true)}</div>
      <div><table><tr><th>Parameter</th><th>Best value</th></tr>
        ${S.args.filter(a => a.sw.on || ['lr', 'epochs', 'model'].includes(a.name)).map(a => `<tr><td class="mono">${a.name}</td><td class="mono"><b>${fmtNum(best.cfg[a.name])}</b></td></tr>`).join('')}
      </table></div>
    </div>
    <h2 style="margin-top:22px">Top runs</h2>
    <table><tr><th>Run</th>${sw.map(a => `<th>${a.name}</th>`).join('')}<th>Val loss</th></tr>
      ${sorted.slice(0, 5).map(r => `<tr><td class="mono">${r.id}</td>${sw.map(a => `<td class="mono">${fmtNum(r.cfg[a.name])}</td>`).join('')}<td class="mono">${r.final.toFixed(4)}</td></tr>`).join('')}
    </table>
    ${failed.length ? `<h2 style="margin-top:22px">Issues</h2><ul>${failed.map(r => `<li><span class="mono">${r.id}</span> (${esc(r.label)}): ${esc(r.error)}</li>`).join('')}</ul>` : ''}
    <h2 style="margin-top:22px">Notes</h2>
    <textarea rows="4" style="background:#fff;color:#222;border-color:#ddd;font-family:inherit" placeholder="Add interpretation, next steps…" onchange="App.setNotes(this.value)">${esc(S.notes)}</textarea>
  </div>`;
};

function emptyState(msg, btn, fn) {
  return `<div class="card" style="text-align:center;padding:36px"><p class="hint">${msg}</p><button class="btn primary" onclick="${fn}">${btn}</button></div>`;
}

/* ---------------------------------------------------------------- charts */
function lossChart(runs, W, H, hi, light) {
  const pad = { l: 44, r: 10, t: 10, b: 22 };
  const pts = runs.flatMap(r => r.curve.filter(v => !isNaN(v)));
  if (!pts.length) return '<p class="hint">Waiting for data…</p>';
  const lo = Math.log10(Math.min(...pts) * 0.9), up = Math.log10(Math.max(...pts) * 1.1);
  const maxLen = Math.max(...runs.map(r => Math.max(r.curve.length, 100 / r.speed)));
  const x = i => pad.l + i / maxLen * (W - pad.l - pad.r);
  const y = v => pad.t + (1 - (Math.log10(v) - lo) / (up - lo)) * (H - pad.t - pad.b);
  const grid = [0, 0.5, 1].map(t => { const v = 10 ** (lo + t * (up - lo)); return `<line x1="${pad.l}" x2="${W - pad.r}" y1="${y(v)}" y2="${y(v)}" stroke="${light ? '#e5e5e5' : '#252a32'}"/><text x="4" y="${y(v) + 3}">${v.toExponential(1)}</text>`; }).join('');
  const lines = runs.map(r => {
    const d = r.curve.map((v, i) => isNaN(v) ? '' : `${i ? 'L' : 'M'}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join('');
    const strong = !hi || r.id === hi;
    return `<path d="${d}" fill="none" stroke="${r.color}" stroke-width="${hi && r.id === hi ? 2.4 : 1.3}" opacity="${strong ? 1 : 0.35}"/>`;
  }).join('');
  return `<svg viewBox="0 0 ${W} ${H}" width="100%">${grid}${lines}<text x="${W - pad.r - 40}" y="${H - 6}">epoch →</text></svg>
    <div class="legend">${runs.slice(0, 12).map(r => `<span><i style="background:${r.color}"></i>${r.id}</span>`).join('')}${runs.length > 12 ? `<span>+${runs.length - 12}</span>` : ''}</div>`;
}
function cmap(t) {
  const st = [[13, 8, 135], [126, 3, 168], [204, 71, 120], [248, 149, 64], [240, 249, 33]];
  t = Math.max(0, Math.min(1, t)) * (st.length - 1); const i = Math.min(st.length - 2, Math.floor(t)), f = t - i;
  return st[i].map((c, k) => Math.round(c + f * (st[i + 1][k] - c)));
}
function drawFields(field = 'temperature') {
  const sel = S.runs.find(r => r.id === S.selRun) || [...S.runs.filter(r => r.status === 'done')].sort((a, b) => a.final - b.final)[0];
  if (!sel || !$('#fc0')) return;
  const ph = { temperature: 0, velocity: 1.3, pressure: 2.4 }[field];
  const truth = (u, v) => 0.5 + 0.35 * Math.sin(3 * u + ph) * Math.cos(2.4 * v - ph) + 0.15 * Math.exp(-((u - 0.6) ** 2 + (v - 0.4) ** 2) * 18);
  const err = sel.final * 1.5;
  [0, 1, 2].forEach(k => {
    const c = $('#fc' + k), g = c.getContext('2d'), img = g.createImageData(c.width, c.height);
    for (let j = 0; j < c.height; j++) for (let i = 0; i < c.width; i++) {
      const u = i / c.width, v = j / c.height, t = truth(u, v);
      const p = t + err * (Math.sin(4 * u + hash(sel.id) * 6) * Math.cos(3 * v) + 0.5 * Math.exp(-((u - 0.3) ** 2 + (v - 0.7) ** 2) * 25));
      const val = k === 0 ? t : k === 1 ? p : Math.abs(p - t) / (err * 1.5 + 1e-9);
      const [r, gg, b] = cmap(val); const o = (j * c.width + i) * 4;
      img.data[o] = r; img.data[o + 1] = gg; img.data[o + 2] = b; img.data[o + 3] = 255;
    }
    g.putImageData(img, 0, 0);
  });
}

/* ---------------------------------------------------------------- actions */
function render() {
  renderNav();
  $('#view').innerHTML = V[STEPS[S.step].id]();
  if (STEPS[S.step].id === 'runs') renderRunsLive();
  if (STEPS[S.step].id === 'results') drawFields();
  if (STEPS[S.step].id === 'upload') bindDrop();
  updateQueuePill();
}
function bindDrop() {
  const d = $('#drop'); if (!d) return;
  d.ondragover = e => { e.preventDefault(); d.classList.add('over'); };
  d.ondragleave = () => d.classList.remove('over');
  d.ondrop = e => { e.preventDefault(); d.classList.remove('over'); App.addFiles(e.dataTransfer.files); };
}
function simulateUpload(onDone) {
  const iv = setInterval(() => {
    let all = true;
    S.files.forEach(f => { if (f.pct < 100) { f.pct = Math.min(100, f.pct + 8 + Math.random() * 18); all = false; } });
    const fl = $('#filelist'); if (fl) fl.innerHTML = fileListHtml();
    if (all) { clearInterval(iv); onDone(); }
  }, 120);
}
function makeDataset(name, format, cases) {
  S.dataset = { name, format, cases, points: '163k', split: 80, exclude: '', fields: SAMPLE_FIELDS.map(f => [...f]) };
}
function animateBar(key, then) {
  const iv = setInterval(() => {
    S.prep[key] = Math.min(100, S.prep[key] + 4 + Math.random() * 6);
    if (STEPS[S.step].id === 'prep') render();
    if (S.prep[key] >= 100) { clearInterval(iv); then(); }
  }, 90);
}

window.App = {
  go, toast, reset() { clearInterval(ticker); ticker = null; S = fresh(); render(); toast('Mock state reset'); },
  addFiles(list) {
    const arr = [...list]; if (!arr.length) return;
    arr.forEach(f => S.files.push({ name: f.webkitRelativePath || f.name, size: f.size, pct: 0 }));
    const ext = (arr[0].name.split('.').pop() || '').toUpperCase();
    simulateUpload(() => { makeDataset(arr[0].name.replace(/\.[^.]+$/, ''), ['VTK', 'VTU', 'NPZ', 'H5', 'CSV'].includes(ext) ? ext : 'NPZ', Math.max(arr.length, 12)); render(); toast('Upload complete: format detected, fields extracted'); });
    render();
  },
  sampleData(stay) {
    S.files = [['case_000-089.npz.zip', 2.4e9], ['mesh_fine.vtu', 3.1e8], ['metadata.json', 4200]].map(([name, size]) => ({ name, size, pct: 0 }));
    if (stay) { S.files.forEach(f => f.pct = 100); makeDataset('cleanroom_new', 'NPZ', 90); render(); return; }
    render(); simulateUpload(() => { makeDataset('cleanroom_new', 'NPZ', 90); render(); toast('Sample dataset loaded: 90 cases, 9 fields'); });
  },
  pickDir(name, fmt, cases) { S.files = []; makeDataset(name, fmt, cases); render(); toast(`Using existing directory ${name}`); },
  cycleRole(i) { const f = S.dataset.fields[i]; f[1] = { in: 'out', out: 'skip', skip: 'in' }[f[1]]; render(); },
  setSplit(v) { S.dataset.split = +v; $('#splitLbl').textContent = `${v}/${(100 - v) / 2}/${(100 - v) / 2}`; },
  ds(k, v) { S.dataset[k] = v; },
  prepOpt(k, v) { S.prep[k] = v; render(); },
  runPrep() {
    S.prep = { ...S.prep, h5: 0, pt: 0, running: true }; render();
    animateBar('h5', () => animateBar('pt', () => {
      S.prep.running = false;
      const dd = S.args.find(a => a.name === 'data_dir'); if (dd) dd.value = `/data/axle/${S.dataset.name}/pt`;
      render(); toast('Dataset ready for training');
    }));
  },
  scriptTab(t) { if ($('#src')) S.scriptSrc = $('#src').value; S.scriptTab = t; render(); },
  loadPy(f) { if (!f) return; f.text().then(t => { S.scriptSrc = t; S.scriptTab = 'paste'; App.parse(); }); },
  parse() {
    if ($('#src')) S.scriptSrc = $('#src').value;
    const args = parseArgparse(S.scriptSrc);
    if (!args.length) { toast('No add_argument(...) calls found'); return; }
    S.args = args;
    const dd = S.args.find(a => a.name === 'data_dir'); if (dd && S.prep.pt >= 100) dd.value = `/data/axle/${S.dataset.name}/pt`;
    render(); toast(`Generated ${args.length} form fields from argparse`);
  },
  quickParse() { S.scriptSrc = SAMPLE_SCRIPT; S.args = parseArgparse(SAMPLE_SCRIPT); render(); },
  setArg(i, el) {
    const a = S.args[i];
    a.value = a.kind === 'bool' ? el.checked : (a.kind === 'int' || a.kind === 'float') ? Number(el.value) : el.value;
    if (a.kind === 'bool') el.parentElement.lastChild.textContent = ' ' + (a.value ? 'enabled' : 'disabled');
    const c = $('#cmdprev'); if (c) c.textContent = cliFor(Object.fromEntries(S.args.map(x => [x.name, x.value])));
    refreshSweep();
  },
  toggleSweep(i) {
    const a = S.args[i]; a.sw.on = !a.sw.on;
    if (a.sw.on && (a.kind === 'int' || a.kind === 'float') && !a.sw.list) {
      const v = Number(a.value) || 1; a.sw.list = a.kind === 'int' ? [Math.max(1, Math.round(v / 2)), v, v * 2].join(', ') : [v / 2, v, v * 2].map(x => +x.toPrecision(3)).join(', ');
    }
    render();
  },
  setSw(i, k, v) { S.args[i].sw[k] = v; render(); },
  selSw(i, v, on) { const s = S.args[i].sw.sel; const idx = s.indexOf(v); if (on && idx < 0) s.push(v); if (!on && idx >= 0) s.splice(idx, 1); refreshSweep(); },
  setStrategy(s) { S.strategy = s; refreshSweep(); },
  setN(n) { S.randomN = Math.max(1, +n); refreshSweep(); },
  setSeeds(n) { S.seeds = Math.max(1, Math.min(10, +n)); refreshSweep(); },
  preset(p) {
    const A = n => S.args.find(a => a.name === n);
    if (p === 'clear') S.args.forEach(a => a.sw.on = false);
    if (p === 'lr' && A('lr')) Object.assign(A('lr').sw, { on: true, mode: 'log', a: '1e-4', b: '1e-2', n: 4 });
    if (p === 'arch') { if (A('n_layers')) Object.assign(A('n_layers').sw, { on: true, mode: 'list', list: '4, 8' }); if (A('n_hidden')) Object.assign(A('n_hidden').sw, { on: true, mode: 'list', list: '128, 256' }); }
    if (p === 'models' && A('model')) Object.assign(A('model').sw, { on: true, sel: ['transolver', 'fno', 'unet'] });
    render();
  },
  showCli(i) { const c = expandConfigs()[i]; const el = $('#cfgTable'); el.insertAdjacentHTML('afterbegin', `<div class="cmd" style="margin-bottom:10px">${esc(cliFor(c))}</div>`); },
  sched(k, v) { S.sched[k] = v; if (['mode', 'recur'].includes(k)) render(); else if (STEPS[S.step].id === 'launch') render(); },
  launch() {
    const n = createRuns();
    toast(S.sched.mode === 'now' ? `${n} runs queued on ${S.sched.target}` : `${n} runs scheduled (${S.batches.at(-1).when})`);
    if (S.sched.mode === 'now') go(5); else render();
  },
  startNow(b) { S.runs.forEach(r => { if (r.batch === b && r.status === 'scheduled') r.status = 'queued'; }); startTicker(); toast('Trigger fired: runs queued'); go(5); },
  cancelBatch(b) { S.runs = S.runs.filter(r => r.batch !== b); S.batches = S.batches.filter(x => x.id !== b); render(); toast('Scheduled batch cancelled'); },
  openRun(id) { S.selRun = id; go(6); },
  selRun(id) { S.selRun = id; render(); },
  drawFields,
  demoSweep() {
    if (!S.dataset) makeDataset('cleanroom_new', 'NPZ', 90);
    S.prep.h5 = S.prep.pt = 100; if (!S.args.length) S.args = parseArgparse(SAMPLE_SCRIPT);
    App.preset('lr'); App.preset('arch'); S.sched.mode = 'now'; S.sched.conc = 6;
    createRuns(); toast('Running a demo sweep…'); go(5);
  },
  setNotes(v) { S.notes = v; },
  downloadJson() {
    const data = S.runs.map(r => ({ id: r.id, status: r.status, config: r.cfg, val_loss: r.status === 'done' ? r.final : null, cli: cliFor(r.cfg) }));
    const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }));
    a.download = 'sweep_demo_01_results.json'; a.click();
  },
};
function refreshSweep() {
  const s = $('#sweepSummary'); if (s) s.innerHTML = sweepSummary();
  const t = $('#cfgTable'); if (t) t.innerHTML = cfgTable();
}

$('#prev').onclick = () => go(S.step - 1);
$('#next').onclick = () => go(S.step + 1);
render();
})();
