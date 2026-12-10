/**
 * PARI model dashboard.
 *
 * Every value is labelled for what it is: measured during training on the
 * training machine, measured right now in this browser, or a documented
 * estimate (for example memory footprint derived from tensor shapes).
 */

import type { DeviceCaps } from '../engine/device';
import { executionLabel } from '../engine/device';
import type { ModelCard, ModelInfo, PariEngine } from '../engine/model';
import type { KnowledgeBase } from '../knowledge/index';
import type { SessionMetrics } from '../state/metrics';
import { averageSpeed } from '../state/metrics';
import { el, escapeHtml, formatBytes, formatNumber, timeAgo } from './dom';

export interface DashboardProps {
  caps: DeviceCaps;
  card: ModelCard | null;
  model: ModelInfo | null;
  engine: PariEngine | null;
  metrics: SessionMetrics;
  knowledge: KnowledgeBase;
  storage: { usage: number; quota: number } | null;
  engineLoadedAt: number | null;
  onLoadModel: () => void;
  onUnloadModel: () => void;
  onOpenSettings: () => void;
}

function stat(label: string, value: string, note?: string, kind?: 'real' | 'estimate'): string {
  return `<div class="stat">
    <div class="stat-label">${escapeHtml(label)}</div>
    <div class="stat-value">${escapeHtml(value)}</div>
    ${note ? `<div class="stat-note ${kind ?? ''}">${escapeHtml(note)}</div>` : ''}
  </div>`;
}

function lossChart(history: { step: number; train_loss: number; val_loss: number }[]): string {
  if (!history || history.length < 2) {
    return '<p class="stat-note">Not enough validation points to plot yet.</p>';
  }
  const w = 640;
  const h = 150;
  const pad = 10;
  const values = history.flatMap((p) => [p.train_loss, p.val_loss]);
  const min = Math.min(...values);
  const max = Math.max(...values);
  const x = (i: number) => pad + (i / (history.length - 1)) * (w - pad * 2);
  const y = (v: number) => h - pad - ((v - min) / (max - min || 1)) * (h - pad * 2);
  const line = (key: 'train_loss' | 'val_loss') =>
    history.map((p, i) => `${x(i).toFixed(1)},${y(p[key]).toFixed(1)}`).join(' ');
  return `<svg class="spark" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" role="img" aria-label="Training and validation loss">
      <polyline points="${line('train_loss')}" fill="none" stroke="var(--accent)" stroke-width="2" />
      <polyline points="${line('val_loss')}" fill=" none" stroke="var(--warn)" stroke-width="2" stroke-dasharray="5 4" />
    </svg>
    <div class="msg-tools">
      <span style="color:var(--accent)">● train loss</span>
      <span style="color:var(--warn)">● validation loss</span>
      <span>${history.length} evaluations · ${history[0].step}–${history[history.length - 1].step} steps</span>
    </div>`;
}

function dataPanel(card: ModelCard): string {
  const rows = (card.training as { data?: { sources?: { id: string; license: string; docs: number; status: string }[]; train_tokens?: number; val_tokens?: number } }).data;
  if (!rows?.sources?.length) {
    return '<p class="stat-note">Dataset provenance is recorded in training/data/tokens/meta.json.</p>';
  }
  return `<table class="table">
    <thead><tr><th>Dataset</th><th>Domain</th><th>Docs</th><th>Licence</th><th>Status</th></tr></thead>
    <tbody>${rows.sources
      .map(
        (s) => `<tr>
          <td>${escapeHtml(s.id)}</td>
          <td>${escapeHtml((s as unknown as { domain?: string }).domain ?? 'none')}</td>
          <td>${formatNumber(s.docs)}</td>
          <td>${escapeHtml(s.license)}</td>
          <td><span class="pill ${s.status === 'ready' ? 'ok' : 'warn'}">${escapeHtml(s.status)}</span></td>
        </tr>`,
      )
      .join('')}</tbody>
  </table>
  <p class="stat-note real">Tokenised corpus actually used: ${formatNumber(rows.train_tokens ?? 0)} training tokens, ${formatNumber(
    rows.val_tokens ?? 0,
  )} held-out validation tokens.</p>`;
}

export function renderDashboard(props: DashboardProps): HTMLElement {
  const { card, engine, caps, metrics, knowledge, storage } = props;
  const page = el('div', { class: 'page' });

  const header = `
    <h1>PARI model dashboard</h1>
    <p class="lede">Training measurements come from the training run that produced these weights. Inference measurements come from this browser, right now.</p>`;

  if (!card || !engine) {
    page.innerHTML = `${header}
      <div class="panel">
        <p><strong>No model is loaded.</strong> The dashboard reports live values once PARI's ONNX weights are in memory.</p>
        <div class="row" style="margin-top:12px">
          <button class="btn btn-primary" id="dash-load" type="button">Load PARI weights</button>
          <button class="btn btn-ghost" id="dash-settings" type="button">Settings</button>
        </div>
        ${props.model ? `<p class="stat-note" style="margin-top:12px">Catalog entry: <strong>${escapeHtml(props.model.label)}</strong></p>` : ''}
      </div>`;
    page.querySelector('#dash-load')?.addEventListener('click', props.onLoadModel);
    page.querySelector('#dash-settings')?.addEventListener('click', props.onOpenSettings);
    return page;
  }

  const t = card.training;
  const avg = averageSpeed(metrics);
  const progress = t.max_steps ? Math.min(100, (t.steps / t.max_steps) * 100) : 0;
  const cacheBytes = engine.cacheBytes;
  const contextTokens = engine.positionsUsed;

  page.innerHTML = `${header}

  <h2>Model</h2>
  <div class="stat-grid">
    ${stat('Model', `${card.name} ${card.version}`, card.id)}
    ${stat('Parameters', formatNumber(card.parameters), 'sum of all weight tensors', 'real')}
    ${stat('Weights on disk', formatBytes(card.weights_bytes), 'single ONNX file', 'real')}
    ${stat('Vocabulary', `${formatNumber(card.vocab_size)} tokens`, 'byte-level BPE, trained here', 'real')}
    ${stat('Context window', `${card.context_window} tokens`, 'RoPE positions', 'real')}
    ${stat('Execution', executionLabel(caps, engine.backend), engine.backend === 'webgpu' ? 'GPU kernels' : 'CPU SIMD kernels', 'real')}
    ${stat('Inference speed', metrics.lastTokensPerSecond ? `${metrics.lastTokensPerSecond.toFixed(1)} tok/s` : 'not measured', metrics.lastTokensPerSecond ? 'last generation in this browser' : 'run a prompt to measure', 'real')}
    ${stat('Average speed', avg ? `${avg.toFixed(1)} tok/s` : 'none', `${metrics.speedHistory.length} generation${metrics.speedHistory.length === 1 ? '' : 's'} this profile`, 'real')}
    ${stat('Load time', `${engine.loadSeconds.toFixed(2)} s`, engine.weightsFromCache ? 'weights served from IndexedDB' : 'weights downloaded', 'real')}
    ${stat('KV cache now', formatBytes(cacheBytes), `${contextTokens} positions used`, 'estimate')}
  </div>

  <h2>Training</h2>
  <div class="panel">
    <div class="kv">
      <dt>Status</dt><dd>${escapeHtml(t.status)}, ${formatNumber(t.steps)} / ${t.max_steps ? formatNumber(t.max_steps) : 'none'} steps</dd>
      <dt>Tokens processed</dt><dd>${formatNumber(t.tokens_seen)}</dd>
      <dt>Training loss</dt><dd>${t.train_loss ?? 'none'} <span class="stat-note">(cross-entropy, mean of last 20 logged steps)</span></dd>
      <dt>Validation loss</dt><dd>${t.val_loss ?? 'none'} · perplexity ${t.val_perplexity ?? 'none'}</dd>
      <dt>Optimiser</dt><dd>${escapeHtml(t.optimizer)} · lr ${t.learning_rate} · batch ${t.batch_size}</dd>
      <dt>Initialisation</dt><dd>${escapeHtml(t.init)}</dd>
      <dt>Hardware</dt><dd>${escapeHtml(t.hardware)}</dd>
      <dt>Completed</dt><dd>${t.completed_at ? escapeHtml(t.completed_at) : 'in progress'}</dd>
    </div>
    <div class="progress" style="margin-top:12px"><div class="progress-bar" style="width:${progress.toFixed(1)}%"></div></div>
    <p class="stat-note">${progress.toFixed(0)}% of the configured step budget. These numbers are read from the checkpoint and training log written during the real run.</p>
    ${lossChart(t.history)}
  </div>

  <h2>Architecture</h2>
  <div class="panel">
    <dl class="kv">
      <dt>Type</dt><dd>${escapeHtml(card.architecture)}</dd>
      <dt>Layers / heads</dt><dd>${card.config.n_layers} layers · ${card.config.n_heads} heads · head dim ${card.config.d_model / card.config.n_heads}</dd>
      <dt>d_model / d_ff</dt><dd>${card.config.d_model} / ${card.config.d_ff}</dd>
      <dt>Positional encoding</dt><dd>rotary (RoPE), theta ${card.config.rope_theta}</dd>
      <dt>Weights SHA-256</dt><dd style="font-family:var(--mono);font-size:11px;word-break:break-all">${escapeHtml(card.weights_sha256)}</dd>
      <dt>Exported</dt><dd>${escapeHtml(card.exported_at)}</dd>
    </dl>
  </div>

  <h2>Training data</h2>
  <div class="panel">${dataPanel(card)}</div>

  <h2>Model download &amp; storage</h2>
  <div class="panel">
    <dl class="kv">
      <dt>Download status</dt><dd>${engine.weightsFromCache ? 'cached in IndexedDB, works offline' : 'loaded for this session'}</dd>
      <dt>Storage used</dt><dd>${storage ? `${formatBytes(storage.usage)} of ${formatBytes(storage.quota)} (${((storage.usage / Math.max(storage.quota, 1)) * 100).toFixed(1)}%)` : 'browser does not report it'}</dd>
      <dt>Session generated</dt><dd>${formatNumber(metrics.generatedTokens)} tokens over ${formatNumber(metrics.requests)} request${metrics.requests === 1 ? '' : 's'}</dd>
      <dt>Last generation</dt><dd>${metrics.lastGenerationAt ? timeAgo(metrics.lastGenerationAt) : 'none'}${metrics.lastPromptTokens ? ` · prompt ${metrics.lastPromptTokens} tokens` : ''}</dd>
    </dl>
    <div class="row" style="margin-top:12px">
      <button class="btn btn-ghost" id="dash-unload" type="button">Unload model</button>
      <button class="btn btn-ghost" id="dash-reload" type="button">Reload weights</button>
      <button class="btn btn-ghost" id="dash-settings2" type="button">Settings</button>
    </div>
    <p class="stat-note">Reloading fetches the ONNX file again from this site's own /weights directory. No inference request leaves the device.</p>
  </div>

  <h2>Knowledge index</h2>
  <div class="panel">
    <dl class="kv">
      <dt>Status</dt><dd>${
        knowledge.loadError
          ? `<span class="pill err">unavailable</span> ${escapeHtml(knowledge.loadError)}`
          : knowledge.ready
            ? '<span class="pill ok">ready</span>'
            : '<span class="pill warn">loading</span>'
      }</dd>
      <dt>Passages</dt><dd>${formatNumber(knowledge.chunkCount)} (${formatNumber(knowledge.builtInCount)} shipped · ${formatNumber(knowledge.userCount)} added by you)</dd>
      <dt>Sources</dt><dd>${escapeHtml(
        (knowledge.manifest?.sources ?? []).map((s) => `${s.id} (${s.license})`).join(', ') || 'none',
      )}</dd>
      <dt>Index build</dt><dd>${knowledge.indexBuildMs ? `${(knowledge.indexBuildMs / 1000).toFixed(2)} s in this browser` : 'none'}</dd>
      <dt>Built at</dt><dd>${knowledge.manifest ? escapeHtml(knowledge.manifest.built_at) : 'none'}</dd>
    </dl>
    <p class="stat-note">Retrieval context only. These documents are never described as neural training data and do not change PARI's weights.</p>
  </div>

  <h2>Tokenizer</h2>
  <div class="panel">
    <div class="field">
      <label for="tok-input">Inspect the tokenizer</label>
      <input id="tok-input" type="text" value="PARI runs in your browser." />
    </div>
    <div id="tok-output" class="stat-note" style="font-family:var(--mono);font-size:12px;white-space:pre-wrap"></div>
  </div>

  <h2>Honesty notes</h2>
  <div class="panel">
    <ul>${card.honesty.map((line) => `<li>${escapeHtml(line)}</li>`).join('')}</ul>
  </div>`;

  const tokInput = page.querySelector<HTMLInputElement>('#tok-input');
  const tokOutput = page.querySelector<HTMLDivElement>('#tok-output');
  const renderTokens = () => {
    if (!tokInput || !tokOutput) return;
    const ids = engine.tokenizer.encode(tokInput.value);
    const pieces = ids.map((id) => `${id}:${JSON.stringify(engine.tokenizer.tokenOf(id))}`);
    tokOutput.textContent = `${ids.length} tokens\n${pieces.join('  ')}`;
  };
  tokInput?.addEventListener('input', renderTokens);
  renderTokens();

  page.querySelector('#dash-unload')?.addEventListener('click', props.onUnloadModel);
  page.querySelector('#dash-reload')?.addEventListener('click', props.onLoadModel);
  page.querySelector('#dash-settings2')?.addEventListener('click', props.onOpenSettings);

  return page;
}
