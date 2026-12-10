/** Settings modal: theme, sampling, knowledge retrieval, model choice, data controls. */

import type { ModelInfo } from '../engine/model';
import { el, escapeHtml, openModal, toast } from './dom';

export interface Settings {
  theme: 'dark' | 'light' | 'system';
  webSearch: boolean;
  temperature: number;
  topK: number;
  topP: number;
  repetitionPenalty: number;
  maxTokens: number;
  knowledgeTopN: number;
  useKnowledge: boolean;
  autoLoadModel: boolean;
  modelId: string;
}

export const DEFAULT_SETTINGS: Settings = {
  theme: 'light',
  webSearch: false,
  temperature: 0.8,
  topK: 40,
  topP: 0.92,
  repetitionPenalty: 1.15,
  maxTokens: 96,
  knowledgeTopN: 3,
  useKnowledge: true,
  autoLoadModel: false,
  modelId: '',
};

export interface SettingsProps {
  settings: Settings;
  models: ModelInfo[];
  currentModelId: string | null;
  deviceLabel: string;
  onSave: (settings: Settings) => void | Promise<void>;
  onUnload: () => void;
  onClearConversations: () => void | Promise<void>;
}

export function openSettings(props: SettingsProps): void {
  const modal = el('div', { class: 'modal' });
  const s = props.settings;

  modal.innerHTML = `
    <div class="modal-head">
      <h2>Settings</h2>
      <button class="icon-btn" type="button" data-close aria-label="Close">✕</button>
    </div>

    <h2 style="margin-top:0;font-size:13px;color:var(--muted)">Generation</h2>
    <div class="row">
      <div class="field">
        <label for="set-temp">Temperature <span id="v-temp">${s.temperature}</span></label>
        <input id="set-temp" type="range" min="0.1" max="1.6" step="0.05" value="${s.temperature}" />
        <span class="hint">Higher = more varied, lower = more repetitive.</span>
      </div>
      <div class="field">
        <label for="set-max">Max new tokens <span id="v-max">${s.maxTokens}</span></label>
        <input id="set-max" type="range" min="16" max="160" step="8" value="${s.maxTokens}" />
        <span class="hint">Clamped to the model's context window.</span>
      </div>
    </div>
    <div class="row">
      <div class="field">
        <label for="set-topk">Top-k</label>
        <input id="set-topk" type="number" min="0" max="4096" step="1" value="${s.topK}" />
      </div>
      <div class="field">
        <label for="set-topp">Top-p</label>
        <input id="set-topp" type="number" min="0.1" max="1" step="0.01" value="${s.topP}" />
      </div>
      <div class="field">
        <label for="set-rep">Repetition penalty</label>
        <input id="set-rep" type="number" min="1" max="2" step="0.01" value="${s.repetitionPenalty}" />
      </div>
    </div>

    <h2 style="font-size:13px;color:var(--muted)">Knowledge and search</h2>
    <label class="checkbox"><input id="set-kb" type="checkbox" ${s.useKnowledge ? 'checked' : ''} /> Retrieve passages from the local knowledge index</label>
    <label class="checkbox" style="margin-top:6px"><input id="set-web" type="checkbox" ${s.webSearch ? 'checked' : ''} /> Use live web search (Wikipedia) for fact questions</label>
    <p class="hint">Web search sends the search words to Wikipedia and reads the article opening. It is off by default.</p>
    <div class="row" style="margin-top:10px">
      <div class="field">
        <label for="set-kbn">Passages per question</label>
        <input id="set-kbn" type="number" min="1" max="5" step="1" value="${s.knowledgeTopN}" />
        <span class="hint">Retrieved context is prompt input, not training.</span>
      </div>
    </div>

    <h2 style="font-size:13px;color:var(--muted)">Model</h2>
    <div class="field">
      <label for="set-model">Model</label>
      <select id="set-model">
        ${props.models
          .map(
            (m) =>
              `<option value="${escapeHtml(m.id)}" ${m.id === (props.currentModelId ?? '') ? 'selected' : ''}>${escapeHtml(m.label)}</option>`,
          )
          .join('')}
      </select>
      <span class="hint">Execution: ${escapeHtml(props.deviceLabel)}</span>
    </div>
    <label class="checkbox"><input id="set-auto" type="checkbox" ${s.autoLoadModel ? 'checked' : ''} /> Load the model automatically when the page opens</label>

    <h2 style="font-size:13px;color:var(--muted)">Appearance</h2>
    <div class="field">
      <label for="set-theme">Theme</label>
      <select id="set-theme">
        ${(['dark', 'light', 'system'] as const)
          .map((t) => `<option value="${t}" ${t === s.theme ? 'selected' : ''}>${t}</option>`)
          .join('')}
      </select>
    </div>

    <h2 style="font-size:13px;color:var(--muted)">Data</h2>
    <div class="row">
      <button class="btn btn-ghost" id="set-unload" type="button">Unload model from memory</button>
      <button class="btn btn-danger" id="set-clear" type="button">Delete all conversations</button>
    </div>
    <p class="hint" style="margin-top:8px">Conversations and cached weights live in this browser's IndexedDB. Nothing is uploaded.</p>

    <div class="modal-foot">
      <button class="btn btn-ghost" type="button" data-close>Cancel</button>
      <button class="btn btn-primary" type="button" id="set-save">Save settings</button>
    </div>`;

  const close = openModal(modal);
  modal.querySelectorAll('[data-close]').forEach((button) => button.addEventListener('click', close));

  const temp = modal.querySelector<HTMLInputElement>('#set-temp')!;
  const tempLabel = modal.querySelector<HTMLElement>('#v-temp')!;
  temp.addEventListener('input', () => (tempLabel.textContent = temp.value));
  const max = modal.querySelector<HTMLInputElement>('#set-max')!;
  const maxLabel = modal.querySelector<HTMLElement>('#v-max')!;
  max.addEventListener('input', () => (maxLabel.textContent = max.value));

  modal.querySelector('#set-unload')?.addEventListener('click', () => {
    props.onUnload();
    toast('Model unloaded');
    close();
  });
  modal.querySelector('#set-clear')?.addEventListener('click', () => {
    if (window.confirm('Delete every stored conversation? This cannot be undone.')) {
      void props.onClearConversations();
      close();
    }
  });

  modal.querySelector('#set-save')?.addEventListener('click', () => {
    const next: Settings = {
      theme: modal.querySelector<HTMLSelectElement>('#set-theme')!.value as Settings['theme'],
      temperature: clamp(parseFloat(temp.value), 0.1, 1.6, DEFAULT_SETTINGS.temperature),
      topK: Math.round(clamp(parseFloat(modal.querySelector<HTMLInputElement>('#set-topk')!.value), 0, 4096, 40)),
      topP: clamp(parseFloat(modal.querySelector<HTMLInputElement>('#set-topp')!.value), 0.1, 1, 0.92),
      repetitionPenalty: clamp(parseFloat(modal.querySelector<HTMLInputElement>('#set-rep')!.value), 1, 2, 1.15),
      maxTokens: Math.round(clamp(parseFloat(max.value), 8, 160, 96)),
      knowledgeTopN: Math.round(clamp(parseFloat(modal.querySelector<HTMLInputElement>('#set-kbn')!.value), 1, 5, 3)),
      useKnowledge: modal.querySelector<HTMLInputElement>('#set-kb')!.checked,
      webSearch: modal.querySelector<HTMLInputElement>('#set-web')!.checked,
      autoLoadModel: modal.querySelector<HTMLInputElement>('#set-auto')!.checked,
      modelId: modal.querySelector<HTMLSelectElement>('#set-model')!.value,
    };
    void props.onSave(next);
    close();
  });
}

function clamp(value: number, min: number, max: number, fallback: number): number {
  if (!Number.isFinite(value)) return fallback;
  return Math.min(max, Math.max(min, value));
}
