/**
 * PARI application controller.
 *
 * Owns the engine lifecycle, conversation state, knowledge retrieval and the
 * chat view. All inference is local: `PariEngine` runs the ONNX graph on
 * WebGPU/WASM, and this file never calls a remote AI service.
 */

import { detectDevice, executionLabel, type DeviceCaps } from './engine/device';
import { listModels, PariEngine, type LoadProgress, type ModelCard, type ModelInfo } from './engine/model';
import { generate } from './engine/generate';
import { buildPrompt, looksFactual, looksRepetitive, type ChatMessage } from './engine/prompt';
import { KnowledgeBase, type SearchHit } from './knowledge/index';
import {
  ConversationStore,
  loadSetting,
  newId,
  saveSetting,
  titleFrom,
  type ChatMessageRecord,
  type Conversation,
  type SourceRef,
} from './state/conversations';
import { loadMetrics, saveMetrics, type SessionMetrics } from './state/metrics';
import { renderMarkdown } from './ui/markdown';
import { renderDashboard } from './ui/dashboard';
import { renderKnowledgeView } from './ui/knowledge-view';
import { openSettings, DEFAULT_SETTINGS, type Settings } from './ui/settings';
import { require$, el, toast, openModal, escapeHtml } from './ui/dom';
import { encodeText, decodeNumbers, formatEncoding } from './encoding/pari-encoding';
import { storageEstimate } from './engine/cache';
import { findCalculator } from './tools/calculator';
import { renderApiView } from './ui/api-view';

const BASE = import.meta.env.BASE_URL;

type View = 'chat' | 'dashboard' | 'knowledge' | 'encoding' | 'api';

const EXAMPLE_PROMPTS: { label: string; text: string }[] = [
  { label: 'Short story', text: 'Tell me a story about a small robot who wants a friend.' },
  { label: 'Science', text: 'Why is the sky blue?' },
  { label: 'Explanation', text: 'What is a neural network?' },
  { label: 'Arithmetic', text: 'What is 47 * 12?' },
];

export class PariApp {
  private caps!: DeviceCaps;
  private models: ModelInfo[] = [];
  private currentModel: ModelInfo | null = null;
  private card: ModelCard | null = null;
  private engine: PariEngine | null = null;
  private engineLoadedAt: number | null = null;

  private readonly knowledge = new KnowledgeBase();
  private readonly store = new ConversationStore();
  private settings: Settings = { ...DEFAULT_SETTINGS };
  private metrics: SessionMetrics = {
    requests: 0,
    generatedTokens: 0,
    lastTokensPerSecond: null,
    lastPromptTokens: null,
    lastBackend: null,
    lastGenerationAt: null,
    speedHistory: [],
  };

  private view: View = 'chat';
  private busy = false;
  private abort: AbortController | null = null;
  private storage: { usage: number; quota: number } | null = null;
  private paintPending = false;
  private loading: Promise<void> | null = null;

  async init(): Promise<void> {
    this.settings = { ...DEFAULT_SETTINGS, ...(await loadSetting<Partial<Settings>>('settings', {})) };
    this.metrics = await loadMetrics();
    this.applyTheme();

    await this.store.load();
    this.bindEvents();
    this.renderConvoList();

    this.caps = await detectDevice();
    this.setEngineChip('idle', 'Model not loaded');
    this.setBackendBadge(null);

    void this.knowledge.load(BASE, (message) => this.setStatus(message));

    this.showEmptyState();

    try {
      this.models = await listModels();
      this.currentModel = this.models.find((m) => m.id === this.settings.modelId) ?? this.models[0] ?? null;
      if (this.currentModel) this.settings.modelId = this.currentModel.id;
    } catch (error) {
      this.setStatus(`Model catalog unavailable: ${error instanceof Error ? error.message : String(error)}`);
    }

    if (this.store.list().length) {
      this.openConversation(this.store.list()[0].id);
    }

    if (this.settings.autoLoadModel && this.currentModel) {
      void this.loadModel();
    } else {
      this.setStatus('Model not loaded — press “Load model” to start.');
    }
  }

  // ------------------------------------------------------------------ events

  private bindEvents(): void {
    require$('#new-chat').addEventListener('click', () => this.newChat());

    document.querySelectorAll<HTMLButtonElement>('.nav-item').forEach((button) => {
      button.addEventListener('click', () => this.setView(button.dataset.view as View));
    });

    require$('#settings-btn').addEventListener('click', () => this.openSettingsModal());
    require$('#theme-btn').addEventListener('click', () => this.toggleTheme());
    require$('#engine-chip').addEventListener('click', () => {
      if (this.engine) this.setView('dashboard');
      else void this.loadModel();
    });

    require$('#menu-btn').addEventListener('click', () => this.toggleSidebar(true));
    require$('#scrim').addEventListener('click', () => this.toggleSidebar(false));

    const composer = require$<HTMLFormElement>('#composer');
    const prompt = require$<HTMLTextAreaElement>('#prompt');
    composer.addEventListener('submit', (event) => {
      event.preventDefault();
      const text = prompt.value.trim();
      if (!text) return;
      prompt.value = '';
      prompt.style.height = 'auto';
      void this.send(text);
    });
    prompt.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' && !event.shiftKey) {
        event.preventDefault();
        composer.requestSubmit();
      }
    });
    prompt.addEventListener('input', () => {
      prompt.style.height = 'auto';
      prompt.style.height = `${Math.min(prompt.scrollHeight, 180)}px`;
    });

    require$('#stop-btn').addEventListener('click', () => this.stop());
    require$('#clear-chat').addEventListener('click', () => {
      if (this.store.current()?.messages.length) void this.clearConversation();
    });
    require$('#knowledge-toggle').addEventListener('click', () => {
      this.settings.useKnowledge = !this.settings.useKnowledge;
      void saveSetting('settings', this.settings);
      this.renderKnowledgeToggle();
      toast(this.settings.useKnowledge ? 'Knowledge retrieval on' : 'Knowledge retrieval off');
    });

    require$('#load-cancel').addEventListener('click', () => this.abort?.abort());

    // Delegated controls inside the message list (copy, regenerate, sources).
    require$('#messages').addEventListener('click', (event) => {
      const target = event.target as HTMLElement;
      const copyCode = target.closest<HTMLButtonElement>('.code-copy');
      if (copyCode) {
        const code = copyCode.closest('.code-block')?.querySelector('code')?.textContent ?? '';
        void navigator.clipboard.writeText(code).then(() => {
          copyCode.textContent = 'Copied';
          window.setTimeout(() => (copyCode.textContent = 'Copy'), 1400);
        });
        return;
      }
      const action = target.closest<HTMLElement>('[data-action]')?.dataset.action;
      if (action === 'copy') void this.copyLastAssistant();
      if (action === 'regenerate') void this.regenerate();
      if (action === 'retry-model') void this.loadModel();
      if (action === 'show-source') {
        const convo = this.store.current();
        const messageId = target.closest<HTMLElement>('[data-message-id]')?.dataset.messageId;
        const index = Number(target.closest<HTMLElement>('[data-source-index]')?.dataset.sourceIndex ?? '-1');
        const message = convo?.messages.find((m) => m.id === messageId);
        const source = message?.meta?.retrieved?.[index];
        if (source) this.showSource(source);
      }
      const promptCard = target.closest<HTMLElement>('.prompt-card');
      if (promptCard?.dataset.prompt) void this.send(promptCard.dataset.prompt);
    });
  }

  private toggleSidebar(open: boolean): void {
    require$('#sidebar').classList.toggle('is-open', open);
    require$('#scrim').hidden = !open;
  }

  // ------------------------------------------------------------------ model

  async loadModel(): Promise<void> {
    if (!this.currentModel || this.busy) return;
    // Starting the load twice (auto-load on init plus a message sent while the
    // weights are still arriving) would create two sessions and two downloads.
    if (this.loading) return this.loading;
    this.loading = this.loadModelOnce();
    try {
      await this.loading;
    } finally {
      this.loading = null;
    }
  }

  private async loadModelOnce(): Promise<void> {
    const model = this.currentModel;
    if (!model) return;
    const controller = new AbortController();
    this.abort = controller;
    this.setEngineChip('busy', 'Loading PARI…');
    this.showLoadPanel('Loading PARI', 'Preparing…');
    try {
      const engine = await PariEngine.load(model, {
        caps: this.caps,
        signal: controller.signal,
        onProgress: (progress: LoadProgress) => this.updateLoadPanel(progress),
      });
      this.engine = engine;
      this.card = engine.card;
      this.engineLoadedAt = Date.now();
      this.hideLoadPanel();
      this.setEngineChip('ready', `${engine.card.name} ${engine.card.version} · ${executionLabel(this.caps, engine.backend)}`);
      this.setBackendBadge(engine.backend);
      void this.refreshStorage();
      toast(`PARI loaded on ${executionLabel(this.caps, engine.backend)}`);
      this.setStatus('');
      this.showEmptyStateIfEmpty();
      if (this.view === 'dashboard') this.renderCurrentView();
    } catch (error) {
      this.hideLoadPanel();
      if (error instanceof DOMException && error.name === 'AbortError') {
        this.setEngineChip('idle', 'Model not loaded');
        this.setStatus('Model loading cancelled.');
        return;
      }
      const message = error instanceof Error ? error.message : String(error);
      this.setEngineChip('error', 'Model failed to load');
      this.setStatus(`Could not load PARI: ${message}`);
      toast('Model loading failed');
    } finally {
      this.abort = null;
    }
  }

  private async unloadModel(): Promise<void> {
    if (!this.engine) return;
    await this.engine.dispose();
    this.engine = null;
    this.card = null;
    this.setEngineChip('idle', 'Model not loaded');
    this.setBackendBadge(null);
    this.showEmptyStateIfEmpty();
  }

  private showLoadPanel(title: string, message: string): void {
    require$('#loadpanel').hidden = false;
    require$('#load-title').textContent = title;
    require$('#load-msg').textContent = message;
    const bar = require$('#load-bar');
    bar.style.width = '0%';
    bar.classList.add('indeterminate');
    require$('#load-detail').textContent = '';
  }

  private updateLoadPanel(progress: LoadProgress): void {
    require$('#load-msg').textContent = progress.message;
    const bar = require$('#load-bar');
    if (progress.phase === 'weights' && progress.total > 0) {
      bar.classList.remove('indeterminate');
      bar.style.width = `${Math.min(100, (progress.loaded / progress.total) * 100).toFixed(1)}%`;
      require$('#load-detail').textContent = progress.fromCache ? 'from browser cache' : 'downloading';
    } else if (progress.phase === 'session') {
      bar.classList.remove('indeterminate');
      bar.style.width = '100%';
      require$('#load-detail').textContent = 'initialising runtime';
    }
  }

  private hideLoadPanel(): void {
    require$('#loadpanel').hidden = true;
  }

  // ------------------------------------------------------------------ chat

  private async ensureConversation(): Promise<Conversation> {
    const current = this.store.current();
    if (current) return current;
    return this.store.create('New conversation');
  }

  private newChat(): void {
    this.stop();
    this.store.currentId = null;
    this.setView('chat');
    this.showEmptyState();
    this.renderConvoList();
    this.toggleSidebar(false);
    require$<HTMLTextAreaElement>('#prompt').focus();
  }

  private openConversation(id: string): void {
    this.stop();
    this.store.currentId = id;
    this.setView('chat');
    this.renderConversation();
    this.renderConvoList();
    this.toggleSidebar(false);
  }

  private async send(text: string): Promise<void> {
    if (this.busy) return;
    if (!this.engine) {
      await this.loadModel();
      if (!this.engine) {
        this.setStatus('PARI is not loaded, so there is nothing to run. Try loading the model again.');
        return;
      }
    }

    const convo = await this.ensureConversation();
    // Exact arithmetic is delegated to the calculator tool rather than hoped for
    // from the model (and the result is shown as a tool card, never as model text).
    const calculation = findCalculator(text);
    const userMessage: ChatMessageRecord = {
      id: newId('m'),
      role: 'user',
      content: text,
      createdAt: Date.now(),
      meta: calculation ? { calculator: calculation } : undefined,
    };
    convo.messages.push(userMessage);
    if (convo.messages.filter((m) => m.role === 'user').length === 1) {
      convo.title = titleFrom(text);
      require$('#topbar-title').textContent = convo.title;
    }
    this.renderConvoList();

    // Arithmetic is answered by the calculator tool. A model this small cannot
    // compute, so asking it would only produce a confident wrong number next to
    // the correct one; the exact result is the answer.
    if (calculation) {
      convo.messages.push({
        id: newId('m'),
        role: 'assistant',
        content: `${calculation.expression} = ${calculation.result}`,
        createdAt: Date.now(),
        meta: { stopReason: 'calculator', calculator: calculation, usedKnowledge: false },
      });
      await this.store.save(convo);
      this.renderConversation();
      this.setStatus('Answered by the calculator tool — PARI\'s network was not called for this one.');
      return;
    }

    await this.store.save(convo);
    this.renderConversation();
    await this.runGeneration(convo);
  }

  private async runGeneration(convo: Conversation): Promise<void> {
    const engine = this.engine;
    if (!engine) return;

    const ctx = engine.contextWindow;
    const sampling = {
      temperature: this.settings.temperature,
      topK: this.settings.topK,
      topP: this.settings.topP,
      repetitionPenalty: this.settings.repetitionPenalty,
      maxTokens: Math.max(8, Math.min(this.settings.maxTokens, ctx - 40)),
      // A small model will sometimes emit end-of-sequence immediately. Forbidding
      // EOS for the first few tokens turns an empty reply into a real attempt.
      minTokens: 4,
    };

    const history: ChatMessage[] = convo.messages.map((m) => ({ role: m.role, content: m.content }));
    const lastUser = [...history].reverse().find((m) => m.role === 'user');
    const factual = Boolean(lastUser && looksFactual(lastUser.content));
    let hits: SearchHit[] = [];
    if (this.settings.useKnowledge && factual && lastUser && this.knowledge.ready) {
      this.setStatus('Searching the knowledge index…');
      hits = this.knowledge.search(lastUser.content, this.settings.knowledgeTopN);
    }

    const prompt = buildPrompt({
      messages: history,
      knowledge: hits.map((h) => ({
        id: h.doc.id,
        title: h.doc.title,
        text: h.doc.text,
        source: h.doc.source,
        url: h.doc.url,
        license: h.doc.license,
        score: h.score,
      })),
      tokenizer: engine.tokenizer,
      maxTokens: Math.max(24, ctx - sampling.maxTokens - 4),
      mode: factual ? 'qa' : 'continuation',
    });

    const assistant: ChatMessageRecord = {
      id: newId('m'),
      role: 'assistant',
      content: '',
      createdAt: Date.now(),
      meta: {
        modelId: engine.card.id,
        backend: engine.backend,
        promptTokens: prompt.promptTokens,
        retrieved: hits.map((h) => ({
          id: h.doc.id,
          title: h.doc.title,
          url: h.doc.url,
          source: h.doc.source,
          license: h.doc.license,
          snippet: h.snippet,
          score: h.score,
        })),
        usedKnowledge: prompt.usedPassages.length > 0,
      },
    };
    convo.messages.push(assistant);

    this.busy = true;
    this.setComposerBusy(true);

    const messageNode = this.appendMessage(assistant);
    const bubble = messageNode.querySelector<HTMLElement>('.bubble');
    if (bubble) {
      bubble.innerHTML = `<span class="thinking"><span></span><span></span><span></span></span>`;
    }
    this.scrollToBottom();

    const controller = new AbortController();
    this.abort = controller;
    let text = '';
    let stopReason = 'max_tokens';
    let tokensPerSecond = 0;
    let completionTokens = 0;
    let seconds = 0;
    let primed = 0;
    let producedCount = 0;
    const generationStarted = performance.now();

    try {
      this.setStatus(
        `Priming ${prompt.promptTokens} prompt tokens${hits.length ? ` · ${hits.length} knowledge passage${hits.length > 1 ? 's' : ''}` : ''}…`,
      );
      for await (const event of generate(engine, {
        promptIds: prompt.ids,
        sampling,
        signal: controller.signal,
        onPromptPrimed: (n) => (primed = n),
      })) {
        if (event.type === 'token') {
          producedCount += 1;
          text += event.text;
          this.schedulePaint(bubble, text);
          if (event.index % 6 === 0) {
            this.setStatus(`Generating on ${engine.backend.toUpperCase()} · ${event.index + 1} tokens`);
            this.scrollToBottom();
          }
          // Stop early on degenerate output: a repeat loop, the broken
          // arithmetic markup ("<<…>>"), or a fresh "Question:" line, which
          // means the model started a new training example instead of finishing
          // this answer.
          const drifted = /\n\s*(Question|Q|Instruction):/.test(text.slice(8));
          if (looksRepetitive(text) || (text.match(/<</g)?.length ?? 0) >= 1 || drifted) {
            stopReason = drifted ? 'drift' : 'repetition';
            controller.abort();
            break;
          }
        } else {
          stopReason = event.reason;
          tokensPerSecond = event.tokensPerSecond;
          completionTokens = event.tokens;
          seconds = event.seconds;
        }
      }

      // A generation stopped early (repetition or drift) never receives the
      // engine's 'done' event, so report what was actually produced.
      if (!completionTokens && producedCount) {
        completionTokens = producedCount;
        seconds = (performance.now() - generationStarted) / 1000;
        tokensPerSecond = seconds > 0 ? producedCount / seconds : 0;
      }

      assistant.content = text.trim();
      assistant.meta = {
        ...assistant.meta,
        promptTokens: prompt.promptTokens,
        completionTokens,
        tokensPerSecond,
        seconds,
        stopReason,
        promptPrimedMs: undefined,
      };
      assistant.meta.promptTokens = prompt.promptTokens;
      void primed;

      if (bubble) bubble.innerHTML = renderMarkdown(assistant.content || '_No text was generated._');

      this.metrics.requests += 1;
      this.metrics.generatedTokens += completionTokens;
      this.metrics.lastTokensPerSecond = tokensPerSecond;
      this.metrics.lastPromptTokens = prompt.promptTokens;
      this.metrics.lastBackend = engine.backend;
      this.metrics.lastGenerationAt = Date.now();
      if (tokensPerSecond > 0) {
        this.metrics.speedHistory = [...this.metrics.speedHistory.slice(-19), Number(tokensPerSecond.toFixed(2))];
      }
      await saveMetrics(this.metrics);

      const stopNote =
        stopReason === 'cancelled'
          ? 'Stopped · '
          : stopReason === 'repetition'
            ? 'Stopped (repetition detected) · '
            : stopReason === 'drift'
              ? 'Stopped (model started a new prompt) · '
              : '';
      this.setStatus(
        `${stopNote}${completionTokens} tokens in ${seconds.toFixed(1)}s · ${tokensPerSecond.toFixed(1)} tok/s · prompt ${prompt.promptTokens}/${ctx}${
          prompt.truncatedHistory ? ` · ${prompt.truncatedHistory} older turns trimmed` : ''
        }`,
      );
    } catch (error) {
      stopReason = 'error';
      const message = error instanceof Error ? error.message : String(error);
      assistant.error = message;
      assistant.content = text.trim();
      if (bubble) {
        bubble.innerHTML = `${renderMarkdown(assistant.content)}<p class="notice">Generation stopped: ${escapeHtml(
          message,
        )}</p>`;
      }
      this.setStatus(`Generation failed: ${message}`);
    } finally {
      this.busy = false;
      this.abort = null;
      this.setComposerBusy(false);
      await this.store.save(convo);
      this.renderConvoList();
      this.replaceMessageNode(assistant);
      this.scrollToBottom();
    }
  }

  private schedulePaint(bubble: HTMLElement | null, text: string): void {
    if (!bubble || this.paintPending) return;
    this.paintPending = true;
    requestAnimationFrame(() => {
      this.paintPending = false;
      bubble.innerHTML = `${renderMarkdown(text)}<span class="cursor"></span>`;
    });
  }

  private stop(): void {
    this.abort?.abort();
  }

  private async regenerate(): Promise<void> {
    if (this.busy) return;
    const convo = this.store.current();
    if (!convo) return;
    const last = convo.messages[convo.messages.length - 1];
    if (last?.role === 'assistant') convo.messages.pop();
    await this.store.save(convo);
    this.renderConversation();
    await this.runGeneration(convo);
  }

  private async copyLastAssistant(): Promise<void> {
    const convo = this.store.current();
    const last = [...(convo?.messages ?? [])].reverse().find((m) => m.role === 'assistant');
    if (!last?.content) return;
    await navigator.clipboard.writeText(last.content);
    toast('Response copied');
  }

  private async clearConversation(): Promise<void> {
    const convo = this.store.current();
    if (!convo) return;
    this.stop();
    convo.messages = [];
    convo.title = 'New conversation';
    await this.store.save(convo);
    this.renderConversation();
    this.renderConvoList();
    require$('#topbar-title').textContent = convo.title;
  }

  // ------------------------------------------------------------------ rendering: chat

  private showEmptyState(): void {
    const messages = require$('#messages');
    const ready = Boolean(this.engine);
    messages.innerHTML = `
      <div class="empty-state">
        <h1>${ready ? 'PARI is loaded. Ask something.' : 'PARI runs in this browser.'}</h1>
        <p>
          A decoder-only Transformer trained from scratch — its own tokenizer, architecture, weights and
          inference engine. Nothing is sent anywhere: every token is computed on your device.
        </p>
        <div class="empty-grid">
          ${EXAMPLE_PROMPTS.map(
            (p) => `<button class="prompt-card" type="button" data-prompt="${escapeHtml(p.text)}">
              ${escapeHtml(p.label)}<small>${escapeHtml(p.text)}</small></button>`,
          ).join('')}
        </div>
        <div class="notice">
          <strong>Honest capability note.</strong>
          ${
            this.card
              ? `This build is ${(this.card.parameters / 1e6).toFixed(2)}M parameters, trained on ${(
                  this.card.training.tokens_seen / 1e6
                ).toFixed(2)}M tokens, with a ${this.card.context_window}-token context.`
              : 'PARI is a small model trained from scratch in a CPU sandbox.'
          }
          It writes short texts and answers simple questions; verification against a knowledge passage is shown with
          each answer that used retrieval. It is not GPT-4-class and does not claim to be.
        </div>
      </div>`;
    require$('#topbar-title').textContent = 'New conversation';
  }

  private showEmptyStateIfEmpty(): void {
    const convo = this.store.current();
    if (!convo || !convo.messages.length) this.showEmptyState();
  }

  private renderConversation(): void {
    const convo = this.store.current();
    const messages = require$('#messages');
    if (!convo || !convo.messages.length) {
      this.showEmptyState();
      return;
    }
    require$('#topbar-title').textContent = convo.title;
    messages.innerHTML = '';
    for (const message of convo.messages) this.appendMessage(message);
    this.scrollToBottom();
  }

  private appendMessage(message: ChatMessageRecord): HTMLElement {
    const messages = require$('#messages');
    messages.querySelector('.empty-state')?.remove();
    const node = this.messageElement(message);
    messages.append(node);
    return node;
  }

  private replaceMessageNode(message: ChatMessageRecord): void {
    const existing = document.querySelector<HTMLElement>(`[data-message-id="${message.id}"]`);
    if (!existing) return;
    existing.replaceWith(this.messageElement(message));
  }

  private messageElement(message: ChatMessageRecord): HTMLElement {
    const node = el('article', {
      class: `msg msg-${message.role}`,
      'data-message-id': message.id,
    });
    node.append(
      el(
        'div',
        { class: 'msg-role' },
        el('span', { class: 'avatar', 'aria-hidden': 'true' }, message.role === 'user' ? 'You' : 'P'),
        message.role === 'user' ? 'You' : 'PARI',
      ),
    );
    const bubble = el('div', { class: 'bubble' });
    bubble.innerHTML =
      message.role === 'user' ? escapeHtml(message.content) : renderMarkdown(message.content || '_No text._');
    node.append(bubble);

    const calculation = message.meta?.calculator;
    if (calculation) {
      const card = el('div', { class: 'notice calc-card' });
      const answeredByTool = message.role === 'assistant';
      card.innerHTML = answeredByTool
        ? `<strong>Calculator answer</strong> · computed locally by the calculator tool, not by the network.<br /><span class="stat-note">PARI's weights were not asked for this one: a model this small predicts digits instead of computing them. Exact arithmetic: <code>${escapeHtml(
            calculation.expression,
          )} = ${escapeHtml(calculation.result)}</code></span>`
        : `<strong>Calculator</strong> · computed locally: <code>${escapeHtml(
            calculation.expression,
          )} = ${escapeHtml(calculation.result)}</code><br /><span class="stat-note">Exact arithmetic from the calculator tool, not a neural prediction.</span>`;
      node.append(card);
    }

    if (message.error) {
      node.append(el('div', { class: 'notice', text: `Error: ${message.error}` }));
    }

    if (message.role === 'assistant') {
      node.append(this.messageTools(message));
      const sources = message.meta?.retrieved ?? [];
      if (sources.length) {
        const strip = el('div', { class: 'kb-strip' });
        strip.append(el('span', { class: 'badge', text: `Knowledge: ${sources.length} passage${sources.length > 1 ? 's' : ''}` }));
        sources.forEach((source, index) => {
          const chip = el(
            'button',
            { class: 'kb-chip', type: 'button', 'data-action': 'show-source', 'data-source-index': String(index), title: source.source },
            source.title.length > 46 ? `${source.title.slice(0, 46)}…` : source.title,
          );
          strip.append(chip);
        });
        node.append(strip);

        // Show the strongest retrieved passage verbatim. A 1.3M model cannot
        // restate encyclopaedic facts reliably, so the evidence itself is shown
        // and explicitly labelled as retrieved rather than generated.
        const top = sources[0];
        if (top.snippet) {
          const evidence = el('div', { class: 'notice' });
          evidence.innerHTML = `<strong>Retrieved excerpt</strong> · ${escapeHtml(top.title)}${
            top.url
              ? ` · <a href="${escapeHtml(top.url)}" target="_blank" rel="noopener noreferrer">source ↗</a>`
              : ''
          }<br />${escapeHtml(top.snippet)}<br /><span class="stat-note">Retrieved text, not neural output. PARI's own answer is above.</span>`;
          node.append(evidence);
        }
      }
    }
    return node;
  }

  private messageTools(message: ChatMessageRecord): HTMLElement {
    const tools = el('div', { class: 'msg-tools' });
    const meta = message.meta;
    if (message.role === 'assistant') {
      tools.append(
        el('button', { type: 'button', 'data-action': 'copy' }, 'Copy'),
        el('button', { type: 'button', 'data-action': 'regenerate' }, 'Regenerate'),
      );
      if (meta?.completionTokens !== undefined) {
        tools.append(
          el('span', { class: 'sep' }, '·'),
          el(
            'span',
            {},
            `${meta.completionTokens} tokens${meta.tokensPerSecond ? ` · ${meta.tokensPerSecond.toFixed(1)} tok/s` : ''}${
              meta.backend ? ` · ${meta.backend.toUpperCase()}` : ''
            }`,
          ),
        );
      }
      if (meta?.promptTokens) {
        tools.append(el('span', { class: 'sep' }, '·'), el('span', {}, `prompt ${meta.promptTokens}`));
      }
    }
    return tools;
  }

  private scrollToBottom(): void {
    const messages = require$('#messages');
    messages.scrollTop = messages.scrollHeight;
  }

  private showSource(source: SourceRef): void {
    const modal = el('div', { class: 'modal' });
    const body = el('div', {});
    body.innerHTML = `
      <p><strong>${escapeHtml(source.title)}</strong></p>
      <p>${escapeHtml(source.snippet ?? '')}</p>
      <dl class="kv">
        <dt>Source</dt><dd>${escapeHtml(source.source)}</dd>
        <dt>Licence</dt><dd>${escapeHtml(source.license ?? 'unknown')}</dd>
        ${source.url ? `<dt>Link</dt><dd><a href="${escapeHtml(source.url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(source.url)}</a></dd>` : ''}
        ${source.score ? `<dt>Retrieval score</dt><dd>${source.score.toFixed(2)} (BM25 + coverage)</dd>` : ''}
      </dl>
      <p class="notice">This passage was retrieved and supplied to PARI as prompt context. It was not used to train the model.</p>`;
    const head = el(
      'div',
      { class: 'modal-head' },
      el('h2', { text: 'Retrieved passage' }),
      el('button', { class: 'icon-btn', type: 'button', 'aria-label': 'Close' }, '✕'),
    );
    modal.append(head, body);
    const close = openModal(modal);
    head.querySelector('button')?.addEventListener('click', close);
  }

  // ------------------------------------------------------------------ views

  private setView(view: View): void {
    this.view = view;
    document.querySelectorAll<HTMLButtonElement>('.nav-item').forEach((button) => {
      button.classList.toggle('is-active', button.dataset.view === view);
    });
    for (const id of ['chat', 'dashboard', 'knowledge', 'encoding', 'api']) {
      const section = document.getElementById(`view-${id}`);
      if (section) section.hidden = id !== view;
    }
    this.renderCurrentView();
    this.toggleSidebar(false);
  }

  private renderCurrentView(): void {
    if (this.view === 'dashboard') {
      void this.renderDashboardView();
    } else if (this.view === 'knowledge') {
      this.renderKnowledgeView();
    } else if (this.view === 'encoding') {
      this.renderEncodingView();
    } else if (this.view === 'api') {
      this.renderApiView();
    } else {
      const convo = this.store.current();
      if (convo) require$('#topbar-title').textContent = convo.title;
      else require$('#topbar-title').textContent = 'New conversation';
    }
  }

  private async renderDashboardView(): Promise<void> {
    await this.refreshStorage();
    const container = require$('#view-dashboard');
    container.innerHTML = '';
    container.append(
      renderDashboard({
        caps: this.caps,
        card: this.card,
        model: this.currentModel,
        engine: this.engine,
        metrics: this.metrics,
        knowledge: this.knowledge,
        storage: this.storage,
        engineLoadedAt: this.engineLoadedAt,
        onLoadModel: () => void this.loadModel(),
        onUnloadModel: () => void this.unloadModel(),
        onOpenSettings: () => this.openSettingsModal(),
      }),
    );
  }

  private renderKnowledgeView(): void {
    const container = require$('#view-knowledge');
    container.innerHTML = '';
    container.append(
      renderKnowledgeView({
        knowledge: this.knowledge,
        onChanged: () => this.renderKnowledgeView(),
      }),
    );
  }

  private renderApiView(): void {
    const container = require$('#view-api');
    container.innerHTML = '';
    container.append(renderApiView({ card: this.card }));
  }

  private renderEncodingView(): void {
    const container = require$('#view-encoding');
    container.innerHTML = `
      <div class="page">
        <h1>PARI encoding — experimental</h1>
        <p class="lede">
          The original PARI idea mapped letters to numbers (A=1 … Z=26). This view keeps that idea as an analysis
          tool. It is <strong>not</strong> how the model works: the neural network uses a byte-level BPE tokenizer
          and learned embeddings, shown in the Model view.
        </p>
        <div class="panel">
          <div class="field">
            <label for="enc-input">Text</label>
            <textarea id="enc-input" rows="4" placeholder="PARI">PARI</textarea>
          </div>
          <div id="enc-output"></div>
        </div>
        <div class="panel">
          <h2 style="margin-top:0">Decode</h2>
          <div class="field">
            <label for="enc-numbers">Numbers (1–26, space separated)</label>
            <input id="enc-numbers" type="text" value="16 1 18 9" />
          </div>
          <div id="enc-decoded" class="notice"></div>
        </div>
      </div>`;

    const input = require$<HTMLTextAreaElement>('#enc-input');
    const output = require$('#enc-output');
    const numbers = require$<HTMLInputElement>('#enc-numbers');
    const decoded = require$('#enc-decoded');

    const update = () => {
      const result = encodeText(input.value || '');
      output.innerHTML = `
        <dl class="kv">
          <dt>Letter values</dt><dd style="font-family:var(--mono);font-size:12px">${escapeHtml(
            formatEncoding(result, 80) || '—',
          )}</dd>
          <dt>Letters encoded</dt><dd>${result.letters.length}</dd>
          <dt>Sum of values</dt><dd>${result.sum}</dd>
          <dt>Rolling checksum</dt><dd>${result.checksum}</dd>
          <dt>Word values</dt><dd>${result.wordValues
            .slice(0, 12)
            .map((w) => `${escapeHtml(w.word)}=${w.value}`)
            .join(', ') || '—'}</dd>
        </dl>`;
    };
    const updateDecode = () => {
      const parsed = numbers.value
        .split(/[^0-9]+/)
        .filter(Boolean)
        .map(Number);
      decoded.textContent = parsed.length ? `Decoded: ${decodeNumbers(parsed)}` : 'Enter numbers separated by spaces.';
    };
    input.addEventListener('input', update);
    numbers.addEventListener('input', updateDecode);
    update();
    updateDecode();
  }

  // ------------------------------------------------------------------ settings + chrome

  private openSettingsModal(): void {
    openSettings({
      settings: this.settings,
      models: this.models,
      currentModelId: this.currentModel?.id ?? null,
      deviceLabel: executionLabel(this.caps, this.engine?.backend ?? null),
      onSave: async (next) => {
        this.settings = next;
        await saveSetting('settings', next);
        this.applyTheme();
        this.renderKnowledgeToggle();
        toast('Settings saved');
        if (next.modelId !== this.currentModel?.id) {
          this.currentModel = this.models.find((m) => m.id === next.modelId) ?? this.currentModel;
          await this.unloadModel();
          void this.loadModel();
        }
      },
      onUnload: () => void this.unloadModel(),
      onClearConversations: async () => {
        await this.store.clearAll();
        this.renderConvoList();
        this.showEmptyState();
        toast('Conversation history cleared');
      },
    });
  }

  private applyTheme(): void {
    const theme =
      this.settings.theme === 'system'
        ? window.matchMedia('(prefers-color-scheme: light)').matches
          ? 'light'
          : 'dark'
        : this.settings.theme;
    document.documentElement.dataset.theme = theme;
  }

  private toggleTheme(): void {
    const current = document.documentElement.dataset.theme === 'light' ? 'light' : 'dark';
    this.settings.theme = current === 'light' ? 'dark' : 'light';
    void saveSetting('settings', this.settings);
    this.applyTheme();
  }

  private renderKnowledgeToggle(): void {
    require$('#knowledge-toggle').setAttribute('aria-pressed', String(this.settings.useKnowledge));
  }

  private renderConvoList(): void {
    const list = require$('#convo-list');
    list.innerHTML = '';
    const conversations = this.store.list();
    if (!conversations.length) {
      list.append(el('div', { class: 'convo-label', text: 'No conversations yet' }));
      return;
    }
    for (const convo of conversations) {
      const item = el('div', { class: 'convo-item' + (convo.id === this.store.currentId ? ' is-active' : '') });
      item.append(
        el('button', { class: 'convo-open', type: 'button', title: convo.title }, convo.title),
        el(
          'button',
          { class: 'convo-del', type: 'button', 'aria-label': `Delete ${convo.title}` },
          '✕',
        ),
      );
      item.querySelector('.convo-open')?.addEventListener('click', () => this.openConversation(convo.id));
      item.querySelector('.convo-del')?.addEventListener('click', async (event) => {
        event.stopPropagation();
        await this.store.remove(convo.id);
        if (!this.store.currentId) this.showEmptyState();
        this.renderConvoList();
        this.renderConversation();
      });
      list.append(item);
    }
  }

  private setEngineChip(state: 'idle' | 'busy' | 'ready' | 'error', text: string): void {
    const dot = require$('#engine-dot');
    dot.className = `dot is-${state}`;
    require$('#engine-text').textContent = text;
  }

  private setBackendBadge(backend: 'webgpu' | 'wasm' | null): void {
    const badge = require$('#backend-badge');
    if (!backend) {
      badge.hidden = true;
      return;
    }
    badge.hidden = false;
    badge.textContent = backend === 'webgpu' ? 'WebGPU' : 'WASM';
    badge.className = `badge ${backend === 'webgpu' ? 'ok' : 'warn'}`;
  }

  private setStatus(message: string): void {
    const status = require$('#composer-status');
    status.textContent = message;
    status.hidden = !message;
  }

  private setComposerBusy(busy: boolean): void {
    require$<HTMLButtonElement>('#send-btn').hidden = busy;
    require$<HTMLButtonElement>('#stop-btn').hidden = !busy;
    require$<HTMLTextAreaElement>('#prompt').disabled = busy;
  }

  private async refreshStorage(): Promise<void> {
    this.storage = await storageEstimate();
  }

  /** Public hook used by tests and the dashboard refresh button. */
  async retryKnowledge(): Promise<void> {
    this.knowledge.loadError = null;
    await this.knowledge.load(BASE, (message) => this.setStatus(message));
    this.renderCurrentView();
  }

  /** Used by tests to check what the app actually exposes. */
  get state(): { loaded: boolean; backend: string | null; contextWindow: number | null } {
    return {
      loaded: Boolean(this.engine),
      backend: this.engine?.backend ?? null,
      contextWindow: this.engine?.contextWindow ?? null,
    };
  }
}
