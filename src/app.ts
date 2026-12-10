/**
 * PARI application controller.
 *
 * Owns the engine lifecycle, conversation state, projects, knowledge retrieval
 * and the chat view. All inference is local: `PariEngine` runs the ONNX graph on
 * WebGPU/WASM, and this file never calls a remote AI service. Two optional
 * network calls exist and both are off until the user asks for them: the model
 * weight download, and the live web search tool.
 */

import { detectDevice, executionLabel, type DeviceCaps } from './engine/device';
import { listModels, PariEngine, type LoadProgress, type ModelCard, type ModelInfo } from './engine/model';
import { generate } from './engine/generate';
import {
  buildPrompt,
  isCreativeRequest,
  looksDrifted,
  looksFactual,
  looksRepetitive,
  type ChatMessage,
  type PromptMode,
} from './engine/prompt';
import { KnowledgeBase, tokenizeForSearch, type SearchHit } from './knowledge/index';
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
import { webSearch, type WebPassage } from './tools/websearch';
import { renderApiView } from './ui/api-view';

const BASE = import.meta.env.BASE_URL;

type View = 'chat' | 'dashboard' | 'knowledge' | 'encoding' | 'api';

const EXAMPLE_PROMPTS: { label: string; text: string }[] = [
  { label: 'Explain', text: 'What is a neural network?' },
  { label: 'Science', text: 'Why is the sky blue?' },
  { label: 'Maths', text: 'A shop has 12 apples and sells 5. How many are left?' },
  { label: 'Writing', text: 'Write a short story about a small robot who wants a friend.' },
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
  private historyQuery = '';
  private storageError: string | null = null;

  async init(): Promise<void> {
    // A blocked upgrade, a locked profile or a private window must not stop the
    // chat from loading. Without storage the session runs from memory and the
    // user is told so.
    try {
      this.settings = { ...DEFAULT_SETTINGS, ...(await loadSetting<Partial<Settings>>('settings', {})) };
      this.metrics = await loadMetrics();
      await this.store.load();
    } catch (error) {
      this.storageError = error instanceof Error ? error.message : String(error);
    }
    this.applyTheme();
    if (this.storageError) {
      this.setStatus(`Local storage is unavailable, so history is not saved: ${this.storageError}`);
    }
    this.bindEvents();
    this.renderProjects();
    this.renderConvoList();
    this.renderKnowledgeToggle();
    this.renderWebToggle();

    this.caps = await detectDevice();
    this.setEngineChip('idle', 'Model not loaded');
    this.setBackendBadge(null);

    void this.knowledge.load(BASE, (message) => this.setStatus(message));

    this.showEmptyState();

    try {
      this.models = await listModels();
      this.currentModel = this.models.find((m) => m.id === this.settings.modelId) ?? this.models[0] ?? null;
      if (this.currentModel) this.settings.modelId = this.currentModel.id;
      if (this.currentModel) {
        const label = this.currentModel.label.split(' · ')[0];
        require$('#brand-sub').textContent = `${label} · on-device`;
      }
    } catch (error) {
      this.setStatus(`Model catalog unavailable: ${error instanceof Error ? error.message : String(error)}`);
    }

    if (this.store.list().length) {
      this.openConversation(this.store.list()[0].id);
    }

    // The landing page links here with ?start=1 when the visitor pressed the
    // start button, so the weights are imported straight away.
    const wantsStart = new URLSearchParams(window.location.search).has('start');
    if ((wantsStart || this.settings.autoLoadModel) && this.currentModel) {
      void this.loadModel();
    } else {
      this.setStatus('Model not loaded. Press Train PARI to import the weights on this device.');
    }
  }

  // ------------------------------------------------------------------ events

  private bindEvents(): void {
    require$('#new-chat').addEventListener('click', () => void this.newChat());

    document.querySelectorAll<HTMLButtonElement>('.nav-item').forEach((button) => {
      button.addEventListener('click', () => this.setView(button.dataset.view as View));
    });

    require$('#settings-btn').addEventListener('click', () => this.openSettingsModal());
    require$('#theme-btn').addEventListener('click', () => this.toggleTheme());
    require$('#engine-chip').addEventListener('click', () => {
      if (this.engine) this.setView('dashboard');
      else void this.loadModel();
    });
    require$('#new-project').addEventListener('click', () => void this.createProjectFlow());
    require$('#project-btn').addEventListener('click', () => this.openProjectPicker());

    require$('#history-search').addEventListener('input', (event) => {
      this.historyQuery = (event.target as HTMLInputElement).value;
      this.renderConvoList();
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
      toast(this.settings.useKnowledge ? 'Local knowledge index on' : 'Local knowledge index off');
    });
    require$('#web-toggle').addEventListener('click', () => {
      this.settings.webSearch = !this.settings.webSearch;
      void saveSetting('settings', this.settings);
      this.renderWebToggle();
      toast(this.settings.webSearch ? 'Web search on: questions leave the device for Wikipedia' : 'Web search off');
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
      if (action === 'retry-model' || action === 'train') void this.loadModel();
      if (action === 'example') {
        const text = target.closest<HTMLElement>('[data-prompt]')?.dataset.prompt;
        if (text) void this.send(text);
      }
      if (action === 'show-source') {
        const convo = this.store.current();
        const messageId = target.closest<HTMLElement>('[data-message-id]')?.dataset.messageId;
        const index = Number(target.closest<HTMLElement>('[data-source-index]')?.dataset.sourceIndex ?? '-1');
        const message = convo?.messages.find((m) => m.id === messageId);
        const source = message?.meta?.retrieved?.[index];
        if (source) this.showSource(source);
      }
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
    this.setEngineChip('busy', 'Training PARI on this device');
    this.showLoadPanel('Train PARI on this device', 'Preparing the download');
    try {
      const engine = await PariEngine.load(model, {
        caps: this.caps,
        signal: controller.signal,
        onProgress: (progress: LoadProgress) => this.updateLoadPanel(progress),
      });
      this.engine = engine;
      this.card = engine.card;
      this.engineLoadedAt = Date.now();

      // Real warm-up work: one forward pass over a fixed prompt so the first
      // token of the first answer is not the slowest one. Nothing is invented
      // here; if the pass fails the load is reported as failed.
      require$('#load-msg').textContent = 'Warming up the model';
      require$('#load-detail').textContent = 'first forward pass';
      const warm = buildPrompt({
        messages: [{ role: 'user', content: 'Hello, how are you?' }],
        knowledge: [],
        tokenizer: engine.tokenizer,
        maxTokens: 48,
        mode: 'chat',
      });
      let warmTokens = 0;
      for await (const event of generate(engine, {
        promptIds: warm.ids,
        sampling: { temperature: 0.7, topK: 40, topP: 0.9, repetitionPenalty: 1.1, maxTokens: 2, minTokens: 1 },
        signal: controller.signal,
      })) {
        if (event.type === 'token') warmTokens += 1;
      }

      this.hideLoadPanel();
      this.setEngineChip('ready', `${engine.card.name} ${engine.card.version} · ${executionLabel(this.caps, engine.backend)}`);
      this.setBackendBadge(engine.backend);
      void this.refreshStorage();
      toast(`PARI is ready on ${executionLabel(this.caps, engine.backend)}`);
      this.setStatus(`Warm up produced ${warmTokens} tokens. The model is ready.`);
      this.showEmptyStateIfEmpty();
      if (this.view === 'dashboard') this.renderCurrentView();
    } catch (error) {
      this.hideLoadPanel();
      if (error instanceof DOMException && error.name === 'AbortError') {
        this.setEngineChip('idle', 'Model not loaded');
        this.setStatus('Import cancelled.');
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

  // ------------------------------------------------------------------ chats

  private async ensureConversation(): Promise<Conversation> {
    const current = this.store.current();
    if (current) return current;
    return this.store.create('New chat');
  }

  private async newChat(): Promise<void> {
    this.stop();
    await this.store.create('New chat');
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
    this.renderProjectButton();
    this.toggleSidebar(false);
  }

  private async send(text: string): Promise<void> {
    if (this.busy) return;
    if (!this.engine) {
      await this.loadModel();
      if (!this.engine) {
        this.setStatus('PARI is not loaded, so there is nothing to run. Press Train PARI to import the weights.');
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
      this.setStatus('Answered by the calculator tool. The network was not called for this one.');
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
    const creative = Boolean(lastUser && isCreativeRequest(lastUser.content));
    const mode: PromptMode = factual ? 'qa' : creative ? 'continuation' : 'chat';

    let hits: SearchHit[] = [];
    let webPassages: WebPassage[] = [];
    if (lastUser && factual) {
      // One common word is not a question. Without this guard a greeting could
      // pull in an unrelated article and push the model off topic.
      const searchable = tokenizeForSearch(lastUser.content).length >= 2;
      if (this.settings.useKnowledge && this.knowledge.ready && searchable) {
        this.setStatus('Searching the local knowledge index');
        hits = this.knowledge.search(lastUser.content, this.settings.knowledgeTopN);
      }
      if (this.settings.webSearch) {
        this.setStatus('Searching the web (Wikipedia)');
        try {
          webPassages = await webSearch(lastUser.content, 2, this.abort?.signal);
        } catch (error) {
          const message = error instanceof Error ? error.message : String(error);
          this.setStatus(`Web search failed: ${message}. Answering from the model only.`);
        }
      }
    }

    const passages = [
      ...webPassages.map((passage) => ({
        id: passage.id,
        title: passage.title,
        text: passage.text,
        source: passage.source,
        url: passage.url,
        license: passage.license,
        score: 1,
        via: 'web' as const,
      })),
      ...hits.map((h) => ({
        id: h.doc.id,
        title: h.doc.title,
        text: h.doc.text,
        source: h.doc.source,
        url: h.doc.url,
        license: h.doc.license,
        score: h.score,
        via: 'local' as const,
      })),
    ];

    const prompt = buildPrompt({
      messages: history,
      knowledge: passages,
      tokenizer: engine.tokenizer,
      maxTokens: Math.max(24, ctx - sampling.maxTokens - 4),
      mode,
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
        retrieved: passages
          .filter((p) => prompt.usedPassages.some((used) => used.id === p.id))
          .map<SourceRef>((p) => ({
            id: p.id,
            title: p.title,
            url: p.url,
            source: p.source,
            license: p.license,
            snippet: p.text.slice(0, 360),
            score: p.score,
            via: p.via,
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
    let producedCount = 0;
    const generationStarted = performance.now();

    try {
      this.setStatus(
        `Priming ${prompt.promptTokens} prompt tokens${webPassages.length ? ` · ${webPassages.length} web result${webPassages.length > 1 ? 's' : ''}` : ''}${
          hits.length ? ` · ${hits.length} local passage${hits.length > 1 ? 's' : ''}` : ''
        }`,
      );
      for await (const event of generate(engine, {
        promptIds: prompt.ids,
        sampling,
        signal: controller.signal,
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
          // arithmetic markup, or a fresh training example header, which means
          // the model started a new example instead of finishing this answer.
          const drifted = looksDrifted(text);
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
      };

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
              ? 'Stopped (model started a new example) · '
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
    convo.title = 'New chat';
    await this.store.save(convo);
    this.renderConversation();
    this.renderConvoList();
    require$('#topbar-title').textContent = convo.title;
  }

  // ------------------------------------------------------------------ projects

  private async createProjectFlow(): Promise<void> {
    const name = window.prompt('Project name');
    if (!name) return;
    const project = await this.store.createProject(name);
    this.store.activeProject = project.id;
    const convo = this.store.current();
    if (convo) await this.store.assignProject(convo.id, project.id);
    this.renderProjects();
    this.renderConvoList();
    this.renderProjectButton();
    toast(`Project "${project.name}" created`);
  }

  private openProjectPicker(): void {
    const convo = this.store.current();
    if (!convo) return;
    const modal = el('div', { class: 'modal' });
    modal.innerHTML = `
      <div class="modal-head">
        <h2>Move this chat</h2>
        <button class="icon-btn" type="button" data-close aria-label="Close">✕</button>
      </div>
      <div class="field">
        <label for="move-project">Project</label>
        <select id="move-project">
          <option value="">No project</option>
          ${this.store
            .projectList()
            .map((p) => `<option value="${p.id}" ${p.id === convo.projectId ? 'selected' : ''}>${escapeHtml(p.name)}</option>`)
            .join('')}
        </select>
      </div>
      <div class="modal-foot">
        <button class="btn btn-ghost" type="button" data-close>Cancel</button>
        <button class="btn btn-primary" type="button" id="move-save">Move chat</button>
      </div>`;
    const close = openModal(modal);
    modal.querySelectorAll('[data-close]').forEach((b) => b.addEventListener('click', close));
    modal.querySelector('#move-save')?.addEventListener('click', async () => {
      const value = modal.querySelector<HTMLSelectElement>('#move-project')!.value || null;
      await this.store.assignProject(convo.id, value);
      this.renderProjects();
      this.renderConvoList();
      this.renderProjectButton();
      close();
    });
  }

  private renderProjectButton(): void {
    const button = require$('#project-btn');
    const convo = this.store.current();
    if (!convo) {
      button.hidden = true;
      return;
    }
    button.hidden = false;
    button.textContent = convo.projectId ? this.store.projectName(convo.projectId) : 'Add to project';
  }

  private renderProjects(): void {
    const list = require$('#project-list');
    list.innerHTML = '';
    const all = el('button', {
      class: `project-item${this.store.activeProject === null ? ' is-active' : ''}`,
      type: 'button',
    });
    all.innerHTML = `<span>All chats</span><small>${this.store.allConversations().length}</small>`;
    all.addEventListener('click', () => {
      this.store.activeProject = null;
      this.renderProjects();
      this.renderConvoList();
    });
    list.append(all);

    for (const project of this.store.projectList()) {
      const item = el('div', { class: `project-item${this.store.activeProject === project.id ? ' is-active' : ''}` });
      const open = el('button', { class: 'project-open', type: 'button' });
      open.innerHTML = `<span>${escapeHtml(project.name)}</span><small>${this.store.projectCount(project.id)}</small>`;
      open.addEventListener('click', () => {
        this.store.activeProject = project.id;
        this.renderProjects();
        this.renderConvoList();
        const first = this.store.list()[0];
        if (first) this.openConversation(first.id);
      });
      const menu = el('button', { class: 'project-menu', type: 'button', 'aria-label': `Rename or delete ${project.name}` }, '…');
      menu.addEventListener('click', (event) => {
        event.stopPropagation();
        this.openProjectMenu(project.id);
      });
      item.append(open, menu);
      list.append(item);
    }
    const label = require$('#history-label');
    label.textContent = this.store.activeProject ? `History in ${this.store.projectName(this.store.activeProject)}` : 'History';
    require$('#project-btn').hidden = !this.store.current();
    this.renderProjectButton();
  }

  private openProjectMenu(projectId: string): void {
    const current = this.store.projectName(projectId);
    const modal = el('div', { class: 'modal' });
    modal.innerHTML = `
      <div class="modal-head">
        <h2>${escapeHtml(current)}</h2>
        <button class="icon-btn" type="button" data-close aria-label="Close">✕</button>
      </div>
      <div class="field">
        <label for="proj-name">Project name</label>
        <input id="proj-name" type="text" value="${escapeHtml(current)}" maxlength="40" />
      </div>
      <p class="hint">Deleting a project keeps its chats. They move back to All chats.</p>
      <div class="modal-foot">
        <button class="btn btn-danger" type="button" id="proj-delete">Delete project</button>
        <button class="btn btn-primary" type="button" id="proj-save">Save</button>
      </div>`;
    const close = openModal(modal);
    modal.querySelectorAll('[data-close]').forEach((b) => b.addEventListener('click', close));
    modal.querySelector('#proj-save')?.addEventListener('click', async () => {
      const name = modal.querySelector<HTMLInputElement>('#proj-name')!.value;
      await this.store.renameProject(projectId, name);
      this.renderProjects();
      this.renderConvoList();
      close();
    });
    modal.querySelector('#proj-delete')?.addEventListener('click', async () => {
      await this.store.removeProject(projectId);
      this.renderProjects();
      this.renderConvoList();
      close();
    });
  }

  // ------------------------------------------------------------------ rendering: chat

  private showEmptyState(): void {
    const messages = require$('#messages');
    const ready = Boolean(this.engine);
    const modelLine = this.card
      ? `${(this.card.parameters / 1e6).toFixed(2)}M parameters, ${this.card.context_window} token context, trained on ${(
          this.card.training.tokens_seen / 1e6
        ).toFixed(1)}M tokens.`
      : 'A small model that runs on your device.';
    messages.innerHTML = `
      <div class="empty-state">
        <h1>${ready ? 'PARI is ready. Ask something.' : 'A language model that runs here.'}</h1>
        <p>
          PARI is a decoder-only Transformer trained from scratch, with its own tokenizer and weights. Every token is
          computed on this device. ${escapeHtml(modelLine)}
        </p>
        ${
          ready
            ? `<div class="empty-grid">
                ${EXAMPLE_PROMPTS.map(
                  (p) => `<button class="prompt-card" type="button" data-action="example" data-prompt="${escapeHtml(p.text)}">
                    <strong>${escapeHtml(p.label)}</strong><small>${escapeHtml(p.text)}</small></button>`,
                ).join('')}
              </div>`
            : `<div class="start-card">
                <div>
                  <h2>Train PARI on this device</h2>
                  <p>
                    This downloads the model file once, stores it in your browser, and runs a warm up pass so the first
                    answer is not the slowest one. No account is needed.
                  </p>
                </div>
                <button class="btn btn-primary" type="button" data-action="train">Train PARI</button>
              </div>
              <div class="empty-grid">
                ${EXAMPLE_PROMPTS.map(
                  (p) => `<button class="prompt-card" type="button" data-action="example" data-prompt="${escapeHtml(p.text)}">
                    <strong>${escapeHtml(p.label)}</strong><small>${escapeHtml(p.text)}</small></button>`,
                ).join('')}
              </div>`
        }
        <div class="notice">
          <strong>What to expect.</strong> Short answers, simple explanations, and clear limits. Arithmetic is sent to a
          calculator tool, and a fact question can use a passage from the local knowledge index or, if you switch it on,
          a live web search. Larger models write better prose than this one.
        </div>
      </div>`;
    require$('#topbar-title').textContent = 'New chat';
    this.renderProjectButton();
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
        ? `<strong>Calculator answer</strong> · computed locally by the calculator tool, not by the network.<br /><span class="stat-note">Exact arithmetic: <code>${escapeHtml(
            calculation.expression,
          )} = ${escapeHtml(calculation.result)}</code>. A model this small predicts digits instead of computing them.</span>`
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
        const web = sources.filter((s) => s.via === 'web').length;
        strip.append(
          el('span', {
            class: 'badge',
            text: web ? `Sources: ${web} web, ${sources.length - web} local` : `Knowledge: ${sources.length} passage${sources.length > 1 ? 's' : ''}`,
          }),
        );
        sources.forEach((source, index) => {
          const chip = el(
            'button',
            { class: 'kb-chip', type: 'button', 'data-action': 'show-source', 'data-source-index': String(index), title: source.source },
            source.title.length > 46 ? `${source.title.slice(0, 46)}…` : source.title,
          );
          strip.append(chip);
        });
        node.append(strip);

        // Show the strongest retrieved passage verbatim, so the evidence for a
        // factual answer is visible and labelled as retrieved rather than learned.
        const top = sources[0];
        if (top.snippet) {
          const evidence = el('div', { class: 'notice' });
          evidence.innerHTML = `<strong>${top.via === 'web' ? 'Web result' : 'Retrieved excerpt'}</strong> · ${escapeHtml(top.title)}${
            top.url
              ? ` · <a href="${escapeHtml(top.url)}" target="_blank" rel="noopener noreferrer">open source</a>`
              : ''
          }<br />${escapeHtml(top.snippet)}<br /><span class="stat-note">Passage text, not neural output. PARI's own answer is above.</span>`;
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
        ${source.score ? `<dt>Retrieval score</dt><dd>${source.score.toFixed(2)}</dd>` : ''}
      </dl>
      <p class="notice">This passage was retrieved and supplied to PARI as prompt context. It was not used to train the model.</p>`;
    const head = el(
      'div',
      { class: 'modal-head' },
      el('h2', { text: 'Source' }),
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
      else require$('#topbar-title').textContent = 'New chat';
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
        <h1>PARI encoding, experimental</h1>
        <p class="lede">
          The original PARI idea mapped letters to numbers (A=1 to Z=26). This view keeps that idea as an analysis
          tool. It is <strong>not</strong> how the model works: the network uses a byte-level BPE tokenizer and learned
          embeddings, shown in the Model view.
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
            <label for="enc-numbers">Numbers (1 to 26, space separated)</label>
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
            formatEncoding(result, 80) || 'empty',
          )}</dd>
          <dt>Letters encoded</dt><dd>${result.letters.length}</dd>
          <dt>Sum of values</dt><dd>${result.sum}</dd>
          <dt>Rolling checksum</dt><dd>${result.checksum}</dd>
          <dt>Word values</dt><dd>${result.wordValues
            .slice(0, 12)
            .map((w) => `${escapeHtml(w.word)}=${w.value}`)
            .join(', ') || 'empty'}</dd>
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
        this.renderWebToggle();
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
        toast('Chat history cleared');
      },
    });
  }

  private applyTheme(): void {
    const theme =
      this.settings.theme === 'system'
        ? window.matchMedia('(prefers-color-scheme: dark)').matches
          ? 'dark'
          : 'light'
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

  private renderWebToggle(): void {
    require$('#web-toggle').setAttribute('aria-pressed', String(this.settings.webSearch));
  }

  private renderConvoList(): void {
    const list = require$('#convo-list');
    list.innerHTML = '';
    const conversations = this.historyQuery ? this.store.search(this.historyQuery) : this.store.list();
    if (!conversations.length) {
      list.append(
        el('div', { class: 'convo-empty', text: this.historyQuery ? 'No chat matches that search' : 'No chats yet' }),
      );
      return;
    }
    for (const convo of conversations) {
      const item = el('div', { class: 'convo-item' + (convo.id === this.store.currentId ? ' is-active' : '') });
      item.append(
        el('button', { class: 'convo-open', type: 'button', title: convo.title, text: convo.title }),
        el('button', { class: 'convo-menu', type: 'button', 'aria-label': `Chat options for ${convo.title}` }, '…'),
      );
      item.querySelector('.convo-open')?.addEventListener('click', () => this.openConversation(convo.id));
      item.querySelector('.convo-menu')?.addEventListener('click', (event) => {
        event.stopPropagation();
        this.openChatMenu(convo.id);
      });
      list.append(item);
    }
  }

  private openChatMenu(id: string): void {
    const convo = this.store.get(id);
    if (!convo) return;
    const modal = el('div', { class: 'modal' });
    modal.innerHTML = `
      <div class="modal-head">
        <h2>Chat</h2>
        <button class="icon-btn" type="button" data-close aria-label="Close">✕</button>
      </div>
      <div class="field">
        <label for="chat-title">Title</label>
        <input id="chat-title" type="text" maxlength="80" value="${escapeHtml(convo.title)}" />
      </div>
      <div class="field">
        <label for="chat-project">Project</label>
        <select id="chat-project">
          <option value="">No project</option>
          ${this.store
            .projectList()
            .map((p) => `<option value="${p.id}" ${p.id === convo.projectId ? 'selected' : ''}>${escapeHtml(p.name)}</option>`)
            .join('')}
        </select>
      </div>
      <div class="modal-foot">
        <button class="btn btn-danger" type="button" id="chat-delete">Delete chat</button>
        <button class="btn btn-primary" type="button" id="chat-save">Save</button>
      </div>`;
    const close = openModal(modal);
    modal.querySelectorAll('[data-close]').forEach((b) => b.addEventListener('click', close));
    modal.querySelector('#chat-save')?.addEventListener('click', async () => {
      await this.store.rename(id, modal.querySelector<HTMLInputElement>('#chat-title')!.value);
      const projectId = modal.querySelector<HTMLSelectElement>('#chat-project')!.value || null;
      await this.store.assignProject(id, projectId);
      this.renderConvoList();
      this.renderProjects();
      if (this.store.currentId === id) {
        const current = this.store.current();
        if (current) require$('#topbar-title').textContent = current.title;
        this.renderProjectButton();
      }
      close();
    });
    modal.querySelector('#chat-delete')?.addEventListener('click', async () => {
      await this.store.remove(id);
      this.renderConvoList();
      this.renderProjects();
      if (!this.store.currentId) this.showEmptyState();
      close();
    });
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
