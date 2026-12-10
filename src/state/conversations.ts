/**
 * Conversation history, persisted locally in IndexedDB.
 * Nothing leaves the device: there is no chat backend.
 */

import { idbGet, idbPut, idbDelete, idbGetAll, idbClear } from '../engine/cache';

export interface SourceRef {
  id: string;
  title: string;
  url?: string;
  source: string;
  license?: string;
  snippet?: string;
  score?: number;
}

export interface MessageMeta {
  modelId?: string;
  backend?: string;
  promptTokens?: number;
  completionTokens?: number;
  tokensPerSecond?: number;
  seconds?: number;
  stopReason?: string;
  retrieved?: SourceRef[];
  usedKnowledge?: boolean;
  promptPrimedMs?: number;
  calculator?: { expression: string; raw: string; result: string; exact: boolean };
}

export interface ChatMessageRecord {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  createdAt: number;
  meta?: MessageMeta;
  error?: string;
}

export interface Conversation {
  id: string;
  title: string;
  createdAt: number;
  updatedAt: number;
  messages: ChatMessageRecord[];
}

export function newId(prefix = 'c'): string {
  return `${prefix}-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
}

export class ConversationStore {
  private conversations = new Map<string, Conversation>();
  currentId: string | null = null;

  async load(): Promise<void> {
    const all = await idbGetAll<Conversation>('conversations');
    this.conversations = new Map(all.map((c) => [c.id, c]));
    this.sort();
  }

  list(): Conversation[] {
    return [...this.conversations.values()].sort((a, b) => b.updatedAt - a.updatedAt);
  }

  get(id: string): Conversation | undefined {
    return this.conversations.get(id);
  }

  current(): Conversation | undefined {
    return this.currentId ? this.conversations.get(this.currentId) : undefined;
  }

  async create(title = 'New conversation'): Promise<Conversation> {
    const now = Date.now();
    const convo: Conversation = { id: newId(), title, createdAt: now, updatedAt: now, messages: [] };
    this.conversations.set(convo.id, convo);
    this.currentId = convo.id;
    await idbPut('conversations', convo.id, convo);
    return convo;
  }

  async save(convo: Conversation): Promise<void> {
    convo.updatedAt = Date.now();
    this.conversations.set(convo.id, convo);
    await idbPut('conversations', convo.id, convo);
  }

  async remove(id: string): Promise<void> {
    this.conversations.delete(id);
    if (this.currentId === id) this.currentId = null;
    await idbDelete('conversations', id);
  }

  async clearAll(): Promise<void> {
    this.conversations.clear();
    this.currentId = null;
    await idbClear('conversations');
  }

  private sort(): void {
    // Map iteration order is insertion order; list() sorts on read.
  }
}

export function titleFrom(text: string): string {
  const clean = text.replace(/\s+/g, ' ').trim();
  if (!clean) return 'New conversation';
  return clean.length > 46 ? `${clean.slice(0, 46)}…` : clean;
}

export async function loadSetting<T>(key: string, fallback: T): Promise<T> {
  const value = await idbGet<T>('settings', key);
  return value === undefined ? fallback : value;
}

export async function saveSetting(key: string, value: unknown): Promise<void> {
  await idbPut('settings', key, value);
}
