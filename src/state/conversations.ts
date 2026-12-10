/**
 * Conversation history, projects and settings, persisted locally in IndexedDB.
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
  via?: 'local' | 'web';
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
  projectId: string | null;
  messages: ChatMessageRecord[];
}

export interface Project {
  id: string;
  name: string;
  createdAt: number;
}

/**
 * Storage is best effort. A locked profile or a full disk must not stop a chat
 * from working: the conversation then lives in memory for this session only.
 */
async function put(store: 'conversations' | 'projects', key: string, value: unknown): Promise<void> {
  try {
    await idbPut(store, key, value);
  } catch {
    // In-memory only for this session.
  }
}

async function drop(store: 'conversations', key: string): Promise<void> {
  try {
    await idbDelete(store, key);
  } catch {
    // Nothing to delete if storage never opened.
  }
}

export function newId(prefix = 'c'): string {
  return `${prefix}-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
}

export class ConversationStore {
  private conversations = new Map<string, Conversation>();
  private projects = new Map<string, Project>();
  currentId: string | null = null;
  /** Active project filter. null means "All chats". */
  activeProject: string | null = null;

  async load(): Promise<void> {
    const all = await idbGetAll<Conversation>('conversations');
    this.conversations = new Map(
      all.map((c) => [c.id, { ...c, projectId: c.projectId ?? null }]),
    );
    const projects = (await idbGet<Project[]>('projects', 'list')) ?? [];
    this.projects = new Map(projects.map((p) => [p.id, p]));
  }

  list(): Conversation[] {
    const all = [...this.conversations.values()];
    const filtered = this.activeProject
      ? all.filter((c) => c.projectId === this.activeProject)
      : all;
    return filtered.sort((a, b) => b.updatedAt - a.updatedAt);
  }

  allConversations(): Conversation[] {
    return [...this.conversations.values()];
  }

  search(query: string): Conversation[] {
    const needle = query.trim().toLowerCase();
    if (!needle) return this.list();
    return this.list().filter(
      (c) =>
        c.title.toLowerCase().includes(needle) ||
        c.projectId === needle ||
        c.messages.some((m) => m.content.toLowerCase().includes(needle)),
    );
  }

  get(id: string): Conversation | undefined {
    return this.conversations.get(id);
  }

  current(): Conversation | undefined {
    return this.currentId ? this.conversations.get(this.currentId) : undefined;
  }

  async create(title = 'New conversation', projectId: string | null = this.activeProject): Promise<Conversation> {
    const now = Date.now();
    const convo: Conversation = { id: newId(), title, createdAt: now, updatedAt: now, projectId, messages: [] };
    this.conversations.set(convo.id, convo);
    this.currentId = convo.id;
    await put('conversations', convo.id, convo);
    return convo;
  }

  async save(convo: Conversation): Promise<void> {
    convo.updatedAt = Date.now();
    this.conversations.set(convo.id, convo);
    await put('conversations', convo.id, convo);
  }

  async rename(id: string, title: string): Promise<void> {
    const convo = this.conversations.get(id);
    if (!convo) return;
    convo.title = title.trim().slice(0, 80) || convo.title;
    await this.save(convo);
  }

  async remove(id: string): Promise<void> {
    this.conversations.delete(id);
    if (this.currentId === id) this.currentId = null;
    await drop('conversations', id);
  }

  async clearAll(): Promise<void> {
    this.conversations.clear();
    this.currentId = null;
    try {
      await idbClear('conversations');
    } catch {
      // Memory is already cleared.
    }
  }

  // ------------------------------------------------------------- projects

  projectList(): Project[] {
    return [...this.projects.values()].sort((a, b) => a.createdAt - b.createdAt);
  }

  projectName(id: string | null): string {
    if (!id) return 'All chats';
    return this.projects.get(id)?.name ?? 'All chats';
  }

  projectCount(id: string): number {
    return this.allConversations().filter((c) => c.projectId === id).length;
  }

  async createProject(name: string): Promise<Project> {
    const project: Project = { id: newId('p'), name: name.trim().slice(0, 40) || 'New project', createdAt: Date.now() };
    this.projects.set(project.id, project);
    await this.persistProjects();
    return project;
  }

  async renameProject(id: string, name: string): Promise<void> {
    const project = this.projects.get(id);
    if (!project) return;
    project.name = name.trim().slice(0, 40) || project.name;
    await this.persistProjects();
  }

  /** Deleting a project keeps its chats: they move back to "All chats". */
  async removeProject(id: string): Promise<void> {
    this.projects.delete(id);
    await this.persistProjects();
    for (const convo of this.allConversations()) {
      if (convo.projectId === id) {
        convo.projectId = null;
        await put('conversations', convo.id, convo);
      }
    }
    if (this.activeProject === id) this.activeProject = null;
  }

  async assignProject(conversationId: string, projectId: string | null): Promise<void> {
    const convo = this.conversations.get(conversationId);
    if (!convo) return;
    convo.projectId = projectId;
    await this.save(convo);
  }

  private async persistProjects(): Promise<void> {
    await put('projects', 'list', [...this.projects.values()]);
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
