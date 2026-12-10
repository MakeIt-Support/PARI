/**
 * Prompt construction.
 *
 * PARI is a small base-style model, so the prompt shape matters more than it
 * does for large instruction-tuned models. Two formats are used, both taken
 * from the corpus PARI was actually trained on:
 *
 *   qa            context + "Question: …\nAnswer:"   (SQuAD / GSM8K format)
 *   continuation   the user's text, continued          (TinyStories format)
 *
 * Everything is fitted to the model's real context window: retrieved passages
 * are trimmed first, then older conversation turns.
 */

import type { PariTokenizer } from './tokenizer';

export type PromptMode = 'qa' | 'continuation';

export interface ChatMessage {
  role: 'user' | 'assistant';
  content: string;
}

export interface KnowledgePassage {
  id: string;
  title: string;
  text: string;
  source: string;
  url?: string;
  license?: string;
  score?: number;
}

export interface PromptBuild {
  text: string;
  ids: number[];
  promptTokens: number;
  mode: PromptMode;
  truncatedHistory: number;
  truncatedKnowledge: boolean;
  usedPassages: KnowledgePassage[];
}

export interface BuildPromptArgs {
  messages: ChatMessage[];
  knowledge: KnowledgePassage[];
  tokenizer: PariTokenizer;
  maxTokens: number;
  mode: PromptMode;
}

/**
 * Heuristic for whether a message should trigger knowledge retrieval and the
 * question-answering prompt format. Creative and conversational prompts are
 * answered by continuation from the model alone. This is a documented routing
 * rule, not a learned classifier.
 */
export function looksFactual(text: string): boolean {
  const trimmed = text.trim().toLowerCase();
  if (!trimmed) return false;
  if (trimmed.includes('?')) return true;
  return /^(what|why|how|who|whom|when|where|which|explain|define|describe|tell me about|give me information|is |are |was |were |can |does |do |did )\b/.test(
    trimmed,
  );
}

export function truncateWords(text: string, words: number): string {
  const parts = text.trim().split(/\s+/);
  if (parts.length <= words) return parts.join(' ');
  return `${parts.slice(0, words).join(' ')}…`;
}

export function buildPrompt(args: BuildPromptArgs): PromptBuild {
  const { messages, knowledge, tokenizer, maxTokens, mode } = args;
  const lastUser = [...messages].reverse().find((m) => m.role === 'user');
  const question = (lastUser?.content ?? '').trim();
  const priorTurns = messages.slice(0, messages.lastIndexOf(lastUser as ChatMessage));

  let passages = knowledge.slice(0, 2);
  let history = priorTurns.slice(-4);
  let text = '';
  let ids: number[] = [];

  const render = (): string => {
    // The corpus uses SQuAD/GSM8K style "Question: … / Answer:" turns, so the
    // prompt uses the same literal wording. ("Q:" put the model out of
    // distribution and made it continue with a new drill instead of an answer.)
    const followUp = history.length
      ? history.map((t) => `${t.role === 'user' ? 'Question' : 'Answer'}: ${truncateWords(t.content, 24)}`).join('\n') + '\n'
      : '';
    if (mode === 'continuation') {
      return followUp ? `${followUp}${question}` : question;
    }
    const context = passages.map((p) => truncateWords(p.text, 60)).join(' ');
    const asked = `${followUp}Question: ${question}\nAnswer:`;
    return context ? `${context}\n\n${asked}` : asked;
  };

  // Shrink context until the prompt fits the window.
  for (let attempt = 0; attempt < 8; attempt++) {
    text = render();
    ids = [tokenizer.bosId, ...tokenizer.encode(text)];
    if (ids.length <= maxTokens) break;
    if (history.length) {
      history = history.slice(1);
      continue;
    }
    if (passages.length > 1) {
      passages = passages.slice(0, 1);
      continue;
    }
    if (passages.length === 1) {
      passages = [{ ...passages[0], text: truncateWords(passages[0].text, Math.max(12, 60 - attempt * 8)) }];
      continue;
    }
    // Last resort: keep the tail of the question itself.
    const tail = ids.slice(-(maxTokens - 4));
    ids = [tokenizer.bosId, ...tail.filter((id) => id !== tokenizer.bosId)];
    text = tokenizer.decode(ids.slice(1));
    break;
  }

  return {
    text,
    ids,
    promptTokens: ids.length,
    mode,
    truncatedHistory: priorTurns.length - history.length,
    truncatedKnowledge: passages.length < knowledge.slice(0, 2).length,
    usedPassages: passages,
  };
}

/**
 * Deterministic extractive summary of older conversation history. This is not a
 * neural summary: it selects the most informative earlier sentences so the
 * prompt can carry more context than the window allows.
 */
export function summarizeHistory(messages: ChatMessage[], maxChars = 480): string {
  const older = messages.slice(0, Math.max(0, messages.length - 4));
  if (!older.length) return '';
  const lines = older.map((m) => {
    const sentences = m.content.split(/(?<=[.!?])\s+/).filter((s) => s.trim().length > 12);
    return `${m.role === 'user' ? 'Q' : 'A'}: ${sentences.slice(0, 2).join(' ')}`;
  });
  const joined = lines.join('\n');
  return joined.length > maxChars ? `${joined.slice(0, maxChars)}…` : joined;
}

/** True when generated text has degenerated into a repeating loop. */
export function looksRepetitive(text: string): boolean {
  const words = text.trim().toLowerCase().split(/\s+/);
  if (words.length < 16) return false;
  const tail = words.slice(-24);
  const counts = new Map<string, number>();
  for (const w of tail) counts.set(w, (counts.get(w) ?? 0) + 1);
  return Math.max(...counts.values()) >= 6;
}
