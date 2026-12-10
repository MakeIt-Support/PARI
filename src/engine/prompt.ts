/**
 * Prompt construction.
 *
 * PARI is a small base-style model, so the prompt shape matters more than it
 * does for large instruction-tuned models. The corpus is written in three
 * shapes, and the prompt copies them literally:
 *
 *   chat          "### Instruction: ... / ### Response: ..."   (Alpaca, Dolly)
 *   qa            same, with a "### Context:" block            (retrieval)
 *   continuation  the user's text, continued                   (TinyStories)
 *
 * The v3 corpus gives most of its budget to instruction, conversation and
 * encyclopedia text, and the instruction shape is now the default for chat.
 * Everything is fitted to the model's real context window: retrieved passages
 * are trimmed first, then older conversation turns.
 */

import type { PariTokenizer } from './tokenizer';

export type PromptMode = 'chat' | 'qa' | 'continuation';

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

/** Creative requests are continued as prose; everything else uses the instruction format. */
export function isCreativeRequest(text: string): boolean {
  const trimmed = text.trim().toLowerCase();
  return /^(write|compose|continue|finish|tell me a story|make up|imagine|describe a scene)\b/.test(trimmed) ||
    /\b(story|poem|song|tale|scene)\b/.test(trimmed);
}

/** Greetings and thanks are conversation, not questions that need a passage. */
export function isSmallTalk(text: string): boolean {
  const trimmed = text.trim().toLowerCase();
  return /^(hi|hello|hey|yo|thanks|thank you|good (morning|afternoon|evening)|how are you|how is it going|how's it going|who are you|what can you do|what are you|bye|goodbye|ok|okay|great|cool|nice)\b/.test(
    trimmed,
  );
}

/** Heuristic for whether a message should trigger knowledge and web retrieval. */
export function looksFactual(text: string): boolean {
  if (isSmallTalk(text)) return false;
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

function renderChatTurn(message: ChatMessage): string {
  if (message.role === 'user') return `### Instruction:\n${truncateWords(message.content, 60)}`;
  return `### Response:\n${truncateWords(message.content, 80)}`;
}

export function buildPrompt(args: BuildPromptArgs): PromptBuild {
  const { messages, knowledge, tokenizer, maxTokens, mode } = args;
  const lastUser = [...messages].reverse().find((m) => m.role === 'user');
  const question = (lastUser?.content ?? '').trim();
  const priorTurns = lastUser ? messages.slice(0, messages.lastIndexOf(lastUser)) : [];

  let passages = knowledge.slice(0, 2);
  let history = priorTurns.slice(-6);
  let text = '';
  let ids: number[] = [];

  const render = (): string => {
    if (mode === 'continuation') {
      return question;
    }
    const earlier = history.length
      ? `${history.map(renderChatTurn).join('\n\n')}\n\n`
      : '';
    const context = mode === 'qa' && passages.length
      ? `\n### Context:\n${passages.map((p) => truncateWords(p.text, 70)).join('\n\n')}`
      : '';
    return `${earlier}### Instruction:\n${question}${context}\n### Response:\n`;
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
      passages = [{ ...passages[0], text: truncateWords(passages[0].text, Math.max(12, 70 - attempt * 10)) }];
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

/** True when the model started a new training example instead of finishing this one. */
export function looksDrifted(text: string): boolean {
  return /\n\s*#{0,3}\s*(Instruction|Question|Response|Context):\s*\n/.test(`\n${text.slice(6)}`);
}
