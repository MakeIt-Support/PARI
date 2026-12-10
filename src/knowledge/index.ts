/**
 * PARI knowledge system, retrieval, not training.
 *
 * The shipped index is built offline from licensed Hugging Face / public
 * sources (see knowledge/build_knowledge.py) and served as static JSON shards.
 * At runtime it is loaded into the browser and searched with a BM25 ranking
 * plus phrase/coverage boosts. Users can add their own documents, which are
 * stored in IndexedDB and searched the same way.
 *
 * Retrieved passages are handed to PARI as prompt context. They are NOT merged
 * into the model's weights, and the UI never calls them "learned" knowledge.
 */

import { idbDelete, idbGet, idbPut } from '../engine/cache.ts';

export interface KnowledgeDoc {
  id: string;
  title: string;
  text: string;
  source: string;
  url?: string;
  license?: string;
  addedAt?: number;
}

export interface KnowledgeManifest {
  version: number;
  built_at: string;
  sources: { id: string; license: string; url: string; docs: number }[];
  docs: number;
  chunks: number;
  shards: string[];
  note: string;
}

export interface SearchHit {
  doc: KnowledgeDoc;
  score: number;
  coverage: number;
  matchedTerms: string[];
  snippet: string;
}

interface IndexedDoc {
  doc: KnowledgeDoc;
  terms: Map<string, number>;
  length: number;
  lower: string;
}

const STOPWORDS = new Set(
  `a an the and or but if then than that this these those of in on at to for from by with without is are was were be been being do does did doing have has had having i you he she it we they me him her us them my your his its our their as not no nor so such only own same too very can will just should now what which who whom when where why how`.split(
    /\s+/,
  ),
);

export function tokenizeForSearch(text: string): string[] {
  const raw = text.toLowerCase().match(/[a-z0-9][a-z0-9'-]{1,}/g) ?? [];
  const out: string[] = [];
  for (const word of raw) {
    if (STOPWORDS.has(word)) continue;
    out.push(word);
    // Light stemming so "running" matches "run" and "models" matches "model".
    for (const suffix of ['ing', 'edly', 'ed', 'es', 's']) {
      if (word.endsWith(suffix) && word.length - suffix.length >= 4) {
        out.push(word.slice(0, word.length - suffix.length));
        break;
      }
    }
  }
  return out;
}

function snippetAround(text: string, terms: string[], width = 240): string {
  const lower = text.toLowerCase();
  let best = -1;
  for (const term of terms) {
    const idx = lower.indexOf(term);
    if (idx >= 0 && (best < 0 || idx < best)) best = idx;
  }
  if (best < 0) return text.slice(0, width).trim();
  const start = Math.max(0, best - Math.floor(width / 3));
  const end = Math.min(text.length, start + width);
  return `${start > 0 ? '…' : ''}${text.slice(start, end).trim()}${end < text.length ? '…' : ''}`;
}

export class KnowledgeBase {
  manifest: KnowledgeManifest | null = null;
  docs: KnowledgeDoc[] = [];
  private indexed: IndexedDoc[] = [];
  private df = new Map<string, number>();
  private avgLength = 1;
  private loadedShards = 0;
  loadError: string | null = null;
  loading = false;
  builtInCount = 0;
  userCount = 0;
  indexBuildMs = 0;

  get ready(): boolean {
    return this.indexed.length > 0;
  }

  get chunkCount(): number {
    return this.indexed.length;
  }

  async load(baseUrl: string, onStatus?: (message: string) => void): Promise<void> {
    if (this.loading) return;
    this.loading = true;
    const started = performance.now();
    try {
      onStatus?.('Loading knowledge manifest');
      const res = await fetch(`${baseUrl}knowledge/manifest.json`, { cache: 'no-cache' });
      if (!res.ok) throw new Error(`Knowledge manifest missing (HTTP ${res.status})`);
      const manifest = (await res.json()) as KnowledgeManifest;
      this.manifest = manifest;

      const shards: KnowledgeDoc[] = [];
      for (const shard of manifest.shards) {
        onStatus?.(`Loading knowledge shard ${shards.length + 1}/${manifest.shards.length}`);
        const shardRes = await fetch(`${baseUrl}knowledge/${shard}`);
        if (!shardRes.ok) throw new Error(`Knowledge shard ${shard} failed (HTTP ${shardRes.status})`);
        const data = (await shardRes.json()) as { docs: KnowledgeDoc[] };
        shards.push(...data.docs);
        this.loadedShards += 1;
      }

      // A locked or full browser store must not hide the built-in index.
      let userDocs: KnowledgeDoc[] = [];
      try {
        userDocs = (await idbGet<KnowledgeDoc[]>('knowledge', 'user-docs')) ?? [];
      } catch {
        userDocs = [];
      }
      this.docs = [...shards, ...userDocs];
      this.builtInCount = shards.length;
      this.userCount = userDocs.length;
      this.buildIndex();
      onStatus?.(`Knowledge index ready: ${this.chunkCount} passages`);
    } catch (error) {
      this.loadError = error instanceof Error ? error.message : String(error);
      onStatus?.(`Knowledge unavailable: ${this.loadError}`);
    } finally {
      this.loading = false;
      this.indexBuildMs = performance.now() - started;
    }
  }

  /** Load documents without IndexedDB. Used by tests and by hosted variants. */
  setDocuments(docs: KnowledgeDoc[]): void {
    this.docs = docs;
    this.buildIndex();
  }

  private buildIndex(): void {
    this.indexed = [];
    this.df = new Map();
    let totalLength = 0;
    for (const doc of this.docs) {
      const terms = new Map<string, number>();
      const tokens = tokenizeForSearch(`${doc.title} ${doc.text}`);
      for (const token of tokens) terms.set(token, (terms.get(token) ?? 0) + 1);
      this.indexed.push({
        doc,
        terms,
        length: Math.max(tokens.length, 1),
        lower: `${doc.title}\n${doc.text}`.toLowerCase(),
      });
      totalLength += Math.max(tokens.length, 1);
      for (const term of terms.keys()) this.df.set(term, (this.df.get(term) ?? 0) + 1);
    }
    this.avgLength = this.indexed.length ? totalLength / this.indexed.length : 1;
  }

  /** Hybrid ranking: BM25 + title/phrase boosts + query coverage. */
  search(query: string, topN = 3): SearchHit[] {
    const terms = tokenizeForSearch(query);
    if (!terms.length || !this.indexed.length) return [];
    const unique = [...new Set(terms)];
    const N = this.indexed.length;
    const k1 = 1.4;
    const b = 0.75;
    const phrase = query.trim().toLowerCase();

    const hits: SearchHit[] = [];
    for (const entry of this.indexed) {
      let score = 0;
      let matched = 0;
      const matchedTerms: string[] = [];
      for (const term of unique) {
        const tf = entry.terms.get(term);
        if (!tf) continue;
        matched += 1;
        matchedTerms.push(term);
        const df = this.df.get(term) ?? 1;
        const idf = Math.log(1 + (N - df + 0.5) / (df + 0.5));
        score += idf * ((tf * (k1 + 1)) / (tf + k1 * (1 - b + (b * entry.length) / this.avgLength)));
      }
      if (!matched) continue;

      const coverage = matched / unique.length;
      // Require most of the meaningful query terms to appear: a single common
      // word match is not evidence that the passage answers the question.
      if (coverage < 0.5) continue;

      const titleLower = entry.doc.title.toLowerCase();
      for (const term of matchedTerms) {
        if (titleLower.includes(term)) score *= 1.12;
      }
      if (phrase.length > 6 && entry.lower.includes(phrase)) score *= 1.35;
      // Coverage matters: a passage matching all query terms beats a long one
      // matching a single common term.
      score *= 0.5 + coverage;

      hits.push({
        doc: entry.doc,
        score,
        coverage,
        matchedTerms,
        snippet: snippetAround(entry.doc.text, matchedTerms),
      });
    }

    hits.sort((a, b2) => b2.score - a.score);
    // Keep results that are competitive with the best match; unrelated
    // tail results are worse than no context at all for a small model.
    const bestScore = hits[0]?.score ?? 0;
    return hits.filter((hit) => hit.score >= bestScore * 0.45).slice(0, topN);
  }

  async addDocument(input: { title: string; text: string; source?: string; url?: string }): Promise<KnowledgeDoc> {
    const doc: KnowledgeDoc = {
      id: `user-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
      title: input.title.trim() || 'Untitled document',
      text: input.text.trim(),
      source: input.source?.trim() || 'Added by you',
      url: input.url?.trim() || undefined,
      license: 'Provided locally by the user',
      addedAt: Date.now(),
    };
    if (!doc.text) throw new Error('Document text is empty.');
    const existing = (await idbGet<KnowledgeDoc[]>('knowledge', 'user-docs')) ?? [];
    const next = [...existing, doc];
    await idbPut('knowledge', 'user-docs', next);
    this.docs.push(doc);
    this.userCount = next.length;
    this.buildIndex();
    return doc;
  }

  async removeUserDocument(id: string): Promise<void> {
    const existing = (await idbGet<KnowledgeDoc[]>('knowledge', 'user-docs')) ?? [];
    const next = existing.filter((d) => d.id !== id);
    await idbPut('knowledge', 'user-docs', next);
    this.docs = this.docs.filter((d) => d.id !== id);
    this.userCount = next.length;
    this.buildIndex();
  }

  async removeAllUserDocuments(): Promise<void> {
    await idbDelete('knowledge', 'user-docs');
    this.docs = this.docs.filter((d) => !d.id.startsWith('user-'));
    this.userCount = 0;
    this.buildIndex();
  }
}
