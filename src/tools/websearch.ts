/**
 * Web search tool.
 *
 * This is a real live lookup, not a model guess. It asks the public Wikipedia
 * search API for articles that match the question and returns their opening
 * paragraphs. The text is then placed in the prompt as context, exactly like a
 * passage from the local knowledge index, and it is labelled in the UI with its
 * source and link.
 *
 * Two network calls leave the device while this is on: the search itself and
 * the article extracts. Nothing is sent except the search words. The user can
 * switch the tool off in Settings, and the app then makes no search request.
 */

export interface WebPassage {
  id: string;
  title: string;
  text: string;
  source: string;
  url: string;
  license: string;
}

const API = 'https://en.wikipedia.org/w/api.php';
const TIMEOUT_MS = 7000;

async function getJson(url: string, signal?: AbortSignal): Promise<unknown> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), TIMEOUT_MS);
  const onAbort = () => controller.abort();
  signal?.addEventListener('abort', onAbort);
  try {
    const response = await fetch(url, { signal: controller.signal, headers: { Accept: 'application/json' } });
    if (!response.ok) throw new Error(`search failed with HTTP ${response.status}`);
    return await response.json();
  } finally {
    window.clearTimeout(timer);
    signal?.removeEventListener('abort', onAbort);
  }
}

/** Strip the question words so the search engine sees the subject, not the question. */
export function searchTerms(question: string): string {
  const cleaned = question
    .replace(/[?!.]+/g, ' ')
    .replace(
      /\b(what|who|whom|whose|why|how|when|where|which|is|are|was|were|do|does|did|can|could|would|should|the|a|an|of|to|in|on|for|please|tell|me|about|explain|define)\b/gi,
      ' ',
    )
    .replace(/\s+/g, ' ')
    .trim();
  return cleaned || question.trim();
}

async function searchTitles(query: string, limit: number, signal?: AbortSignal): Promise<string[]> {
  const searchUrl =
    `${API}?action=query&format=json&origin=*&list=search&srlimit=${Math.max(1, Math.min(limit + 2, 5))}` +
    `&srsearch=${encodeURIComponent(query.slice(0, 220))}`;
  const found = (await getJson(searchUrl, signal)) as {
    query?: { search?: { title: string }[] };
  };
  return (found.query?.search ?? []).map((hit) => hit.title);
}

export async function webSearch(question: string, limit = 2, signal?: AbortSignal): Promise<WebPassage[]> {
  // The full question usually finds the right article ("What is the capital of
  // France?" finds Paris). A stripped keyword query is the fallback, not the
  // first attempt: it drops the relation between the words.
  const phrase = question.replace(/[?!]+\s*$/, '').replace(/\s+/g, ' ').trim();
  let titles = phrase ? await searchTitles(phrase, limit, signal) : [];
  if (!titles.length) {
    const terms = searchTerms(question);
    if (terms && terms !== phrase) titles = await searchTitles(terms, limit, signal);
  }
  titles = titles.slice(0, Math.max(1, limit));
  if (!titles.length) return [];

  const extractUrl =
    `${API}?action=query&format=json&origin=*&prop=extracts&exintro=1&explaintext=1&redirects=1` +
    `&titles=${encodeURIComponent(titles.join('|'))}`;
  const extracts = (await getJson(extractUrl, signal)) as {
    query?: { pages?: Record<string, { title?: string; extract?: string }> };
  };
  const pages = Object.values(extracts.query?.pages ?? {});

  const passages: WebPassage[] = [];
  for (const title of titles) {
    const page = pages.find((p) => (p.title ?? '').toLowerCase() === title.toLowerCase());
    const text = (page?.extract ?? '').trim();
    if (!text) continue;
    passages.push({
      id: `web-${title.toLowerCase().replace(/[^a-z0-9]+/g, '-')}`,
      title,
      text: text.slice(0, 900),
      source: 'Wikipedia (live web search)',
      url: `https://en.wikipedia.org/wiki/${encodeURIComponent(title.replace(/ /g, '_'))}`,
      license: 'CC BY-SA 4.0',
    });
  }
  return passages.slice(0, limit);
}
