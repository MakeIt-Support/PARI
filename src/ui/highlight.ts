/**
 * Minimal syntax highlighter (no dependencies, no network).
 * Deliberately simple: it colours comments, strings, numbers and keywords for
 * the languages PARI is most likely to emit, and escapes everything else.
 */

const KEYWORDS: Record<string, string[]> = {
  javascript: ['const', 'let', 'var', 'function', 'return', 'if', 'else', 'for', 'while', 'class', 'new', 'await', 'async', 'import', 'export', 'from', 'try', 'catch', 'finally', 'throw', 'typeof', 'instanceof', 'this', 'null', 'undefined', 'true', 'false', 'of', 'in', 'switch', 'case', 'break', 'continue', 'default', 'extends', 'super'],
  typescript: ['const', 'let', 'var', 'function', 'return', 'if', 'else', 'for', 'while', 'class', 'new', 'await', 'async', 'import', 'export', 'from', 'try', 'catch', 'finally', 'throw', 'typeof', 'interface', 'type', 'enum', 'implements', 'public', 'private', 'protected', 'readonly', 'this', 'null', 'undefined', 'true', 'false', 'of', 'in', 'switch', 'case', 'break', 'continue', 'as', 'satisfies', 'extends', 'super'],
  python: ['def', 'class', 'return', 'if', 'elif', 'else', 'for', 'while', 'import', 'from', 'as', 'with', 'try', 'except', 'finally', 'raise', 'lambda', 'yield', 'async', 'await', 'in', 'is', 'not', 'and', 'or', 'None', 'True', 'False', 'pass', 'break', 'continue', 'global', 'nonlocal', 'assert', 'del'],
  json: ['true', 'false', 'null'],
  bash: ['if', 'then', 'else', 'fi', 'for', 'do', 'done', 'while', 'function', 'return', 'export', 'echo', 'cd', 'npm', 'node', 'git'],
  sql: ['select', 'from', 'where', 'join', 'on', 'group', 'by', 'order', 'insert', 'into', 'values', 'update', 'set', 'delete', 'create', 'table'],
  rust: ['fn', 'let', 'mut', 'pub', 'impl', 'struct', 'enum', 'match', 'if', 'else', 'for', 'while', 'return', 'use', 'mod', 'trait', 'self', 'Self', 'true', 'false'],
};

const ALIASES: Record<string, string> = {
  js: 'javascript', jsx: 'javascript', ts: 'typescript', tsx: 'typescript',
  py: 'python', sh: 'bash', shell: 'bash', zsh: 'bash', yml: 'yaml', html: 'html', css: 'css',
};

function escapeHtml(text: string): string {
  return text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

export function highlight(code: string, language: string): string {
  const lang = ALIASES[language.toLowerCase()] ?? language.toLowerCase();
  const keywords = new Set(KEYWORDS[lang] ?? []);
  const out: string[] = [];
  const pattern =
    /(\/\/[^\n]*|#[^\n]*|\/\*[\s\S]*?\*\/)|("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|`(?:[^`\\]|\\.)*`)|(\b\d+(?:\.\d+)?\b)|([A-Za-z_$][A-Za-z0-9_$]*)/g;
  let last = 0;
  let match: RegExpExecArray | null;
  while ((match = pattern.exec(code))) {
    if (match.index > last) out.push(escapeHtml(code.slice(last, match.index)));
    const [whole, comment, string, number, word] = match;
    if (comment) out.push(`<span class="tok-comment">${escapeHtml(comment)}</span>`);
    else if (string) out.push(`<span class="tok-string">${escapeHtml(string)}</span>`);
    else if (number) out.push(`<span class="tok-number">${escapeHtml(number)}</span>`);
    else if (word) {
      if (keywords.has(word)) out.push(`<span class="tok-keyword">${escapeHtml(word)}</span>`);
      else if (lang === 'json' && /^[a-z_]+$/.test(word)) out.push(escapeHtml(word));
      else if (/^[A-Z]/.test(word)) out.push(`<span class="tok-type">${escapeHtml(word)}</span>`);
      else out.push(escapeHtml(word));
    } else out.push(escapeHtml(whole));
    last = match.index + whole.length;
  }
  out.push(escapeHtml(code.slice(last)));
  return out.join('');
}
