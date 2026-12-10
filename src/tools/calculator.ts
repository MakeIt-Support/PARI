/**
 * Calculator tool — exact arithmetic, computed locally.
 *
 * A small language model cannot be relied on for arithmetic: it predicts
 * digits, it does not add them. So when a message contains a plain arithmetic
 * expression, PARI computes the answer with integer/decimal arithmetic here and
 * shows it as a tool result, next to (never instead of) the model's own text.
 * The expression is also handed to the model as prompt context so it can talk
 * about the result.
 *
 * The evaluator is a shunting-yard parser over a fixed grammar. It never calls
 * `eval`, `Function` or a remote calculator.
 */

export interface CalcResult {
  /** The arithmetic the user asked for, e.g. "47 * 12". */
  expression: string;
  /** The same expression in plain ASCII, e.g. "47*12". */
  raw: string;
  /** Exact formatted answer. */
  result: string;
  /** True when the value is an exact integer. */
  exact: boolean;
}

const WORD_OPS: [RegExp, string][] = [
  [/\bdivided\s+by\b/gi, '/'],
  [/\bmultiplied\s+by\b/gi, '*'],
  [/\btimes\b/gi, '*'],
  [/\bplus\b/gi, '+'],
  [/\bminus\b/gi, '-'],
  [/\bover\b/gi, '/'],
  [/\bmod(?:ulo)?\b/gi, '%'],
  [/\bpower(?:ed)?\s+(?:of|to)\b/gi, '^'],
  [/[×✕]/g, '*'],
  [/[÷]/g, '/'],
  [/\*\*/g, '^'],
  [/\bx\b(?=\s*\d)|(?<=\d)\s*x\s*(?=\d)/gi, '*'],
];

const LEAD_IN =
  /^(?:what(?:'s|\s+is)|whats|calculate|compute|work\s+out|solve|evaluate|how\s+much\s+is|how\s+many\s+is)\s*/i;

/** Normalise a message into an arithmetic expression, or null if it is not one. */
export function toExpression(text: string): string | null {
  let body = text.trim().replace(/[?]+$/g, '').trim();
  body = body.replace(LEAD_IN, '');
  for (const [pattern, replacement] of WORD_OPS) body = body.replace(pattern, replacement);
  body = body.replace(/[\s,]/g, '');
  if (!body) return null;
  // Only arithmetic characters may remain, and it must contain an operator.
  if (!/^[-+*/%^().\d]+$/.test(body)) return null;
  if (!/[+\-*/%^]/.test(body)) return null;
  if (!/\d/.test(body)) return null;
  if (/[+\-*/%^.]{2,}/.test(body.replace(/^-/, ''))) return null;
  return body;
}

type Token = { kind: 'number'; value: number } | { kind: 'op'; value: string };

function tokenize(expression: string): Token[] | null {
  const tokens: Token[] = [];
  let i = 0;
  while (i < expression.length) {
    const ch = expression[i];
    if (/\d/.test(ch) || (ch === '.' && /\d/.test(expression[i + 1] ?? ''))) {
      let j = i;
      while (j < expression.length && /[\d.]/.test(expression[j])) j += 1;
      const raw = expression.slice(i, j);
      const value = Number(raw);
      if (!Number.isFinite(value)) return null;
      tokens.push({ kind: 'number', value });
      i = j;
      continue;
    }
    if ('+-*/%^()'.includes(ch)) {
      tokens.push({ kind: 'op', value: ch });
      i += 1;
      continue;
    }
    return null;
  }
  return tokens;
}

const PRECEDENCE: Record<string, number> = { '+': 1, '-': 1, '*': 2, '/': 2, '%': 2, '^': 3 };

function apply(values: number[], op: string): boolean {
  if (values.length < 2) return false;
  const b = values.pop() as number;
  const a = values.pop() as number;
  let out: number;
  switch (op) {
    case '+':
      out = a + b;
      break;
    case '-':
      out = a - b;
      break;
    case '*':
      out = a * b;
      break;
    case '/':
      if (b === 0) return false;
      out = a / b;
      break;
    case '%':
      if (b === 0) return false;
      out = a % b;
      break;
    case '^':
      out = a ** b;
      break;
    default:
      return false;
  }
  if (!Number.isFinite(out)) return false;
  values.push(out);
  return true;
}

/** Evaluate with precedence and parentheses; returns null on any invalid input. */
export function evaluateExpression(expression: string): number | null {
  const tokens = tokenize(expression);
  if (!tokens || !tokens.length) return null;

  const values: number[] = [];
  const ops: string[] = [];
  let expectOperand = true;

  for (let i = 0; i < tokens.length; i += 1) {
    const token = tokens[i];
    if (token.kind === 'number') {
      if (!expectOperand) return null;
      values.push(token.value);
      expectOperand = false;
      continue;
    }
    const op = token.value;
    if (op === '(') {
      if (!expectOperand) return null;
      ops.push(op);
      continue;
    }
    if (op === ')') {
      while (ops.length && ops[ops.length - 1] !== '(') {
        if (!apply(values, ops.pop() as string)) return null;
      }
      if (ops.pop() !== '(') return null;
      continue;
    }
    if (op === '-' && expectOperand) {
      // Unary minus: fold into the following number.
      const next = tokens[i + 1];
      if (!next || next.kind !== 'number') return null;
      values.push(-next.value);
      i += 1;
      expectOperand = false;
      continue;
    }
    if (expectOperand) return null;
    if (op === '^') {
      // Right-associative.
      ops.push(op);
      expectOperand = true;
      continue;
    }
    while (ops.length && ops[ops.length - 1] !== '(' && PRECEDENCE[ops[ops.length - 1]] >= PRECEDENCE[op]) {
      if (!apply(values, ops.pop() as string)) return null;
    }
    ops.push(op);
    expectOperand = true;
  }

  if (expectOperand) return null;
  while (ops.length) {
    const op = ops.pop() as string;
    if (op === '(') return null;
    if (!apply(values, op)) return null;
  }
  return values.length === 1 ? values[0] : null;
}

export function formatNumber(value: number): string {
  if (Number.isInteger(value) && Math.abs(value) < 1e15) return value.toLocaleString('en-US');
  const fixed = Number(value.toPrecision(12));
  return String(fixed);
}

/** Detect and compute an arithmetic request in a chat message. */
export function findCalculator(text: string): CalcResult | null {
  const expression = toExpression(text);
  if (!expression) return null;
  const value = evaluateExpression(expression);
  if (value === null) return null;
  return {
    expression: expression
      .replace(/\*/g, ' × ')
      .replace(/\//g, ' ÷ ')
      .replace(/\^/g, ' ^ ')
      .replace(/\s+/g, ' ')
      .trim(),
    raw: expression,
    result: formatNumber(value),
    exact: Number.isInteger(value),
  };
}
