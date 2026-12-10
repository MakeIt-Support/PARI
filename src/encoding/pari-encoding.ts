/**
 * PARI's experimental character encoding module.
 *
 * The original PARI concept mapped letters to numbers (A=1 … Z=26). This module
 * keeps that idea as an *analysis* tool: it shows the numeric encoding of text,
 * letter-value statistics and reversibility.
 *
 * It is explicitly NOT how the language model works. The model uses the byte
 * level BPE tokenizer in src/engine/tokenizer.ts and learned embeddings. Turning
 * letters into numbers does not create intelligence, and this module never
 * feeds the neural network.
 */

export interface EncodingResult {
  text: string;
  letters: { char: string; value: number; index: number }[];
  numbers: number[];
  sum: number;
  checksum: number;
  wordValues: { word: string; value: number }[];
  nonLetters: number;
}

const A = 'A'.charCodeAt(0);

export function letterValue(char: string): number | null {
  const code = char.toUpperCase().charCodeAt(0);
  if (code < A || code > A + 25) return null;
  return code - A + 1;
}

export function encodeText(text: string): EncodingResult {
  const letters: EncodingResult['letters'] = [];
  const numbers: number[] = [];
  const wordValues: { word: string; value: number }[] = [];
  let nonLetters = 0;
  let sum = 0;

  for (let i = 0; i < text.length; i++) {
    const value = letterValue(text[i]);
    if (value === null) {
      if (!/\s/.test(text[i])) nonLetters += 1;
      continue;
    }
    letters.push({ char: text[i], value, index: i });
    numbers.push(value);
    sum += value;
  }

  for (const word of text.split(/\s+/)) {
    const vals = [...word].map(letterValue).filter((v): v is number => v !== null);
    if (vals.length) wordValues.push({ word, value: vals.reduce((a, b) => a + b, 0) });
  }

  // Cheap rolling checksum over the numeric stream (documented, not security).
  let checksum = 0;
  numbers.forEach((n, i) => {
    checksum = (checksum * 31 + n * (i + 1)) % 1_000_003;
  });

  return { text, letters, numbers, sum, checksum, wordValues, nonLetters };
}

export function decodeNumbers(numbers: readonly number[]): string {
  return numbers
    .map((n) => (n >= 1 && n <= 26 ? String.fromCharCode(A + n - 1) : '?'))
    .join('');
}

export function formatEncoding(result: EncodingResult, limit = 60): string {
  const shown = result.numbers.slice(0, limit).join(' ');
  return result.numbers.length > limit ? `${shown} … (${result.numbers.length} letters)` : shown;
}
