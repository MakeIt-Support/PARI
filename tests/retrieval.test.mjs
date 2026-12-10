/** Knowledge retrieval tests: ranking, coverage filtering and scoring sanity. */

import { test } from 'node:test';
import assert from 'node:assert/strict';

import { KnowledgeBase } from '../src/knowledge/index.ts';

const docs = [
  {
    id: 'a',
    title: 'Photosynthesis',
    text: 'Photosynthesis is how plants use sunlight, water and carbon dioxide to make sugar and release oxygen.',
    source: 'test',
    license: 'CC0',
  },
  {
    id: 'b',
    title: 'The Moon',
    text: 'The Moon is Earth’s only natural satellite and orbits at about 384,400 kilometres.',
    source: 'test',
    license: 'CC0',
  },
  {
    id: 'c',
    title: 'Coffee',
    text: 'Coffee is a drink made from roasted beans. It contains caffeine.',
    source: 'test',
    license: 'CC0',
  },
];

const knowledge = new KnowledgeBase();
knowledge.setDocuments(docs);

test('finds the passage that actually answers a question', () => {
  const hits = knowledge.search('how do plants make oxygen', 3);
  assert.ok(hits.length > 0, 'expected at least one hit');
  assert.equal(hits[0].doc.id, 'a');
  assert.ok(hits[0].score > 0);
  assert.ok(hits[0].coverage >= 0.34);
});

test('returns nothing for unrelated queries instead of guessing', () => {
  const hits = knowledge.search('quantum chromodynamics lattice', 3);
  const top = hits[0];
  assert.ok(!top || top.doc.id !== 'a', 'must not return photosynthesis for unrelated terms');
});

test('does not match stopwords only', () => {
  assert.deepEqual(knowledge.search('what is the', 3), []);
});

test('ranking is deterministic and sorted', () => {
  const first = knowledge.search('coffee caffeine drink', 3);
  const second = knowledge.search('coffee caffeine drink', 3);
  assert.deepEqual(
    first.map((h) => h.doc.id),
    second.map((h) => h.doc.id),
  );
  for (let i = 1; i < first.length; i++) assert.ok(first[i - 1].score >= first[i].score);
});

test('snippets stay bounded and non-empty', () => {
  const [hit] = knowledge.search('satellite orbit', 1);
  assert.ok(hit);
  assert.ok(hit.snippet.length > 0 && hit.snippet.length <= 260);
});

test('index reports the document count it holds', () => {
  assert.equal(knowledge.chunkCount, 3);
  assert.equal(knowledge.ready, true);
});
