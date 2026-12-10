/**
 * Calculator tool tests.
 *
 * The tool exists because a small transformer guesses digits rather than
 * computing them. These cases pin the behaviour that matters: real arithmetic
 * answers for arithmetic questions, and no capture of ordinary prose.
 */

import { test } from 'node:test';
import assert from 'node:assert/strict';

import { findCalculator, evaluateExpression, toExpression } from '../src/tools/calculator.ts';

test('evaluates with correct precedence', () => {
  assert.equal(evaluateExpression('2+3*4'), 14);
  assert.equal(evaluateExpression('(2+3)*4'), 20);
  assert.equal(evaluateExpression('10-2-3'), 5);
  assert.equal(evaluateExpression('2^3^2'), 512, 'exponentiation is right-associative');
  assert.equal(evaluateExpression('-7+2'), -5, 'unary minus is folded into the number');
  assert.equal(evaluateExpression('100/4/5'), 5);
  assert.equal(evaluateExpression('7%3'), 1);
});

test('rejects invalid or unsafe expressions instead of guessing', () => {
  assert.equal(evaluateExpression('1/0'), null);
  assert.equal(evaluateExpression('2+'), null);
  assert.equal(evaluateExpression('(1+2'), null);
  assert.equal(evaluateExpression('1+2)'), null);
  assert.equal(evaluateExpression('a+b'), null);
  assert.equal(evaluateExpression('alert(1)'), null);
});

test('extracts an expression from the ways people ask', () => {
  assert.equal(toExpression('What is 47 * 12?'), '47*12');
  assert.equal(toExpression('whats 5+5'), '5+5');
  assert.equal(toExpression('calculate 120 / 7'), '120/7');
  assert.equal(toExpression('How much is 12 times 12?'), '12*12');
  assert.equal(toExpression('3 divided by 4'), '3/4');
  assert.equal(toExpression('what is 2 to the power of 10'), null, 'unsupported wording is not guessed at');
});

test('does not fire on ordinary sentences', () => {
  assert.equal(findCalculator('What is a river?'), null);
  assert.equal(findCalculator('Tell me a story about a robot.'), null);
  assert.equal(findCalculator('Is 5 a prime number?'), null);
});

test('returns human-readable exact results', () => {
  assert.deepEqual(findCalculator('What is 47 * 12?'), {
    expression: '47 × 12',
    raw: '47*12',
    result: '564',
    exact: true,
  });
  assert.equal(findCalculator('What is 512 + 389?')?.result, '901');
  assert.equal(findCalculator('What is 1234567 * 89?')?.result, '109,876,463');
});

test('division stays exact when it can and formatted when it cannot', () => {
  assert.equal(findCalculator('100 / 4')?.result, '25');
  assert.equal(findCalculator('1 / 8')?.result, '0.125');
  assert.equal(findCalculator('1 / 3')?.result, '0.333333333333');
  assert.equal(findCalculator('1 / 3')?.exact, false);
});
