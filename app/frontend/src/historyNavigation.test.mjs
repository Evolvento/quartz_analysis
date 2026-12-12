import test from 'node:test';
import assert from 'node:assert/strict';

import { appendHistoryStep, historyNavigationTarget, historyStageKey } from './historyNavigation.mjs';

const history = [
  { step_id: 'ecpn', operation: 'ecpn' },
  { step_id: 'prepared', operation: 'one_click' },
  { step_id: 'calculated', operation: 'calculate' },
];

test('back and forward select the adjacent saved step', () => {
  assert.deepEqual(historyNavigationTarget(history, 2, -1), { index: 1, result: history[1] });
  assert.deepEqual(historyNavigationTarget(history, 1, 1), { index: 2, result: history[2] });
});

test('navigation stops at both history boundaries', () => {
  assert.equal(historyNavigationTarget(history, 0, -1), null);
  assert.equal(historyNavigationTarget(history, history.length - 1, 1), null);
});

test('a new operation after going back creates a branch and drops forward steps', () => {
  const manual = { step_id: 'manual', operation: 'manual_edit' };
  assert.deepEqual(appendHistoryStep(history, 1, manual), [history[0], history[1], manual]);
});

test('manual edit can branch from an explicitly selected mask history', () => {
  const manual = { step_id: 'manual-from-first', operation: 'manual_edit' };
  assert.deepEqual(
    appendHistoryStep(history, 2, manual, { historyBase: history.slice(0, 1) }),
    [history[0], manual],
  );
});

test('stage key is stable for saved and legacy steps', () => {
  assert.equal(historyStageKey(history[1], 1), 'prepared');
  assert.equal(historyStageKey({ operation: 'manual_edit' }, 3), 'step-3-manual_edit');
});
