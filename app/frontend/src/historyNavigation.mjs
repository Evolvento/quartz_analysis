export function appendHistoryStep(history, currentIndex, nextResult, options = {}) {
  const { resetHistory = false, historyBase = null } = options;
  const kept = historyBase ?? (resetHistory ? [] : (currentIndex >= 0 ? history.slice(0, currentIndex + 1) : []));
  return [...kept, nextResult];
}

export function historyNavigationTarget(history, currentIndex, delta) {
  if (!Array.isArray(history) || !Number.isInteger(currentIndex) || !Number.isInteger(delta)) return null;
  const index = currentIndex + delta;
  if (index < 0 || index >= history.length) return null;
  return { index, result: history[index] };
}

export function historyStageKey(step, index) {
  return step?.step_id || ['step', index, step?.operation || 'mask'].join('-');
}
