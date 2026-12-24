export const retryDelay = (attempts, retryAfterSeconds) => (
  retryAfterSeconds > 0
    ? retryAfterSeconds * 1000
    : Math.min(500 * (2 ** (attempts - 1)), 5_000)
);

// Runs task until it succeeds, or until onError returns false.
export const retryUntilSuccess = (task, { onSuccess, onError }, timers = globalThis) => {
  let cancelled = false;
  let timer = null;
  let attempts = 0;
  let serverAskedToWait = false;

  const attempt = async () => {
    timer = null;
    let result;
    try {
      result = await task();
    } catch (error) {
      if (cancelled || onError(error) === false) return;
      attempts += 1;
      serverAskedToWait = error.retryAfter > 0;
      timer = timers.setTimeout(attempt, retryDelay(attempts, error.retryAfter));
      return;
    }
    if (!cancelled) onSuccess(result);
  };

  attempt();
  return {
    cancel: () => {
      cancelled = true;
      if (timer !== null) timers.clearTimeout(timer);
    },
    retryNow: () => {
      if (cancelled || timer === null || serverAskedToWait) return;
      timers.clearTimeout(timer);
      attempt();
    },
  };
};
