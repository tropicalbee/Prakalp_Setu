const emptyResult = () => ({
  text: '', sources: [], eligibility: null, application: null, beforeYouApply: null, comparison: null, redacted: false, error: null,
});

const mergeEvent = (current, eventName, payload) => {
  if (eventName === 'token' && typeof payload.text === 'string') {
    return { ...current, text: current.text + payload.text };
  }
  if (eventName === 'sources' && Array.isArray(payload.items)) {
    return { ...current, sources: payload.items };
  }
  if (eventName === 'result') {
    return {
      ...current,
      eligibility: payload.eligibility ?? current.eligibility,
      application: payload.application ?? current.application,
      beforeYouApply: payload.before_you_apply ?? current.beforeYouApply,
      comparison: payload.comparison ?? current.comparison,
      redacted: Array.isArray(payload.redacted_categories) && payload.redacted_categories.length > 0,
    };
  }
  if (eventName === 'error') return { ...current, error: payload };
  return current;
};

export const consumeSseStream = async (response, onEvent) => {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let streamResult = emptyResult();

  const processBlock = (block) => {
    let eventName = '';
    const dataLines = [];
    block.split(/\r?\n/).forEach((line) => {
      if (line.startsWith('event:')) eventName = line.slice(6).trim();
      if (line.startsWith('data:')) dataLines.push(line.slice(5).trimStart());
    });
    if (!eventName || dataLines.length === 0) return;

    let payload;
    try {
      payload = JSON.parse(dataLines.join('\n'));
    } catch {
      return;
    }
    streamResult = mergeEvent(streamResult, eventName, payload);
    onEvent(eventName, payload, streamResult);
  };

  while (true) {
    const { value, done } = await reader.read();
    buffer += decoder.decode(value || new Uint8Array(), { stream: !done });

    let boundary = buffer.match(/\r?\n\r?\n/);
    while (boundary && boundary.index !== undefined) {
      processBlock(buffer.slice(0, boundary.index));
      buffer = buffer.slice(boundary.index + boundary[0].length);
      boundary = buffer.match(/\r?\n\r?\n/);
    }
    if (done) break;
  }
  if (buffer.trim()) processBlock(buffer);
  return streamResult;
};
