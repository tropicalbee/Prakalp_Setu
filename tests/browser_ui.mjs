import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdir } from 'node:fs/promises';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { setTimeout as delay } from 'node:timers/promises';
import { translations } from '../frontend/src/i18n.js';

// Interface checks with every API call mocked in the browser, so no backend or model is needed.
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const frontendRoot = path.join(root, 'frontend');
const artifactDirectory = path.join(
  process.env.BROWSER_TEST_DIR || path.join(root, '.scratch', 'browser'),
  `browser-ui-${Date.now()}`,
);
const ui = 'http://localhost:5174';
// A name that cannot resolve: a call the mock misses can never reach a real service.
const api = 'http://mock.invalid';
const en = translations.English;
const conversationId = 'a'.repeat(40);

const session = (consent = 'session_only') => ({
  conversation_id: conversationId,
  access_token: 'test-token',
  expires_at: new Date(Date.now() + 3_600_000).toISOString(),
  storage_consent: consent,
  data_expires_at: new Date(Date.now() + 86_400_000).toISOString(),
});

const answer = (text, { sources = [], eligibility, application, beforeYouApply } = {}) => ({
  contentType: 'text/event-stream',
  body: [
    ['status', { message: 'Searching' }],
    ['token', { text }],
    ['sources', { items: sources }],
    ['result', { eligibility, application, before_you_apply: beforeYouApply }],
    ['done', { persistence: 'saved' }],
  ].map(([event, data]) => `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`).join(''),
});

const json = (status, body, headers = {}) => ({
  status, contentType: 'application/json', body: JSON.stringify(body), headers,
});

const defaultRoutes = () => ({
  'POST /sessions/anonymous': (body) => json(201, session(body?.storage_consent)),
  'POST /sessions/:id/resume': () => json(200, session()),
  'GET /conversations/:id': () => json(200, { turns: [] }),
  'DELETE /conversations/:id': () => ({ status: 204 }),
  'POST /chat': () => answer('This is a short answer.'),
  'POST /transcribe': () => json(200, { transcript: 'hello' }),
});

let browser;
let vite;
const consoleErrors = [];
const results = [];

const openApp = async ({ width = 1280, collectErrors = true } = {}) => {
  const context = await browser.newContext({
    viewport: { width, height: 800 }, permissions: ['microphone'],
  });
  const page = await context.newPage();
  page.setDefaultTimeout(8_000);
  const mock = { routes: defaultRoutes(), calls: [] };
  mock.count = (key) => mock.calls.filter((call) => call.key === key).length;
  await page.route(`${api}/**`, async (route) => {
    const request = route.request();
    const cors = {
      'Access-Control-Allow-Origin': ui,
      'Access-Control-Allow-Credentials': 'true',
      'Access-Control-Allow-Headers': 'Authorization, Content-Type',
      'Access-Control-Allow-Methods': 'GET, POST, DELETE, OPTIONS',
      'Access-Control-Expose-Headers': 'Retry-After',
    };
    if (request.method() === 'OPTIONS') return route.fulfill({ status: 204, headers: cors });
    const key = `${request.method()} ${new URL(request.url()).pathname.replace(conversationId, ':id')}`;
    let body = null;
    try { body = request.postDataJSON(); } catch { /* audio upload, not JSON */ }
    mock.calls.push({ key, body });
    const reply = mock.routes[key] ? await mock.routes[key](body) : json(404, { detail: 'Not mocked' });
    return route.fulfill({ ...reply, headers: { ...cors, ...reply.headers } });
  });
  // Keeps every microphone track, so a check can see whether it was stopped.
  await page.addInitScript(() => {
    // Headless Chromium still speaks through the computer's real speakers.
    SpeechSynthesis.prototype.speak = () => {};
    window.testTracks = [];
    const media = navigator.mediaDevices;
    const getUserMedia = media.getUserMedia.bind(media);
    media.getUserMedia = async (constraints) => {
      const stream = await getUserMedia(constraints);
      window.testTracks.push(...stream.getTracks());
      return stream;
    };
  });
  if (collectErrors) {
    page.on('console', (message) => {
      // Chromium logs every mocked failure status as a failed resource.
      if (message.type() === 'error' && !message.text().startsWith('Failed to load resource')) {
        consoleErrors.push(message.text());
      }
    });
    page.on('pageerror', (error) => consoleErrors.push(error.message));
  }
  page.on('dialog', (dialog) => dialog.accept());
  await page.goto(ui);
  await ready(page);
  return { context, page, mock };
};

const ready = (page) => page.waitForFunction(() => {
  const textarea = document.querySelector('textarea');
  return textarea && !textarea.readOnly && document.querySelector('[data-busy="false"]');
});

const bots = (page) => page.locator('[data-message-role="bot"]');
const button = (page, name) => page.getByRole('button', { name, exact: true });

const send = async (page, message = 'Tell me about a scheme', t = en) => {
  await ready(page);
  const before = await bots(page).count();
  await page.locator('textarea').fill(message);
  await button(page, t.send).click();
  await page.waitForFunction((count) => (
    document.querySelectorAll('[data-message-role="bot"]').length > count
    && document.querySelector('[data-busy="false"]')
  ), before);
};

const check = async (name, run, options) => {
  let app;
  try {
    app = await openApp(options);
    await run(app.page, app.mock);
    results.push(true);
    console.log(`PASS: ${name}`);
  } catch (error) {
    results.push(false);
    console.log(`FAIL: ${name}\n  ${error.message.split('\n').slice(0, 6).join('\n  ')}`);
  } finally {
    await app?.context.close();
  }
};

const unnamedControls = (page) => page.evaluate(() => (
  [...document.querySelectorAll('button, input, textarea, select, summary')]
    .filter((element) => element.checkVisibility())
    .filter((element) => !(
      element.getAttribute('aria-label')
      || element.getAttribute('aria-labelledby')
      || [...(element.labels || [])].map((label) => label.textContent).join('').trim()
      || (element.matches('button, summary') && element.textContent.trim())
      || element.getAttribute('title')
    ))
    .map((element) => element.outerHTML.slice(0, 120))
));

const recordingStopped = async (page, mock) => {
  await page.waitForFunction(() => (
    window.testTracks.length > 0 && window.testTracks.every((track) => track.readyState === 'ended')
  ));
  // Time for a stray upload from the recorder's stop event.
  await delay(500);
  assert.equal(mock.count('POST /transcribe'), 0, 'The discarded audio was uploaded.');
};

const eligibility = {
  scheme_id: 's1',
  scheme_name: 'Test Scheme',
  level: 'possible',
  disclaimer: 'Guidance only.',
  criteria: [{
    criterion_id: 'c1', fact_key: null, operator: 'exclusion', status: 'unknown',
    explanation: 'Exclusion', evidence: 'Income tax payers cannot apply.',
  }],
};

const application = {
  checklist: {
    scheme_id: 's1', scheme_name: 'Test Scheme', source_url: null, source_status: 'unverified',
    items: ['Keep your identity proof ready', 'Visit the office'].map((title, index) => ({
      item_id: `item-${index + 1}`, kind: 'step', title, status: 'pending', can_complete: true,
    })),
    completed_count: 0, total_completable: 2, submission_mode: 'guidance_only',
  },
  progress_updated: false, update_error: null, action_blocked: false, safety_boundary: 'Guidance only.',
};

const openDetails = (page) => page.getByText(en.view, { exact: true }).last().click();

const runChecks = async () => {
  await check('an official link is clickable and the sentence is complete', async (page, mock) => {
    const sentence = 'Apply at https://pmkisan.gov.in. Keep your bank details ready.';
    mock.routes['POST /chat'] = () => answer(sentence);
    await send(page);
    const link = bots(page).locator('a[href="https://pmkisan.gov.in"]');
    assert.equal(await link.count(), 1);
    assert.match(await link.getAttribute('rel'), /noopener/);
    assert.ok((await bots(page).innerText()).includes(sentence));
  });

  await check('the myScheme and reference links open safely', async (page, mock) => {
    const links = ['https://www.myscheme.gov.in/schemes/test', 'https://test.gov.in/apply'];
    mock.routes['POST /chat'] = () => answer('See the source.', { sources: [{
      scheme_id: 's1', scheme_name: 'Test Scheme', section: 'overview', excerpt: 'Text.',
      source_url: null, source_status: 'unverified', myscheme_url: links[0], reference_url: links[1],
    }] });
    await send(page);
    await openDetails(page);
    for (const href of links) {
      assert.match(await page.locator(`a[href="${href}"]`).getAttribute('rel'), /noopener/);
    }
    await page.getByText(en.noSourceLink).waitFor();
  });

  await check('a new session is retried after deleting a chat', async (page, mock) => {
    await send(page);
    const failures = [json(503, {}), json(429, {}, { 'Retry-After': '1' })];
    mock.routes['POST /sessions/anonymous'] = () => failures.shift() || json(201, session());
    const before = mock.count('POST /sessions/anonymous');
    await button(page, en.deleteChat).click();
    await page.waitForFunction(() => !document.querySelector('[data-message-role]'));
    await ready(page);
    assert.equal(mock.count('POST /sessions/anonymous') - before, 3);
    await send(page);
  });

  await check('a failed save-setting change is undone and typing still works', async (page, mock) => {
    mock.routes['DELETE /conversations/:id'] = () => json(500, {});
    await page.locator(`summary[aria-label="${en.privacy}"]`).click();
    const box = page.getByRole('checkbox');
    await box.click();
    await page.getByText(en.saveChangeFailed).waitFor();
    assert.equal(await box.isChecked(), false);
    assert.equal(mock.count('DELETE /conversations/:id'), 1);
    await send(page);
  });

  await check('a checklist tick is saved without a chat message and a conflict undoes it', async (page, mock) => {
    mock.routes['POST /chat'] = () => answer('Here is your checklist.', { application });
    mock.routes['POST /conversations/:id/checklist'] = () => {
      const saved = structuredClone(application);
      saved.checklist.items[0].status = 'completed';
      saved.checklist.completed_count = 1;
      return json(200, { application: saved });
    };
    await send(page);
    await openDetails(page);
    const messages = await page.locator('[data-message-role]').count();
    const items = page.locator('ol li');
    await items.nth(0).getByRole('button', { name: en.markComplete }).click();
    await items.nth(0).getByRole('button', { name: en.reopen }).waitFor();
    const call = mock.calls.find((item) => item.key === 'POST /conversations/:id/checklist');
    assert.equal(call.body.item_id, 'item-1');
    assert.equal(call.body.completed, true);

    mock.routes['POST /conversations/:id/checklist'] = () => json(409, {});
    const refused = page.waitForResponse((response) => response.status() === 409);
    await items.nth(1).getByRole('button', { name: en.markComplete }).click();
    await refused;
    await page.getByText(en.busy).waitFor();
    await items.nth(1).getByRole('button', { name: en.markComplete }).waitFor();
    assert.equal(await page.locator('[data-message-role]').count(), messages);
    assert.equal(mock.count('POST /chat'), 1);
  });

  await check('Marathi typed in English mode is sent as mr-IN', async (page, mock) => {
    await send(page, 'मी शेतकरी आहे, मला कोणत्या योजना मिळतील?');
    assert.equal(mock.calls.find((call) => call.key === 'POST /chat').body.locale, 'mr-IN');
  });

  await check('deleting while recording stops the microphone', async (page, mock) => {
    await send(page);
    await button(page, en.startRecording).click();
    await button(page, en.stopRecording).waitFor();
    assert.deepEqual(await unnamedControls(page), []);
    await button(page, en.deleteChat).click();
    await recordingStopped(page, mock);
  });

  await check('discarding a recording sends nothing', async (page, mock) => {
    await button(page, en.startRecording).click();
    await button(page, en.discardRecording).click();
    await recordingStopped(page, mock);
    assert.equal(mock.count('POST /chat'), 0);
    assert.equal(await page.locator('textarea').inputValue(), '');
  });

  await check('exclusions are listed under their heading', async (page, mock) => {
    mock.routes['POST /chat'] = () => answer('You may be eligible.', { eligibility });
    await send(page);
    await openDetails(page);
    const block = page.getByText(en.cannotApplyIf, { exact: true }).locator('..');
    await block.getByRole('listitem').filter({ hasText: 'Income tax payers cannot apply.' }).waitFor();
  });

  await check('the before-you-apply card replaces the exclusion list and fits 320px', async (page, mock) => {
    const quote = 'Income tax payers cannot apply.';
    const beforeYouApply = {
      scheme_id: 's1', scheme_name: 'Test Scheme', myscheme_url: 'https://www.myscheme.gov.in/schemes/test',
      cannot_apply: [{ quote, section: 'exclusions' }], cannot_combine: [], deadlines: [],
      documents: ['Identity proof'], incomplete: [],
    };
    mock.routes['POST /chat'] = () => answer('You may be eligible.', { eligibility, beforeYouApply });
    await page.setViewportSize({ width: 320, height: 800 });
    await send(page);
    await openDetails(page);
    assert.equal(await page.getByText(en.cannotApplyIf, { exact: true }).count(), 0);
    assert.equal(await page.getByText(quote, { exact: true }).isVisible(), false);
    await page.locator('summary').filter({ hasText: en.beforeYouApply }).click();
    await page.getByText(quote, { exact: true }).waitFor();
    assert.equal(await page.getByText(en.notMentioned, { exact: true }).count(), 2);
    assert.ok(await page.evaluate(() => document.querySelector('main').scrollWidth <= document.querySelector('main').clientWidth + 1));
  });

  await check('no horizontal overflow and a visible send button in four languages', async (page) => {
    await send(page);
    for (const [locale, language] of [['en-IN', 'English'], ['hi-IN', 'Hindi'], ['ta-IN', 'Tamil'], ['ml-IN', 'Malayalam']]) {
      await page.locator('select').selectOption(locale);
      for (const width of [320, 360, 768, 1280]) {
        await page.setViewportSize({ width, height: 800 });
        // The page root clips overflow, so controls are measured one by one as well.
        const outside = await page.evaluate(() => {
          const wide = [document.documentElement, document.querySelector('main')]
            .filter((element) => element.scrollWidth > element.clientWidth + 1)
            .map((element) => `${element.tagName} scrolls sideways`);
          const clipped = [...document.querySelectorAll('button, textarea, select, summary')]
            .filter((element) => element.checkVisibility())
            .filter((element) => {
              const box = element.getBoundingClientRect();
              return box.left < -0.5 || box.right > window.innerWidth + 0.5;
            })
            .map((element) => element.getAttribute('aria-label') || element.textContent.slice(0, 40));
          return [...wide, ...clipped];
        });
        assert.deepEqual(outside, [], `${language} at ${width}px`);
        const box = await button(page, translations[language].send).boundingBox();
        assert.ok(box && box.width > 0 && box.y + box.height <= 800, `send button hidden: ${language} ${width}px`);
        if (width === 360 || width === 1280) {
          await page.screenshot({ path: path.join(artifactDirectory, `${locale}-${width}.png`) });
        }
      }
    }
  });

  await check('Enter during text composition does not send', async (page, mock) => {
    const textarea = page.locator('textarea');
    await textarea.fill('नमस्ते');
    await textarea.dispatchEvent('keydown', { key: 'Enter', isComposing: true, keyCode: 229, bubbles: true });
    await delay(500);
    assert.equal(mock.count('POST /chat'), 0);
    assert.equal(await textarea.inputValue(), 'नमस्ते');
    await textarea.press('Enter');
    await bots(page).waitFor();
    assert.equal(mock.count('POST /chat'), 1);
  });

  await check('a malformed result never leaves a blank page', async (page, mock) => {
    mock.routes['POST /chat'] = () => answer('Broken result.', { sources: [null] });
    await page.locator('textarea').fill('Tell me about a scheme');
    await button(page, en.send).click();
    await page.getByText(en.crashed).or(page.getByText('Broken result.')).first().waitFor();
    await delay(500);
    assert.ok((await page.locator('body').innerText()).trim().length > 0);
  }, { collectErrors: false });

  await check('every button and input has an accessible name', async (page, mock) => {
    assert.deepEqual(await unnamedControls(page), []);
    mock.routes['POST /chat'] = () => answer('Answer.', { eligibility, application });
    await send(page);
    await openDetails(page);
    await page.locator(`summary[aria-label="${en.privacy}"]`).click();
    assert.deepEqual(await unnamedControls(page), []);
  });

  await check('Tab reaches the input, send, language and privacy controls', async (page) => {
    // A disabled send button cannot take focus.
    await page.locator('textarea').fill('hello');
    const reached = new Set();
    for (let press = 0; press < 30; press += 1) {
      await page.keyboard.press('Tab');
      reached.add(await page.evaluate(() => document.activeElement?.getAttribute('aria-label')));
    }
    for (const label of [en.messageLabel, en.send, en.language, en.privacy]) {
      assert.ok(reached.has(label), `Tab never reached: ${label}`);
    }
  });

  results.push(consoleErrors.length === 0);
  console.log(consoleErrors.length === 0
    ? 'PASS: no console errors'
    : `FAIL: console errors\n  ${consoleErrors.slice(0, 5).join('\n  ')}`);
};

const responds = async (url) => {
  try {
    return (await fetch(url, { signal: AbortSignal.timeout(1000) })).ok;
  } catch { return false; }
};

try {
  assert.equal(await responds(ui), false, 'Port 5174 is in use; stop the existing server first.');
  await mkdir(artifactDirectory, { recursive: true });
  vite = spawn(process.execPath, [
    path.join(frontendRoot, 'node_modules', 'vite', 'bin', 'vite.js'),
    '--host', 'localhost', '--port', '5174', '--strictPort',
  ], { cwd: frontendRoot, windowsHide: true, stdio: 'ignore', env: { ...process.env, VITE_API_BASE_URL: api } });
  const deadline = Date.now() + 60_000;
  while (!(await responds(ui))) {
    assert.ok(vite.exitCode === null && Date.now() < deadline, 'Vite did not start.');
    await delay(250);
  }
  const { chromium } = createRequire(path.join(frontendRoot, 'package.json'))('playwright');
  browser = await chromium.launch({
    headless: true,
    args: ['--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream'],
  });
  await runChecks();
  const passed = results.filter(Boolean).length;
  console.log(`${passed}/${results.length} checks passed. Screenshots: ${artifactDirectory}`);
  if (passed !== results.length) process.exitCode = 1;
} catch (error) {
  console.error(error.message);
  process.exitCode = 1;
} finally {
  await browser?.close();
  if (vite && vite.exitCode === null) vite.kill();
}
