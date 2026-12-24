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

const sse = (events) => (
  events.map(([event, data]) => `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`).join('')
);

const answer = (text, { sources = [], eligibility, application, beforeYouApply, comparison } = {}) => ({
  contentType: 'text/event-stream',
  body: sse([
    ['status', { message: 'Searching' }],
    ['token', { text }],
    ['sources', { items: sources }],
    ['result', { eligibility, application, before_you_apply: beforeYouApply, comparison }],
    ['done', { persistence: 'saved' }],
  ]),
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
  [...document.querySelectorAll('button, input, textarea, select, summary, [role^="menuitem"]')]
    .filter((element) => element.checkVisibility())
    .filter((element) => !(
      element.getAttribute('aria-label')
      || element.getAttribute('aria-labelledby')
      || [...(element.labels || [])].map((label) => label.textContent).join('').trim()
      || (element.matches('button, summary, [role^="menuitem"]') && element.textContent.trim())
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

const openSources = (page) => button(page, en.sources).last().click();
const openMenu = (page) => button(page, en.menu).click();
const menuBox = (page, name) => page.getByRole('menuitemcheckbox', { name, exact: true });
const dialog = (page) => page.getByRole('alertdialog');

const chooseDelete = async (page) => {
  await openMenu(page);
  await page.getByRole('menuitem', { name: en.deleteChat, exact: true }).click();
  await dialog(page).waitFor();
};

const deleteChat = async (page) => {
  await chooseDelete(page);
  await dialog(page).getByRole('button', { name: en.deleteChat, exact: true }).click();
};

// A reply the check feeds one event at a time, which a mocked route cannot do.
const holdChat = (page) => page.evaluate(() => {
  const realFetch = window.fetch.bind(window);
  window.fetch = (url, options) => {
    if (!String(url).endsWith('/chat')) return realFetch(url, options);
    const stream = new ReadableStream({
      start(controller) {
        window.pushChat = (text) => controller.enqueue(new TextEncoder().encode(text));
        window.endChat = () => controller.close();
      },
    });
    return Promise.resolve(new Response(stream, { status: 200 }));
  };
});

const comparison = {
  schemes: [
    {
      scheme_id: 's1', scheme_name: 'Test Scheme', level: 'possible', reason: 'Some conditions match.',
      amount: null, warning: 'Cannot be combined with another pension.', before_you_apply: null,
      myscheme_url: 'https://www.myscheme.gov.in/schemes/test',
    },
    {
      scheme_id: 's2', scheme_name: 'ഗുണഭോക്താക്കൾക്കുള്ളവിദ്യാഭ്യാസസഹായധനപദ്ധതി', level: 'unknown',
      reason: null, amount: null, warning: null, before_you_apply: null, myscheme_url: null,
    },
  ],
};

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
    await openSources(page);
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
    await deleteChat(page);
    await page.waitForFunction(() => !document.querySelector('[data-message-role]'));
    await ready(page);
    assert.equal(mock.count('POST /sessions/anonymous') - before, 3);
    await send(page);
  });

  await check('a failed save-setting change is undone and typing still works', async (page, mock) => {
    mock.routes['DELETE /conversations/:id'] = () => json(500, {});
    await openMenu(page);
    const box = menuBox(page, en.saveChat);
    await box.click();
    await page.getByText(en.saveChangeFailed).waitFor();
    assert.equal(await box.isChecked(), false);
    assert.equal(mock.count('DELETE /conversations/:id'), 1);
    await page.keyboard.press('Escape');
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
    const messages =await page.locator('[data-message-role]').count();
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
    await deleteChat(page);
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
    await openSources(page);
    const block =page.getByText(en.cannotApplyIf, { exact: true }).locator('..');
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
    await openSources(page);
    assert.equal(await page.getByText(en.cannotApplyIf, { exact: true }).count(), 0);
    assert.equal(await page.getByText(quote, { exact: true }).isVisible(), false);
    await button(page, en.beforeYouApply).click();
    await page.getByText(quote, { exact: true }).waitFor();
    assert.equal(await page.getByText(en.notMentioned, { exact: true }).count(), 2);
    assert.ok(await page.evaluate(() => document.querySelector('main').scrollWidth <= document.querySelector('main').clientWidth + 1));
  });

  await check('one scheme has one Sources button, and a long card never scrolls the page', async (page, mock) => {
    const beforeYouApply = {
      scheme_id: 's1', scheme_name: 'Test Scheme', myscheme_url: null,
      cannot_apply: Array.from({ length: 30 }, (_, index) => ({ quote: `Condition ${index}.`, section: 'exclusions' })),
      cannot_combine: [], deadlines: [], documents: [], incomplete: [],
    };
    const sources = ['s1', 's2'].map((id) => ({
      scheme_id: id, scheme_name: `Scheme ${id}`, section: 'overview', excerpt: `Text of ${id}.`,
      source_url: null, source_status: 'unverified',
    }));
    mock.routes['POST /chat'] = () => answer('A long line.\n'.repeat(40), { beforeYouApply, sources });
    await send(page);
    assert.equal(await button(page, en.sources).count(), 1);
    await openSources(page);
    await page.getByText('Text of s2.', { exact: true }).waitFor();
    await button(page, en.beforeYouApply).click();
    await page.getByText('Condition 29.', { exact: true }).evaluate((element) => element.scrollIntoView({ block: 'start' }));
    assert.deepEqual(await page.evaluate(() => [
      window.scrollY, document.scrollingElement.scrollTop,
      document.scrollingElement.scrollHeight - window.innerHeight,
    ]), [0, 0, 0]);
  });

  await check('steps shimmer, are announced once each, and collapse into one line', async (page) => {
    await holdChat(page);
    await page.locator('textarea').fill('Tell me about a scheme');
    await button(page, en.send).click();
    await page.waitForFunction(() => window.pushChat);
    const push = (events) => page.evaluate((text) => window.pushChat(text), sse(events));
    await push([['status', { message: 'Searching' }], ['status', { message: 'Searching' }], ['status', { message: 'Checking' }]]);
    const lines = page.locator('[data-working] [data-slot="trace-line"]');
    await lines.nth(1).waitFor();
    assert.deepEqual(await lines.allInnerTexts(), ['Searching', 'Checking']);
    assert.equal(await lines.nth(0).getAttribute('data-status'), null);
    assert.equal(await lines.nth(1).getAttribute('data-status'), 'running');
    const animation = await lines.nth(1).locator('[data-slot="trace-title"]')
      .evaluate((element) => getComputedStyle(element).animationName);
    assert.match(animation, /shimmer/);
    assert.equal(await page.locator('p[role="status"].sr-only').textContent(), 'Checking');
    assert.equal(await page.locator('[role="log"] [data-working]').count(), 0);
    await button(page, en.cancel).waitFor();

    await push([['token', { text: 'Done.' }], ['done', {}]]);
    await page.evaluate(() => window.endChat());
    await ready(page);
    const summary = button(page, en.checkedSteps.replace('{count}', '2'));
    assert.equal(await summary.getAttribute('aria-expanded'), 'false');
    assert.equal(await page.getByText('Searching', { exact: true }).isVisible(), false);
    await summary.click();
    await page.getByText('Searching', { exact: true }).waitFor();
  });

  await check('a comparison lists two schemes, with the warning quoted', async (page, mock) => {
    mock.routes['POST /chat'] = () => answer('Two schemes fit. Where do you live?', { comparison });
    await page.setViewportSize({ width: 320, height: 800 });
    await send(page);
    const schemes = bots(page).locator('ul > li').filter({ has: page.locator('h3') });
    assert.equal(await schemes.count(), 2);
    assert.ok((await schemes.nth(0).innerText()).includes(`“${comparison.schemes[0].warning}”`));
    assert.ok((await schemes.nth(1).innerText()).includes(en.readConditions));
    assert.ok(!(await schemes.nth(1).innerText()).includes(en.levels.unknown));
    assert.equal(await page.locator('[data-warning]').count(), 1);
    assert.equal(await page.locator('[data-question]').innerText(), 'Where do you live?');
    const reply = await bots(page).innerText();
    assert.ok(reply.indexOf('Where do you live?') > reply.indexOf(comparison.schemes[1].scheme_name));
    assert.ok(await page.evaluate(() => document.querySelector('main').scrollWidth <= document.querySelector('main').clientWidth + 1));
  });

  await check('voice is off for a new visitor and a saved choice wins', async (page) => {
    await openMenu(page);
    assert.equal(await menuBox(page, en.readAloud).isChecked(), false);
    assert.equal(await menuBox(page, en.readAloud).locator('[data-state]').innerText(), en.off);
    await menuBox(page, en.readAloud).click();
    assert.equal(await menuBox(page, en.readAloud).locator('[data-state]').innerText(), en.on);
    await page.keyboard.press('Escape');
    await page.reload();
    await ready(page);
    await openMenu(page);
    assert.equal(await menuBox(page, en.readAloud).isChecked(), true);
  });

  await check('the delete dialog can be cancelled or confirmed', async (page, mock) => {
    await send(page);
    await chooseDelete(page);
    assert.ok((await dialog(page).innerText()).includes(en.deleteConfirm));
    await dialog(page).getByRole('button', { name: en.cancel, exact: true }).click();
    await dialog(page).waitFor({ state: 'hidden' });
    assert.equal(mock.count('DELETE /conversations/:id'), 0);
    assert.equal(await bots(page).count(), 1);
    await deleteChat(page);
    await page.waitForFunction(() => !document.querySelector('[data-message-role]'));
    assert.equal(mock.count('DELETE /conversations/:id'), 1);
  });

  await check('the menu works from the keyboard', async (page) => {
    await button(page, en.menu).focus();
    await page.keyboard.press('Enter');
    const readAloud = menuBox(page, en.readAloud);
    await readAloud.waitFor();
    await page.waitForFunction(() => document.activeElement?.getAttribute('role') === 'menuitemcheckbox');
    await page.keyboard.press('Enter');
    assert.equal(await readAloud.isChecked(), true);
    await page.keyboard.press('Escape');
    await readAloud.waitFor({ state: 'hidden' });
    await page.waitForFunction((name) => document.activeElement?.textContent === name, en.menu);
  });

  await check('no horizontal overflow and a visible send button in four languages', async (page, mock) => {
    mock.routes['POST /chat'] = () => answer('Answer.', { comparison, application });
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
    await openSources(page);
    assert.deepEqual(await unnamedControls(page), []);
    await openMenu(page);
    assert.deepEqual(await unnamedControls(page), []);
  });

  await check('Tab reaches the input, send, language and menu controls', async (page) => {
    // A disabled send button cannot take focus.
    await page.locator('textarea').fill('hello');
    const reached = new Set();
    for (let press = 0; press < 30; press += 1) {
      await page.keyboard.press('Tab');
      reached.add(await page.evaluate(() => (
        document.activeElement?.getAttribute('aria-label') || document.activeElement?.textContent
      )));
    }
    for (const label of [en.messageLabel, en.send, en.language, en.menu]) {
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
