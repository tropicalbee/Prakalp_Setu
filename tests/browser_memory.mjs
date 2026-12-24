import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdir } from 'node:fs/promises';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { setTimeout as delay } from 'node:timers/promises';
import { translations } from '../frontend/src/i18n.js';

// Playwright uses an isolated profile and database for each run. The model is a local fake
// and the other providers get unusable settings, so nothing real is contacted.
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const artifactDirectory = path.join(
  process.env.BROWSER_TEST_DIR || path.join(root, '.scratch', 'browser'),
  `browser-memory-${Date.now()}`,
);
const api = 'http://localhost:8000';
const ui = 'http://localhost:5173';
const fakeGroq = 'http://127.0.0.1:8787';
const python = path.join(root, '.venv', 'Scripts', 'python.exe');
const ownedProcesses = [];
let backend;
let browserContext;
let page;

const start = (binary, args, cwd = root, environment = {}) => {
  const process = spawn(binary, args, {
    cwd, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'],
    env: { ...globalThis.process.env, ...environment },
  });
  process.startError = null;
  process.recentLogs = '';
  process.on('error', (error) => { process.startError = error.message; });
  for (const stream of [process.stdout, process.stderr]) {
    stream.on('data', (data) => {
      process.recentLogs = `${process.recentLogs}${data}`.slice(-12_000);
    });
  }
  ownedProcesses.push(process);
  return process;
};

const waitFor = async (predicate, label, timeout = 60_000) => {
  const deadline = Date.now() + timeout;
  while (Date.now() < deadline) {
    if (await predicate()) return;
    await delay(250);
  }
  throw new Error(`Timed out: ${label}`);
};

const responds = async (url) => {
  try {
    return (await fetch(url, { signal: AbortSignal.timeout(1000) })).ok;
  } catch { return false; }
};

const waitForService = async (process, url) => waitFor(async () => {
  if (process.startError || process.exitCode !== null || process.signalCode !== null) {
    // Only print error classifications, never credentials or environment values.
    const errors = process.recentLogs.split('\n').filter((line) => /^(RuntimeError|OSError|ImportError|ModuleNotFoundError):/.test(line));
    throw new Error(`Application startup failed: ${process.startError || errors.join(' ') || `exit ${process.exitCode}`}`);
  }
  return responds(url);
}, `service ${new URL(url).port}`, 120_000);

const startBackend = async () => {
  backend = start(python, [
    '-m', 'uvicorn', 'main:app', '--host', '127.0.0.1', '--port', '8000',
  ], root, {
    HF_HUB_OFFLINE: '1', TRANSFORMERS_OFFLINE: '1',
    CONVERSATION_DB_PATH: path.join(artifactDirectory, 'conversations.sqlite3'),
    // The app's .env never overrides variables that are already set.
    GROQ_API_KEY: 'offline-test', GROQ_API_BASE: fakeGroq, GROQ_BASE_URL: fakeGroq,
    SARVAM_API_KEY: 'offline-test',
    MODEL_PROVIDERS: 'groq', NVIDIA_API_KEY: '', GEMINI_API_KEY: '', GOOGLE_API_KEY: '',
    LANGSMITH_TRACING: 'false', LANGCHAIN_TRACING_V2: 'false',
    NO_PROXY: '127.0.0.1,localhost',
  });
  await waitForService(backend, `${api}/openapi.json`);
};

const ready = (turns) => page.waitForFunction((expected) => (
  document.querySelector('textarea') && !document.querySelector('textarea').readOnly
  && document.querySelector('[data-busy="false"]')
  && document.querySelectorAll('[data-message-role="user"]').length === expected
), turns, { timeout: 100_000 });

const lastReply = () => page.locator('[data-message-role="bot"]').last().innerText();

const send = async (message, turnCount) => {
  await ready(turnCount - 1);
  await page.locator('textarea').fill(message);
  await page.getByRole('button', { name: 'Send message', exact: true }).click();
  await ready(turnCount);
  await page.waitForFunction((expected) => (
    document.querySelectorAll('[data-message-role="bot"]').length === expected
  ), turnCount);
  return lastReply();
};

const reference = () => page.evaluate(() => JSON.parse(sessionStorage.getItem('prakalp-setu.session.v1')).conversationId);

// The fake model drives the real agent: one search, then two schemes read and checked.
const verifyAgentTurn = async (turn) => {
  const en = translations.English;
  await send('compare the two scholarships', turn);
  const reply = () => page.locator('[data-message-role="bot"]').last();
  const schemes = () => reply().locator('ul > li').filter({ has: page.locator('h3') });
  const summary = reply().getByRole('button', { name: new RegExp(en.checkedSteps.replace('{count}', '\\d+')) });
  assert.ok(Number((await summary.innerText()).match(/\d+/)[0]) >= 5, 'The agent showed too few steps.');
  assert.equal(await schemes().count(), 2);
  const names = await schemes().locator('h3').allInnerTexts();
  await schemes().getByRole('button', { name: en.beforeYouApply, exact: true }).first().click();
  await reply().getByText(en.recordQuotes, { exact: true }).waitFor();
  await page.reload();
  await ready(turn);
  assert.deepEqual(await schemes().locator('h3').allInnerTexts(), names);
  console.log('PASS: the agent shows its steps and two schemes, and they survive a refresh');
};

const verifyApiMemory = async () => {
  const create = await fetch(`${api}/sessions/anonymous`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}',
  });
  assert.equal(create.status, 201);
  const cookieHeader = create.headers.get('set-cookie');
  assert.match(cookieHeader, /HttpOnly/i);
  const cookie = cookieHeader.split(';')[0];
  let session = await create.json();
  const originalId = session.conversation_id;
  const sendApi = async (message, requestId = crypto.randomUUID()) => {
    const response = await fetch(`${api}/chat`, {
      method: 'POST', headers: {
        'Content-Type': 'application/json', Authorization: `Bearer ${session.access_token}`,
      },
      body: JSON.stringify({ message, conversation_id: originalId, request_id: requestId, locale: 'en-IN' }),
    });
    assert.equal(response.status, 200);
    const events = (await response.text()).split(/\r?\n\r?\n/);
    assert.equal(events.some((block) => block.startsWith('event: error')), false);
    const token = events.find((block) => block.startsWith('event: token'));
    assert.ok(token);
    return JSON.parse(token.split(/\r?\n/).find((line) => line.startsWith('data:')).slice(5)).text;
  };
  const resume = async (resumeCookie = cookie, origin = ui) => fetch(`${api}/sessions/${originalId}/resume`, {
    method: 'POST', headers: { Cookie: resumeCookie, Origin: origin },
  });
  const history = async () => {
    const response = await fetch(`${api}/conversations/${originalId}`, {
      headers: { Authorization: `Bearer ${session.access_token}` },
    });
    assert.equal(response.status, 200);
    assert.equal(response.headers.get('cache-control'), 'no-store');
    return response.json();
  };
  assert.match(await sendApi('Which schemes am I eligible for?'), /state or union territory/i);
  assert.match(await sendApi('West Bengal'), /what kind of help/i);
  session = await (await resume()).json();
  assert.equal(session.conversation_id, originalId);
  assert.equal((await history()).turns.length, 2);
  assert.match(await sendApi('education'), /your age/i);
  assert.equal((await fetch(`${api}/conversations/${originalId}`)).status, 401);
  assert.equal((await resume(`${cookie}tampered`)).status, 401);
  assert.equal((await resume(cookie, 'https://unapproved.invalid')).status, 403);
  console.log('PASS: live API resumes the same conversation, returns history, and rejects unauthorized recovery');

  backend.kill();
  await waitFor(() => backend.exitCode !== null || backend.signalCode !== null, 'owned backend stopped');
  await startBackend();
  const renewed = await resume();
  assert.equal(renewed.status, 200);
  session = await renewed.json();
  assert.equal(session.conversation_id, originalId);
  const restored = await history();
  assert.equal(restored.turns.length, 3);
  assert.match(restored.turns.at(-1).assistant_message, /your age/i);
  const retryId = crypto.randomUUID();
  assert.match(await sendApi('yes', retryId), /your age/i);
  assert.match(await sendApi('yes', retryId), /your age/i);
  assert.equal((await history()).turns.length, 4);
  console.log('PASS: live API restores the pending question after backend restart; request replay creates no duplicate turn');
};

try {
  assert.equal(await responds(`${api}/openapi.json`), false, 'Port 8000 is in use; stop the existing test server first.');
  assert.equal(await responds(ui), false, 'Port 5173 is in use; stop the existing test server first.');
  assert.equal(await responds(fakeGroq), false, 'Port 8787 is in use; stop the existing fake model first.');
  await mkdir(artifactDirectory, { recursive: true });
  await waitForService(start(python, [path.join(root, 'tests', 'fake_groq.py'), 'normal', '--port', '8787']), fakeGroq);
  await startBackend();
  console.log('PASS: backend started with the real configured index and a local fake model');
  if (process.argv.includes('--api-only')) {
    await verifyApiMemory();
  } else {
  const frontend = start(process.execPath, [
    path.join(root, 'frontend', 'node_modules', 'vite', 'bin', 'vite.js'),
    '--host', 'localhost', '--port', '5173', '--strictPort',
  ], path.join(root, 'frontend'), { VITE_API_BASE_URL: api });
  await waitForService(frontend, ui);
  const { chromium } = createRequire(path.join(root, 'frontend', 'package.json'))('playwright');
  browserContext = await chromium.launchPersistentContext(path.join(artifactDirectory, 'profile'), {
    headless: true, viewport: { width: 1280, height: 900 },
  });
  page = await browserContext.newPage();
  // Headless Chromium still speaks through the computer's real speakers.
  await page.addInitScript(() => { SpeechSynthesis.prototype.speak = () => {}; });
  const pageErrors = [];
  page.on('pageerror', (error) => pageErrors.push(error.message));
  await page.goto(ui);
  console.log('PASS: Playwright opened the local application');
  await ready(0);
  // Replies are read aloud only when a visitor turns that on.
  await page.getByRole('button', { name: 'Menu', exact: true }).click();
  assert.equal(await page.getByRole('menuitemcheckbox', { name: 'Read replies aloud', exact: true }).isChecked(), false);
  await page.keyboard.press('Escape');

  assert.match(await send('Which schemes am I eligible for?', 1), /state or union territory/i);
  assert.match(await send('West Bengal', 2), /what kind of help/i);
  const originalReference = await reference();
  await page.reload();
  await ready(2);
  assert.equal(await reference(), originalReference);
  assert.match(await send('education', 3), /your age/i);
  console.log('PASS: refresh restores the same conversation, history, and pending profile question');

  backend.kill();
  await waitFor(() => backend.exitCode !== null || backend.signalCode !== null, 'owned backend stopped');
  await startBackend();
  await page.reload();
  await ready(3);
  assert.equal(await reference(), originalReference);
  const answer = await send('21', 4);
  assert.doesNotMatch(answer, /which state|what kind of help|what is your age|only with government welfare|could not complete|could not reach|the request failed/i);
  console.log('PASS: backend restart restores agent state and accepts the pending age answer');

  await verifyAgentTurn(5);

  const resumeCookie = (await browserContext.cookies(`${api}/sessions/${originalReference}/resume`))
    .find((cookie) => cookie.name === 'prakalp_resume');
  assert.ok(resumeCookie?.httpOnly);
  assert.equal(await page.evaluate(() => (
    Object.hasOwn(JSON.parse(sessionStorage.getItem('prakalp-setu.session.v1')), 'accessToken')
  )), false);
  assert.equal(pageErrors.length, 0, 'The page reported uncaught JavaScript errors.');
  console.log('PASS: credentials are absent from JavaScript-visible cookies and browser storage');
  const screenshotPath = path.join(artifactDirectory, 'memory-verified.png');
  await page.screenshot({ path: screenshotPath, fullPage: true });
  console.log(`Screenshot: ${screenshotPath}`);
  }
} catch (error) {
  console.error(error.message);
  if (backend) {
    const status = backend.recentLogs.split('\n').filter((line) => /INFO:|error_type=|^\w*Error:|Loading weights/.test(line));
    if (status.length) console.error(status.slice(-8).join('\n'));
  }
  process.exitCode = 1;
} finally {
  await browserContext?.close();
  for (const owned of ownedProcesses) {
    if (owned.exitCode === null && owned.signalCode === null) owned.kill();
  }
}
