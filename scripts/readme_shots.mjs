// Takes the README pictures from the running app. Start the API and the UI first, then:
//   node scripts/readme_shots.mjs
import { existsSync } from 'node:fs';
import { mkdir, writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { setTimeout as delay } from 'node:timers/promises';
import { translations } from '../frontend/src/i18n.js';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const output = path.join(root, '.github', 'images');
const ui = 'http://localhost:5173';
const api = 'http://localhost:8000';
const { chromium } = createRequire(path.join(root, 'frontend', 'package.json'))('playwright');

for (const url of [`${api}/openapi.json`, ui]) {
  const up = await fetch(url, { signal: AbortSignal.timeout(3000) }).then((r) => r.ok, () => false);
  if (!up) {
    console.error(`Nothing is answering at ${url}. Start the API on port 8000 and the UI on port 5173 first.`);
    process.exit(1);
  }
}

const ready = (page) => page.waitForFunction(() => {
  const textarea = document.querySelector('textarea');
  return textarea && !textarea.readOnly && document.querySelector('[data-busy="false"]');
}, undefined, { timeout: 120_000 });

const open = async (browser, options) => {
  const context = await browser.newContext({ deviceScaleFactor: 2, colorScheme: 'light', ...options });
  const page = await context.newPage();
  // Headless Chromium still speaks through the computer's real speakers.
  await page.addInitScript(() => { SpeechSynthesis.prototype.speak = () => {}; });
  await page.goto(ui);
  await ready(page);
  return page;
};

const ask = async (page, question) => {
  await page.locator('textarea').fill(question);
  await page.getByRole('button', { name: translations.English.send, exact: true }).click();
};

const answered = async (page, t) => {
  await page.locator('[data-message-role="bot"]').last().waitFor({ timeout: 120_000 });
  await ready(page);
  if (await page.getByRole('button', { name: t.retry, exact: true }).count()) {
    throw new Error('The app returned an error reply, so no picture was saved.');
  }
  // Time for the smooth scroll to finish.
  await delay(1500);
};

// Written only after every picture succeeded, so a failed run keeps the old ones.
const shots = new Map();
const shoot = async (page, name) => shots.set(`${name}.png`, await page.screenshot());

const browser = await chromium.launch();
try {
  const desktop = await open(browser, { viewport: { width: 1280, height: 800 } });
  await shoot(desktop, 'home');
  await ask(desktop, 'I am a farmer in West Bengal. Which pays more in a year, PM Kisan or Krishak Bandhu?');
  // Three steps show the agent at work, not only the opening status.
  await desktop.locator('[data-working] [data-slot="trace-line"]').nth(2).waitFor({ timeout: 60_000 });
  await shoot(desktop, 'thinking');
  await answered(desktop, translations.English);
  // Back to the top, so the question and the start of the answer are both in view.
  await desktop.locator('main').evaluate((element) => { element.scrollTop = 0; });
  await delay(500);
  await shoot(desktop, 'answer');
  const toggle = desktop.getByRole('button', { name: translations.English.beforeYouApply, exact: true }).first();
  await toggle.click();
  await toggle.evaluate((element) => element.closest('li').scrollIntoView({ block: 'start' }));
  await delay(500);
  await shoot(desktop, 'before-you-apply');

  const phone = await open(browser, { viewport: { width: 390, height: 844 }, isMobile: true, hasTouch: true });
  await ask(phone, 'पीएम किसान में कितना पैसा मिलता है?');
  await answered(phone, translations.Hindi);
  await shoot(phone, 'phone-hindi');

  await mkdir(output, { recursive: true });
  for (const [name, image] of shots) {
    const file = path.join(output, name);
    console.log(`${existsSync(file) ? 'Replaced' : 'Created'} ${path.relative(root, file)}`);
    await writeFile(file, image);
  }
} finally {
  await browser.close();
}
