// Capture the real authenticated MLflow interface using installed Edge.
// Install: npm install --prefix output/browser-tools playwright
// Credentials must arrive through process environment, never command arguments.
const fs = require('node:fs');
const path = require('node:path');
const { chromium } = require('../output/browser-tools/node_modules/playwright');

async function main() {
  const uri = process.env.MLFLOW_TRACKING_URI?.replace(/\/$/, '');
  const username = process.env.MLFLOW_TRACKING_USERNAME;
  const password = process.env.MLFLOW_TRACKING_PASSWORD;
  const experiment = process.env.MLFLOW_EXPERIMENT_ID || '2';
  const trace = process.env.CAPTURE_TRACE_ID;
  if (!uri?.startsWith('https://') || !username || !password || !trace) {
    throw new Error('Configure MLflow HTTPS credentials and CAPTURE_TRACE_ID');
  }
  const output = path.resolve('output/shared-mlflow-postdeployment/screenshots');
  fs.mkdirSync(output, { recursive: true });
  const browser = await chromium.launch({ channel: 'msedge', headless: true });
  try {
    const context = await browser.newContext({
      viewport: { width: 1600, height: 1050 },
      httpCredentials: { origin: uri, username, password },
    });
    const page = await context.newPage();
    await page.goto(`${uri}/#/experiments/${experiment}/traces`, {
      waitUntil: 'domcontentloaded', timeout: 60000,
    });
    await page.getByText('legal-aid-rag-shared', { exact: true }).first().waitFor({ timeout: 30000 });
    await page.waitForTimeout(5000);
    const onboarding = page.getByRole('button', { name: 'Got it', exact: true });
    if (await onboarding.isVisible()) await onboarding.click();
    await page.screenshot({ path: path.join(output, '01-shared-traces.png'), fullPage: true });
    fs.writeFileSync(path.join(output, '01-shared-traces.txt'), await page.locator('body').innerText());
    const search = page.getByPlaceholder('Search traces by id, input, or output');
    await search.fill(trace);
    await search.press('Enter');
    await page.waitForTimeout(3000);
    await page.getByText(/What share does a daughter receive in Islamic inheritance/).first().click();
    await page.getByText('legal_aid_rag_query', { exact: true }).first().waitFor({ timeout: 15000 });
    await page.waitForTimeout(2000);
    await page.screenshot({ path: path.join(output, '02-aadesh-live-trace.png'), fullPage: true });
    fs.writeFileSync(path.join(output, '02-aadesh-live-trace.txt'), await page.locator('body').innerText());
    await page.getByRole('button', { name: /^Assess/ }).click();
    await page.getByText('relevance_to_query', { exact: true }).last().waitFor({ timeout: 15000 });
    await page.waitForTimeout(1000);
    await page.screenshot({ path: path.join(output, '03-automatic-assessments.png'), fullPage: true });
    fs.writeFileSync(path.join(output, '03-automatic-assessments.txt'), await page.locator('body').innerText());
    console.log(JSON.stringify({ directory: output, trace_id: trace, url: page.url() }, null, 2));
  } finally {
    await browser.close();
  }
}

main().catch(error => {
  console.error(`Screenshot capture failed: ${error.message}`);
  process.exitCode = 1;
});
