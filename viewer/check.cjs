// Optional end-to-end QA. Point NODE_PATH to playwright-core and install Chrome.
const {chromium} = require("playwright-core");
const assert = require("node:assert/strict");
const {pathToFileURL} = require("node:url");
const {resolve} = require("node:path");
const {mkdirSync,writeFileSync} = require("node:fs");
const url = pathToFileURL(resolve(process.argv[2] || "output/visualizations/Fiber-JEPA-unified.html"));
const out = process.argv[3] || "artifacts/browser";
mkdirSync(out, {recursive:true});
(async () => {
  const browser = await chromium.launch({channel:"chrome", headless:true});
  try {
    const page = await browser.newPage();
    const problems = [];
    page.on("pageerror", e => problems.push(e.message));
    page.on("request", r => {if (!r.url().startsWith("file:")) problems.push(r.url());});
    await page.goto(url.href);
    for (const width of [1390, 1000, 820, 680, 390, 320]) {
      await page.setViewportSize({width,height:width>800?900:844});
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
      await page.evaluate(() => new Promise(ok => requestAnimationFrame(() => requestAnimationFrame(ok))));
      await page.screenshot({path:resolve(out,"replay-"+width+".png"),fullPage:true});
    }
    const verification = await page.evaluate(async () => {
      const entries = {};
      for (const [key, m] of Object.entries(methods)) {
        for (const fit of m.fits) {
          const frame = decode(fit);
          const rows = Int32Array.from(m.ids.flatMap((id,j) => frame(j).flatMap(f =>
            [f[0]*scale[0], f[1]*scale[1], f[2]*scale[2], f[3]*scale[3], f[4]*scale[4], +f[5]])));
          const hash = await crypto.subtle.digest("SHA-256",rows.buffer);
          entries[key+"/"+fit.seed] = Array.from(new Uint8Array(hash),x=>x.toString(16).padStart(2,"0")).join("");
        }
      }
      return entries;
    });
    writeFileSync(resolve(out,"frames.json"),JSON.stringify(verification));
    const read = () => page.evaluate(() => ({current, n:selection.length, time, end:end(), playing,
      outcomes:boards.map(b=>b.first), label:get("play").textContent}));
    const first = await read();
    assert(first.outcomes[0]>0 && first.outcomes[1]===0);
    await page.click("#next");
    assert.notEqual((await read()).current,first.current);
    await page.click("#prev");
    assert.equal((await read()).current,first.current);
    await page.selectOption("#filter","b");
    let b = await read();
    assert(b.outcomes[0]===0 && b.outcomes[1]>0);
    await page.click("#play");
    await page.waitForFunction(() => time>1);
    await page.click("#play");
    assert.equal((await read()).playing, false);
    await page.selectOption("#run","2");
    await page.selectOption("article:nth-child(2) select","wide");
    assert.equal((await read()).n,0);
    await page.click("#clear");
    assert.equal((await read()).n,1024);
    await page.fill("#case","1010");
    await page.press("#case","Enter");
    assert.equal((await read()).current,1010);
    await page.selectOption("#filter","both");
    await page.focus("#slider");
    await page.keyboard.press("End");
    b = await read();
    assert.equal(b.time,b.end);
    assert.equal(b.label,"Replay");
    if (await page.evaluate(()=>hasPeers)) {
      await page.selectOption("article:nth-child(1) select","hjepa_l2");
      await page.click("#clear");
      assert.equal((await read()).n,256);
      await page.selectOption("article:nth-child(2) select","lewm");
      assert.equal((await read()).n,256);
    }
    await page.click("#reset");
    assert.deepEqual(await read(),first);
    assert.deepEqual(problems,[]);
    console.log("Verified UI, decoded",Object.keys(verification).length,"tracks",first);
  } finally {
    await browser.close();
  }
})().catch(e=>{console.error(e);process.exitCode=1;});
