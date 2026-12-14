// Optional browser test. Run from the repository root with Chrome and playwright-core.
const {chromium}=require("playwright-core");
const assert=require("node:assert/strict");
const {pathToFileURL}=require("node:url");
const {resolve}=require("node:path");
const {mkdirSync,writeFileSync}=require("node:fs");
const url=pathToFileURL(resolve(process.argv[2]||"output/visualizations/Fiber-JEPA-listen.html"));
const folder=process.argv[3]||"artifacts/browser";
mkdirSync(folder,{recursive:true});
(async()=>{
  const browser=await chromium.launch({channel:"chrome",headless:true});
  try{
    const page=await browser.newPage();
    const errors=[];
    page.on("pageerror",e=>errors.push(e.message));
    page.on("request",r=>{if(!/^(file|data):/.test(r.url()))errors.push(r.url());});
    await page.goto(url.href);
    for(const width of [1340,956,799,640,390,320]){
      await page.setViewportSize({width,height:865});
      await page.evaluate(()=>new Promise(ok=>requestAnimationFrame(()=>requestAnimationFrame(ok))));
      assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),true);
      await page.screenshot({path:resolve(folder,"listen-"+width+".png"),fullPage:true});
    }
    const verified=await page.evaluate(async()=>{
      async function hash(a){
        const h=await crypto.subtle.digest("SHA-256",a.buffer);
        return Array.from(new Uint8Array(h),v=>v.toString(16).padStart(2,"0")).join("");
      }
      const result={};
      const plan=[],trajectory=[],goal=[];
      const frames=new Uint8Array(entries.length*2*64*64*3);
      const box=document.createElement("canvas");
      box.width=64;box.height=64;
      const ctx=box.getContext("2d",{willReadFrequently:true});
      let n=0;
      for(const x of entries){
        plan.push(...x.plans.flatMap(k=>commands[k].flat()));
        trajectory.push(...x.trace.flat(Infinity));
        goal.push(...x.goals.flat());
        for (const frame of x.cameras){
          const im=new Image();
          im.src=frame;
          await im.decode();
          ctx.drawImage(im,0,0);
          const {data}=ctx.getImageData(0,0,64,64);
          for(let j=0;j<data.length;j++)if((j&3)!==3)frames[n++]=data[j];
        }
      }
      result.plan=await hash(new Float32Array(plan));
      result.goal=await hash(new Float32Array(goal));
      result.trajectory=await hash(new Float32Array(trajectory));
      result.images=await hash(frames);
      for(const k of Object.keys(summary)){
        const rows=entries.flatMap(x=>pairs.flatMap(d=>pairs.map(i=>pick(x,k,d,i))));
        result[k]=await hash(Uint8Array.from(rows,x=>Number(x.success)));
        result[k+"_choice"]=await hash(Uint8Array.from(rows,x=>x.choice));
        result[k+"_scores"]=await hash(new Float32Array(rows.flatMap(x=>x.scores)));
      }
      return result;
    });
    writeFileSync(resolve(folder,"audio-replay.json"),JSON.stringify(verified));
    const read=()=>page.evaluate(()=>({mode,step,cursor,index,request,n:selection.length,
                     hits:document.querySelectorAll("article .ok").length,
                     word:document.querySelector("[aria-pressed=true]").textContent}));
    const initial=await read();
    assert.equal(initial.hits,2);
    assert.equal(initial.word,"Left");
    await page.selectOption("#method","mean_only");
    assert.equal((await read()).hits,1);
    await page.click("#first");
    assert.equal((await read()).word,"Right");
    await page.click("#previous");
    assert.equal((await read()).index,255);
    await page.click("#next");
    await page.selectOption("#method","voice");
    await page.selectOption("#filter","miss");
    assert.equal((await read()).n,10);
    let failed=0;
    for(let j=0;j<10;j++){
      failed+=2-(await read()).hits;
      await page.click("#next");
    }
    assert.equal(failed,18);
    for(const k of ["confused","order","vision","all"]){
      await page.selectOption("#filter",k);
      assert((await read()).n>0);
    }
    for(const k of await page.evaluate(()=>Object.keys(summary))){
      await page.selectOption("#method",k);
      assert.equal((await read()).mode,k);
    }
    await page.click("summary");
    assert.equal(await page.locator("td.selected").count(),2);
    await page.click("#play");
    await page.waitForFunction(()=>step>=2 && step<=7);
    await page.click("#play");
    assert((await read()).step<8);
    await page.focus("#time");
    await page.keyboard.press("End");
    assert.equal((await read()).step,8);
    assert.deepEqual(errors,[]);
    console.log("Six widths, eight conditions, every voice miss and all controls passed.");
  }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
