// No network requests, imported code, or in-browser simulation.
"use strict";
const get = id => document.getElementById(id);
const study = JSON.parse(get("study").textContent);
get("study").remove();
const {methods, tasks, scale} = study;
const budget = 90;
const number = n => n.toLocaleString("en-US");
const percent = (n, total) => (100*n/total).toFixed(1) + "%";
const tones = ["#006d66", "#b44922"];
const gray = "#17263c";
const groups = Object.fromEntries([...get("group").options].map(o => [o.value, o.text]));
const hasPeers = Object.values(methods).some(m => m.external);
get("all").textContent = number(tasks.length) + " starts · " + number(study.count) + " trials";
get("runNote").textContent = "Run numbers identify three training repeats. The displayed seed is specific to each method. "
  + (hasPeers ? "H-JEPA L2 and LeWorldModel used only the 256 preselected starts. When either is selected, both panels are restricted to those IDs. Reference seeds and Fiber training seeds differ. A run number aligns their display order only. " : "")
  + "The two panels always use the same initial state and target. Training budgets and camera schedules can differ.";
for (let i = 1; i <= 3; i++) get("run").add(new Option("Run " + i, i-1));

function decode(fit) {
  const data = atob(fit.movie);
  let pos = 0;
  function read() {
    let value = 0, bits = 0, b;
    do {
      if (bits > 28 || pos >= data.length) throw new Error("Truncated replay");
      b = data.charCodeAt(pos++);
      value |= (b & 127) << bits;
      bits += 7;
    } while (b & 128);
    return (value >>> 1) ^ -(value & 1);
  }
  const offsets = [0];
  for (const hit of fit.hits) offsets.push(offsets.at(-1) + 1 + (hit || budget));
  const values = new Int32Array(5 * offsets.at(-1));
  for (let j=0; j<values.length; j++) values[j] = (j>=5 ? values[j-5] : 0) + read();
  if (pos !== data.length) throw new Error("Trailing data in replay");
  return i => {
    const frames = [];
    for (let index=offsets[i]; index<offsets[i+1]; index++) {
      const k = index*5;
      frames.push([values[k]/scale[0], values[k+1]/scale[1], values[k+2]/scale[2],
        values[k+3]/scale[3], (values[k+4] >> 1)/scale[4], !!(values[k+4] & 1)]);
    }
    return frames;
  };
}

const boards = ["A","B"].map((letter, i) => {
  const el = get("pane").content.firstElementChild.cloneNode(true);
  const find = s => el.querySelector(s);
  find(".letter").textContent = letter;
  const select = find("select");
  select.setAttribute("aria-label", "Controller " + letter);
  for (const [id, m] of Object.entries(methods)) {
    select.add(new Option(m.name + " · " + m.step + " moves", id));
    m.lookup ??= new Map(m.ids.map((idx,j) => [idx,j]));
  }
  get("boards").append(el);
  const ctx = find("canvas").getContext("2d");
  ctx.scale(2,2);
  return {find, select, ctx, color:tones[i], letter};
});
let selection = [], current = null, time = 0, playing = false, lastTime = 0, accumulator = 0;
function updateMethods() {
  for (const b of boards) {
    const m = methods[b.select.value];
    const fit = m.fits[+get("run").value];
    if (fit !== b.fit) {
      b.fit = fit;
      b.m = m;
      b.frame = decode(fit);
      b.hit = id => fit.hits[m.lookup.get(id)];
      b.find(".fit").textContent = "Seed " + fit.seed;
      b.find(".mobileName").textContent = m.name + " · " + m.step + " moves";
    }
  }
}
function result(id) {
  const a = boards[0].hit(id), b = boards[1].hit(id);
  return a ? (b ? "both" : "a") : (b ? "b" : "miss");
}
function summarize(ids) {
  const counts = {a:0, b:0, both:0, miss:0};
  for (const idx of ids) counts[result(idx)]++;
  const n = ids.length;
  get("scope").textContent = number(n) + " matched starts";
  get("scopeText").textContent = "A solves " + percent(counts.a+counts.both,n)
    + " and B solves " + percent(counts.b+counts.both,n) + ". Includes every outcome for "
    + groups[get("group").value].toLowerCase() + " in run " + (1 + +get("run").value) + ".";
  get("balance").replaceChildren();
  get("scores").replaceChildren();
  for (const [key, label, tone] of [
    ["a","A alone",tones[0]], ["both","Both succeed","#52677c"],
    ["b","B alone",tones[1]], ["miss","Both miss","#c9d0d3"]]) {
    const bar = document.createElement("div");
    if (counts[key]) {
      bar.style.backgroundColor = tone;
      bar.style.flex = counts[key];
      get("balance").append(bar);
    }
    const cell = document.createElement("div");
    cell.innerHTML = '<small><span class="dot"></span></small><strong></strong>';
    cell.querySelector(".dot").style.backgroundColor = tone;
    cell.querySelector("small").append(label);
    cell.querySelector("strong").textContent = number(counts[key]);
    get("scores").append(cell);
  }
}
function applyFilters(preferred=current, autoplay=false) {
  updateMethods();
  const group = get("group").value;
  const filter = get("filter").value;
  const ids = boards[0].m.ids.filter(i => boards[1].m.lookup.has(i)
    && (group === "*" || group === tasks[i][0]));
  summarize(ids);
  selection = ids.filter(i => filter === "*" || filter === result(i));
  show(selection.includes(preferred) ? preferred : selection[0], autoplay);
}
function show(id, autoplay=false) {
  pause();
  current = id;
  get("case").value = id ?? "";
  const empty = id == null;
  for (const key of ["prev","next","slider","play","back","forward"]) {
    get(key).disabled = empty || (selection.length === 1 && ["prev","next"].includes(key));
  }
  get("where").textContent = empty ? "No matching cases. Try a different outcome."
    : groups[tasks[id][0]] + " · " + number(selection.indexOf(id)+1) + " of " + number(selection.length);
  for (const b of boards) {
    b.frames = empty ? [] : b.frame(b.m.lookup.get(id));
    b.first = empty ? 0 : b.hit(id);
    b.find(".grade").textContent = empty ? "No matching case" :
      b.first ? "Solved at " + b.first : "Missed by 90";
    b.find(".ruler").replaceChildren();
    b.ticks = [];
    const mark = t => {
      const tick = document.createElement("i");
      tick.style.left = "calc(" + (100*t/budget) + "% - 1px)";
      tick.title = "Image after " + t + " commands";
      b.find(".ruler").append(tick);
      b.ticks.push({t,tick});
    };
    if (!empty) {
      for (let t=0; t<b.frames.length-1; t+=b.m.step) mark(t);
      if (b.m.last && b.frames.length > 86) mark(85);
    }
  }
  seek(0);
  pause();
  if (autoplay && !empty) play();
}

function disk(c,x,y,r) {
  c.beginPath();
  c.arc(x,y,r,0,Math.PI*2);
}
function object(c,state,fill,stroke,goal) {
  c.save();
  c.translate(state[2],state[3]);
  c.rotate(state[4]);
  c.beginPath();
  c.moveTo(-60,0);
  for (const [x,y] of [[60,0],[60,30],[15,30],[15,120],[-15,120],[-15,30],[-60,30]]) c.lineTo(x,y);
  c.closePath();
  c.fillStyle = fill;
  c.fill();
  c.strokeStyle = stroke;
  c.lineWidth = goal ? 3.3 : 2;
  if (goal) c.setLineDash([8,6]);
  c.stroke();
  c.restore();
}
function trail(c,frames,t,offset,color) {
  c.save();
  c.strokeStyle = color;
  c.lineWidth = offset ? 2.5 : 3.5;
  c.globalAlpha = .7;
  if (offset) c.setLineDash([4,5]);
  c.beginPath();
  for (let j=0;j<=t;j++) c.lineTo(frames[j][offset],frames[j][offset+1]);
  c.stroke();
  disk(c,frames[0][offset],frames[0][offset+1],4);
  c.fillStyle = color;
  c.fill();
  c.restore();
}
function edgeMarker(c,x,y,tone) {
  if (x >= 0 && x <= 512 && y >= 0 && y <= 512) return;
  const dx = x-256, dy = y-256, factor = 241/Math.max(Math.abs(dx),Math.abs(dy));
  c.save();
  c.translate(256 + factor*dx,256 + factor*dy);
  c.rotate(Math.atan2(dy,dx));
  c.fillStyle=tone;
  c.beginPath();
  c.moveTo(11,0); c.lineTo(-8,-10); c.lineTo(-8,10);
  c.fill();
  c.restore();
}
function render(b) {
  const c = b.ctx;
  c.clearRect(0,0,512,512);
  const canvas = b.find("canvas");
  b.find(".ruler").style.visibility = get("marks").checked ? "visible" : "hidden";
  if (!b.frames.length) {
    for (const s of [".xy",".deg",".touch"]) b.find(s).textContent = "";
    canvas.setAttribute("aria-label","No matching start");
    return;
  }
  const t = Math.min(time, b.frames.length-1);
  const s = b.frames[t], g = tasks[current][1], solved = b.first && t===b.first;
  for (const {tick,t:when} of b.ticks) tick.classList.toggle("now",when<=t);
  c.lineJoin="round";
  c.fillStyle="#cfd7dc";
  for (let x=16; x<512; x+=32) for (let y=16; y<512; y+=32) {
    disk(c,x,y,1.15); c.fill();
  }
  if (get("paths").checked) {
    trail(c,b.frames,t,0,b.color);
    trail(c,b.frames,t,2,gray);
  }
  object(c,s,b.color,b.color,false);
  object(c,g,"rgba(116,145,168,.15)",gray,true);
  disk(c,s[0],s[1],15);
  c.fillStyle=gray; c.fill(); c.strokeStyle="#fff"; c.lineWidth=2.3; c.stroke();
  if (s[5]) {disk(c,s[0],s[1],19); c.strokeStyle=gray; c.lineWidth=3; c.stroke();}
  disk(c,g[0],g[1],15);
  c.strokeStyle="#fff"; c.lineWidth=6; c.stroke();
  c.setLineDash([5,4]); c.strokeStyle=gray; c.lineWidth=3.2; c.stroke();
  c.setLineDash([]);
  edgeMarker(c,s[0],s[1],gray); edgeMarker(c,s[2],s[3],b.color);
  const pos = Math.hypot(s[0]-g[0],s[1]-g[1],s[2]-g[2],s[3]-g[3]);
  const angle = Math.acos(Math.cos(s[4]-g[4]))*180/Math.PI;
  b.find(".xy").textContent = "Position " + pos.toFixed(1);
  b.find(".deg").textContent = "Angle " + angle.toFixed(1) + "°";
  const outside = s.slice(0,4).some(v => v<0 || v>512);
  b.find(".touch").textContent = solved ? "Solved" : t===budget ? "Miss" :
    outside ? "Off board" : s[5] ? "Contact" : "Free";
  canvas.setAttribute("aria-label",b.letter+" "+b.m.name+", command "+t+
    ", joint error "+pos.toFixed(1)+", angular error "+angle.toFixed(1)+" degrees, "+
    b.find(".touch").textContent.toLowerCase());
}
function end() {
  return Math.max(0,...boards.map(b => b.frames.length-1));
}
function seek(t) {
  time = Math.max(0,Math.min(t,end()));
  get("slider").max = end() || budget;
  get("slider").value = time;
  get("clock").textContent = current == null ? "—" : time+" / "+end();
  for (const b of boards) render(b);
}
function pause() {
  playing = false;
  get("play").textContent = current!=null && time===end() ? "Replay" : "Play";
}
function animate(now) {
  if (!playing) return;
  accumulator += Math.max(0,Math.min(250,now-lastTime)) * +get("speed").value / 1000;
  lastTime = now;
  const whole = Math.floor(accumulator);
  if (whole) {
    accumulator -= whole;
    seek(time+whole);
    if (time===end()) pause();
  }
  if (playing) animation = requestAnimationFrame(animate);
}
let animation = 0;
function play() {
  if (current == null) return;
  cancelAnimationFrame(animation);
  if (time===end()) seek(0);
  playing = true;
  lastTime = performance.now();
  accumulator = 0;
  get("play").textContent = "Pause";
  animation = requestAnimationFrame(animate);
}
function move(delta) {
  show(selection[(selection.indexOf(current)+delta+selection.length)%selection.length], playing);
}
function jump() {
  const id = +get("case").value;
  if (!boards.every(b => b.m.lookup.has(id))) {
    get("where").textContent = "Case "+id+" is outside this comparison. Select another ID.";
    get("case").value = current ?? "";
    return;
  }
  if (!selection.includes(id)) get("filter").value = get("group").value = "*";
  applyFilters(id);
}
function reset() {
  boards[0].select.value="wide";
  boards[1].select.value="shared";
  get("group").value="turn_return";
  get("filter").value="a";
  get("run").value="0";
  get("paths").checked = get("marks").checked = true;
  get("speed").value="10";
  applyFilters(null);
  seek(Math.min(25,end()));
  pause();
}
for (const input of [get("filter"),get("group"),get("run"),...boards.map(b=>b.select)]) {
  input.addEventListener("change", () => applyFilters());
}
get("jump").onsubmit = e => {e.preventDefault(); jump();};
get("case").onchange = () => {
  if (get("case").value && get("case").validity.valid) jump();
};
get("prev").onclick = () => move(-1);
get("next").onclick = () => move(1);
get("clear").onclick = () => {
  get("filter").value = get("group").value = "*";
  applyFilters();
};
get("reset").onclick = reset;
get("play").onclick = () => playing ? pause() : play();
get("slider").oninput = e => {seek(+e.target.value); pause();};
get("back").onclick = () => {seek(time-1); pause();};
get("forward").onclick = () => {seek(time+1); pause();};
for (const key of ["marks","paths"]) get(key).onchange = () => seek(time);
document.addEventListener("keydown", e => {
  if (e.target.matches("input,button,select,summary,a") || e.ctrlKey || e.altKey || e.metaKey) return;
  if (e.code==="Space") {
    e.preventDefault();
    get("play").click();
  }
  if (["ArrowLeft","ArrowRight"].includes(e.key)) {
    e.preventDefault();
    seek(time+(e.key==="ArrowLeft"?-1:1));
    pause();
  }
});
reset();
