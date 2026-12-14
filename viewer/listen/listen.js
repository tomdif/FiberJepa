"use strict";
const get = id => document.getElementById(id);
const experiment = JSON.parse(get("experiment").textContent);
const {entries,commands,radius,summary} = experiment;
const names = ["Right","Left","Down","Up"];
const symbols = ["↖","↑","↗","←","·","→","↙","↓","↘"];
const pairs = [0,1];
const pick = (trial,method,door,word) => {
  const scores = trial.scores[method][door][word];
  const choice = scores.indexOf(Math.max(...scores));
  const twin = trial.plans.indexOf(trial.plans[choice] ^ 1);
  const trace = trial.trace[door][choice];
  const other = trial.trace[door][twin];
  const goal = trial.goals[word];
  const [x,y] = trace[7];
  const distance = Math.hypot(goal[0]-x,goal[1]-y);
  return {choice, scores, twin, trace, other, distance, goal, success:distance<radius};
};
const text = (id,s) => { get(id).textContent = s; };
let index=0, request=0, mode="voice", cursor=0, selection=[], step=8, timer=null;
function choiceFor(x, i, reason) {
  const base=pairs.map(d=>pick(x,"voice",d,i).success);
  if (reason==="all") return i===x.cross;
  if (reason==="miss") return base.includes(false);
  if (reason==="confused") return !x.recognized[i];
  const k=reason==="order" ? "mean_only" : "without_camera";
  return pairs.some(d=>base[d]!==pick(x,k,d,i).success);
}
function filter() {
  const key=get("filter").value;
  selection=entries.flatMap((x,j)=>[x.cross,1-x.cross].filter(i=>choiceFor(x,i,key)).map(i=>[j,i]));
  cursor=0;
  move(0);
}
function move(d) {
  cursor=(cursor+d+selection.length)%selection.length;
  [index,request]=selection[cursor];
  show();
}
function stop(){
  clearInterval(timer);
  timer=null;
  text("play",step===8?"Replay":"Play");
}
function plotted(trial,k,state) {
  const {trace,other,goal}=state;
  const path=[trial.start,...trace.slice(0,step)];
  const alt=[trial.start,...other.slice(0,step)];
  const point=path.at(-1);
  const [cx,cy]=trial.start;
  const line=a=>a.map(x=>x.join(",")).join(" ");
  const circle=(p,r,fill,stroke,sw)=>'<circle cx="'+p[0]+'" cy="'+p[1]+'" r="'+r+'" fill="'+fill+'" stroke="'+stroke+'" stroke-width="'+sw+'"/>';
  const title="Door "+(k?"B":"A")+", "+names[trial.word[request]].toLowerCase()+", "+
    step+" of 8 commands. Final distance "+state.distance.toFixed(1)+" pixels.";
  return '<svg class="plot" role="img" aria-label="'+title+'" viewBox="'+[cx-56,cy-50,112,100].join(" ")+'">'+
    '<image href="'+trial.cameras[k]+'" width="224" height="224" opacity=".62"/>'+
    '<circle fill="#c9efe5" fill-opacity=".6" stroke="var(--ink)" stroke-width=".6" stroke-dasharray="1.9 1.35" r="'+radius+'" cx="'+goal[0]+'" cy="'+goal[1]+'"/>'+
    circle(goal,1.15,"var(--ink)","none",0)+
    '<polyline fill="none" stroke="var(--alt)" stroke-dasharray="2.2 1.6" stroke-width="1.05" stroke-linejoin="round" points="'+line(alt)+'"/>'+
    '<polyline fill="none" stroke="var(--track)" stroke-linejoin="round" stroke-width="1.6" points="'+line(path)+'"/>'+
    path.slice(1,-1).map(p=>circle(p,.93,"white","var(--track)",.52)).join("")+
    circle(trial.start,2.25,"white","var(--ink)",.9)+
    circle(point,2.65,"var(--accent)","white",.8)+'</svg>';
}
function draw() {
  const x=entries[index];
  for(const d of pairs){
    const result=pick(x,mode,d,request);
    const which=d?"B":"A";
    const axis=x.word[0]===0?"y":"x";
    const pass=result.success;
    const status=step<8?"In progress":pass?"Solved":"Missed";
    get(d?"right":"left").innerHTML=
      '<div class="label"><h2>Door '+which+'<span> &nbsp; '+axis+' = '+x.doors[d]+'</span></h2>'+
      '<b class="'+(step<8?"":pass?"ok":"fail")+'">'+status+'</b></div>'+
      plotted(x,d,result)+
      '<div class="meta"><strong>Plan '+(result.choice+1)+' of 8</strong><span>'+
      (step===8?result.distance.toFixed(1)+' px from goal':'Command '+step+' of 8')+'</span></div>';
  }
  text("when",step+" / 8");
  get("time").value=step;
}
function explain(trial,results){
  const different=results[0].choice!==results[1].choice;
  const hits=results.filter(z=>z.success).length;
  const crossing=trial.cross===request;
  const reason={
    voice:"The model uses a continuous prediction of the spoken word to specify the desired motion. It scores each program against that intent using its predicted endpoint.",
    typed:"The correct written word replaces the sound recording. This removes uncertainty about what the speaker said.",
    mean_only:"The model receives each plan’s average command. The two bends for each direction now have identical scores. At a tie the earlier plan wins.",
    without_camera:"The model still knows the starting coordinates and hears the word. It has no way to see which of the two doorways is open.",
    other_camera:"Each decision receives the picture of the other doorway. The plots still show the actual rooms where the commands ran.",
    without_voice:"The model still sees the room. Without a cue it makes the same choice for either requested word. Reverse the request to see the effect.",
    opposite_voice:"The input recording says “"+names[trial.word[1-request]].toLowerCase()+"”. The goal still belongs to the originally requested word.",
    decoded:"Here the model chooses one of 35 written words before planning. The primary rule instead uses the continuous speech prediction."
  };
  const outcome=crossing ?
    (hits===2?"The two crossings need opposite bends.":hits===1?"Only one crossing succeeds.":"Both crossings miss the goal.") :
    "The request leads away from the wall. Either bend in the correct direction can work.";
  text("why",different?"The chosen plan changes with the door":"Both rooms get the same plan");
  text("reason",outcome+" "+reason[mode]);
}
function show(){
  step=8; stop();
  const x=entries[index];
  const stats=summary[mode];
  text("total",stats.total.toLocaleString("en-US"));
  text("both",stats.both);
  text("index",(cursor+1)+" / "+selection.length);
  for(const i of pairs) {
    const id=i?"second":"first";
    text(id,names[x.word[i]]);
    get(id).setAttribute("aria-pressed",String(request===i));
  }
  text("context","Room pair "+(index+1)+"  ·  "+(x.cross===request?"Across the wall":"Into open space")+
       "  ·  Requested word “"+names[x.word[request]].toLowerCase()+"”  ·  Test clip "+x.clips[request]);
  const results=pairs.map(d=>pick(x,mode,d,request));
  explain(x,results);
  get("plans").innerHTML=x.plans.map((p,j)=>{
    const arrows=commands[p].map(([x,y])=>symbols[(y+1)*3+x+1]).join("");
    const cells=results.map(z=>'<td class="'+(z.choice===j?"selected":"")+'">'+z.scores[j].toFixed(5)+'</td>').join("");
    return '<tr><td>'+(j+1)+'</td><td>'+arrows+'</td>'+cells+'</tr>';
  }).join("");
  text("diagnostic","In a separate check, the model "+(x.recognized[request]?"correctly identified":"misidentified")+
    " the original recording among 35 words. The primary listener does not use that label.");
  draw();
}
get("method").onchange=e=>{mode=e.target.value;show();};
get("filter").onchange=filter;
get("previous").onclick=()=>move(-1);
get("next").onclick=()=>move(1);
get("first").onclick=()=>{request=0;show();};
get("second").onclick=()=>{request=1;show();};
get("time").oninput=e=>{step=+e.target.value;stop();draw();};
get("play").onclick=()=>{
  if(timer!==null){stop();return;}
  if(step===8) step=0;
  draw(); text("play","Pause");
  timer=setInterval(()=>{step++;draw();if(step>=8) stop();},360);
};
document.addEventListener("visibilitychange",()=>{if(document.hidden)stop();});
filter();
