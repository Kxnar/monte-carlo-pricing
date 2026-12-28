"use strict";
const {trace,rows,repeats,paths} = experiment;
const el = id => document.getElementById(id);
const names = ["Naïve pathwise","Central difference","Likelihood ratio","One-step survival","Survival + final integral"];
const budget = el("budget"), method = el("method"), schedule = el("schedule");
const number = x => x.toLocaleString("en-US");
const signed = (x,n=5) => (x<0?"−":"+")+Math.abs(x).toFixed(n);
const exact = experiment.independent.score;
const style = getComputedStyle(document.body);

function drawTrace() {
  const rust = style.getPropertyValue("--rust"), blue = style.getPropertyValue("--blue");
  const soft = style.getPropertyValue("--soft"), grid = style.getPropertyValue("--grid");
  const canvas = el("trace");
  const w = canvas.clientWidth, h = canvas.clientHeight;
  canvas.width = w*devicePixelRatio;
  canvas.height = h*devicePixelRatio;
  const c = canvas.getContext("2d");
  c.scale(devicePixelRatio, devicePixelRatio);
  const x = i => 58+(w-88)*i/(trace.length-1);
  const y = v => 13+(h-48)*(.04-v)/.32;
  function line(a,b,color,width=1) {
    c.beginPath();
    c.moveTo(...a); c.lineTo(...b);
    c.strokeStyle = color; c.lineWidth = width; c.stroke();
  }
  c.font = (w<400?11:12)+"px Arial";
  c.fillStyle = soft;
  c.textAlign = "right";
  for (const tick of [0,-.05,-.10,-.15,-.20,-.25]) {
    c.fillText(tick.toFixed(2),39,y(tick)+4);
    line([45,y(tick)],[w-8,y(tick)],tick===0?"#92a3a9":grid);
  }
  line([45,y(exact)],[w-8,y(exact)],blue,2);
  c.fillStyle = blue;
  c.fillText(signed(exact,4),w-8,y(exact)-7);
  c.textAlign = "center";
  trace.forEach(({estimates},i)=>{
    c.fillStyle = i===+budget.value?rust:soft;
    c.fillText(["256","1k","4k","16k","65k","262k","1.05m"][i],x(i),h-13);
    if (i>+budget.value) return;
    const [v,se] = estimates[0];
    if (i) line([x(i-1),y(trace[i-1].estimates[0][0])],[x(i),y(v)],rust,2);
    const top = y(v+1.96*se), bottom = y(v-1.96*se);
    line([x(i),top],[x(i),bottom],rust,2);
    for (const b of [top,bottom]) line([x(i)-6,b],[x(i)+6,b],rust,1.5);
    c.beginPath();
    c.arc(x(i),y(v),i===+budget.value?5:3,0,2*Math.PI);
    c.fillStyle = rust;
    c.fill();
  });
}

function updateTrace() {
  const {n,estimates} = trace[+budget.value];
  const [v,se] = estimates[0];
  el("paths").textContent = number(n);
  budget.setAttribute("aria-valuetext", number(n)+" paths");
  el("add").textContent = +budget.value===trace.length-1?"Restart":"4× paths";
  el("estimate").textContent = `Δ ${signed(v)} · Interval [${signed(v-1.96*se)}, ${signed(v+1.96*se)}] · ${number(Math.round((exact-v)/se))} SE below exact`;
  el("size").textContent = number(n)+" samples";
  el("results").replaceChildren();
  estimates.forEach(([value,error],i)=>{
    const row = el("results").insertRow();
    row.insertCell().textContent = names[i];
    const cell = row.insertCell();
    cell.textContent = signed(value);
    cell.className = value<0?"wrong":"right";
    row.insertCell().textContent = error?error.toPrecision(3):"Exact";
  });
  drawTrace();
}

const barriers = [...new Set(rows.map(r=>r.barrier))];
const grid = el("map");
let picked = rows.findIndex(r=>r.vol===25 && r.barrier===98 && r.count===1);

function inspect(i,focus=false) {
  const buttons = grid.querySelectorAll("button");
  picked = i;
  buttons.forEach((b,j)=>{
    b.tabIndex = j===i?0:-1;
    b.setAttribute("aria-pressed",j===i);
  });
  if (focus) buttons[i].focus();
  const row = rows.filter(r=>r.count===+schedule.value)[i];
  const [wrong,zero,confident,rmse] = row.scores[method.selectedIndex];
  el("cell").textContent = `Barrier ${row.barrier} · Volatility ${row.vol}% · Reference Δ ${signed(row.delta)} · RMSE ${rmse.toFixed(5)} · ${wrong}/${repeats} wrong signs · ${confident} intervals wholly on the wrong side of zero`;
}

function heatmap() {
  const data = rows.filter(r=>r.count===+schedule.value);
  grid.replaceChildren();
  function label(value) {
    const item = document.createElement("span");
    item.textContent=value;
    grid.append(item);
  }
  label("");
  barriers.forEach(label);
  data.forEach((row,i)=>{
    if (i%barriers.length===0) label(row.vol+"%");
    const n = row.scores[method.selectedIndex][0];
    const button = document.createElement("button");
    button.textContent = n;
    button.setAttribute("aria-label",`Barrier ${row.barrier}, volatility ${row.vol}%, ${n} wrong signs out of ${repeats}`);
    const t = Math.sqrt(n/repeats);
    button.style.background = n?`hsl(${33-20*t} 73% ${93-52*t}%)`:"#e4e9e6";
    button.style.color = t>.76?"white":"#172934";
    button.onclick = ()=>inspect(i);
    button.onkeydown = e=>{
      const step = {ArrowLeft:-1,ArrowRight:1,ArrowUp:-barriers.length,ArrowDown:barriers.length}[e.key];
      if (!step) return;
      e.preventDefault();
      if (i+step>=0 && i+step<data.length) inspect(i+step,true);
    };
    grid.append(button);
  });
  inspect(picked);
}

names.forEach(name=>method.add(new Option(name)));
method.onchange = schedule.onchange = heatmap;
budget.oninput = updateTrace;
el("add").onclick = ()=>{
  budget.value = (+budget.value+1)%trace.length;
  updateTrace();
};
matchMedia("(prefers-color-scheme: dark)").addEventListener("change",drawTrace);
window.onresize = drawTrace;
updateTrace();
heatmap();
