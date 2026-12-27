"use strict";
const el = id => document.getElementById(id);
const mesh = el("mesh"), smile = el("smile");
const names = {svi:"SVI", bates:"Bates", heston:"Heston", quadratic:"Quadratic", linear:"Linear", flat:"Flat"};
const colors = {svi:"blue", heston:"rust", bates:"teal"};
const motion = matchMedia("(prefers-reduced-motion: reduce)");
const dark = matchMedia("(prefers-color-scheme: dark)");
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const pct = x => x.toFixed(1)+"%";
const strike = i => (i > 20 ? "+" : "")+(i-20)+"%";
const text = (id, value) => el(id).textContent = value;
let day, model = "bates", slice = 5, selected = 20, yaw = 2.53, pitch = .47;
let drag, frame, surface, tween;
markets.forEach((d, i) => {
  const month = new Date(d.date+"T12:00Z").toLocaleDateString("en-GB", {day:"numeric", month:"short", timeZone:"UTC"});
  el("date").add(new Option(month, i));
});

function chart(canvas) {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  const scale = Math.min(devicePixelRatio, 2.5);
  const c = canvas.getContext("2d");
  if (canvas.width !== Math.round(w*scale) || canvas.height !== Math.round(h*scale)) {
    canvas.width = Math.round(w*scale);
    canvas.height = Math.round(h*scale);
  }
  c.setTransform(scale, 0, 0, scale, 0, 0);
  c.clearRect(0, 0, w, h);
  c.lineJoin = "round";
  c.textBaseline = "middle";
  c.font = (w < 500 ? 11 : 13)+"px Arial";
  const style = getComputedStyle(document.body);
  const color = name => style.getPropertyValue("--"+name);
  function line(points, stroke, width=1, fill) {
    c.beginPath();
    for (const [x,y] of points) c.lineTo(x,y);
    if (fill) {
      c.closePath();
      c.fillStyle = fill;
      c.fill();
    }
    c.strokeStyle = stroke;
    c.lineWidth = width;
    c.stroke();
  }
  function label([x,y], s, align="center", ink="soft") {
    c.textAlign = align;
    c.fillStyle = color(ink);
    c.fillText(s,x,y);
  }
  return {c,w,h,color,line,label};
}

const palette = [[53,44,132],[21,108,198],[6,164,181],[91,210,160],[255,220,103]];
function tint(height, light) {
  const f = clamp(Math.sqrt(height)*4, 0, 3.9999), i = Math.floor(f);
  const rgb = palette[i].map((v,j) => Math.round(light*(v+(palette[i+1][j]-v)*(f-i))));
  return "rgb("+rgb.join(",")+")";
}

function drawSurface() {
  const {c,w,h,color,line,label} = chart(mesh);
  const small = w < 500;
  const min = Math.floor(Math.min(...surface.flat())-1);
  const max = Math.ceil(Math.max(...surface.flat())+1);
  text("low", min+"%");
  text("high", max+"%");
  const cos = Math.cos(yaw), sin = Math.sin(yaw);
  const dx = Math.abs(cos)+.78*Math.abs(sin);
  const dy = Math.abs(sin)+.78*Math.abs(cos);
  const left = small ? 39 : 68, right = small ? 23 : 50;
  const width = (w-left-right)/Math.max(1.02,dx);
  const height = h-(small ? 66 : 76);
  const depth = (x,t) => (.78*(t/24-.5)*cos-(x/40-.5)*sin)/dy;
  const project = (x,t,z) => [
    (left+w-right)/2+width*((x/40-.5)*cos+.78*(t/24-.5)*sin),
    14+height*(1-(depth(x,t)+.5)*pitch-z*(1-pitch))
  ];
  const front = cos >= 0 ? 0 : 24, side = sin >= 0 ? 40 : 0;
  const origin = [cos >= 0 ? 0 : 40, sin >= 0 ? 0 : 24];
  const floor = (x,t) => project(x,t,0);
  const grid = color("line");
  line([floor(0,0),floor(40,0),floor(40,24),floor(0,24)],grid,1,
       dark.matches ? "#162631" : "#eef1ef");
  for (let i=0; i<=40; i+=5) line([floor(i,0),floor(i,24)],grid);
  for (let j=0; j<=24; j+=3) line([floor(0,j),floor(40,j)],grid);
  // Put the vertical scale on the leftmost corner after every turn.
  line([floor(...origin),project(...origin,1)],grid,1.5);
  for (const z of [0,.5,1]) {
    const [x,y] = project(...origin,z);
    line([[x-4,y],[x,y]],color("soft"));
    label([x-7,y], Math.round(min+z*(max-min))+"%", "right");
  }
  const shadow = c.createRadialGradient(w/2,h*.69,0,w/2,h*.69,w*.46);
  shadow.addColorStop(0,"rgba(12,44,78,.32)");
  shadow.addColorStop(1,"rgba(12,44,78,0)");
  line([floor(0,0),floor(40,0),floor(40,24),floor(0,24)],grid,1,shadow);
  const rows = surface.map((row,j) => row.map((v,i) => project(i,j,(v-min)/(max-min))));
  // Orthographic view of a height field. Draw whole strips back to front,
  // ordering cells within a strip by the other camera component.
  for (let a=0; a<24; a++) {
    const j = front ? a : 23-a;
    for (let b=0; b<40; b++) {
      const i = side ? b : 39-b;
      const v = surface[j][i], u = surface[j][i+1];
      const p = surface[j+1][i], q = surface[j+1][i+1];
      const sx = (u+q-v-p)*8/(max-min), sy = (p+q-v-u)*6/(max-min);
      const light = .84+.28*(1+.5*sx-.35*sy)/Math.hypot(1,sx,sy);
      const lower = (v+u)/2, upper = (p+q)/2;
      const fill = c.createLinearGradient(...rows[j][i],...rows[j+1][i]);
      fill.addColorStop(0,tint((lower-min)/(max-min),light));
      fill.addColorStop(1,tint((upper-min)/(max-min),light));
      const corners = [rows[j][i],rows[j][i+1],rows[j+1][i+1],rows[j+1][i]];
      line(corners,fill,.8,fill);
      line(corners,"rgba(10,32,64,.38)",.7);
      if ((side ? i+1 : i)%5 === 0) {
        const x = side ? i+1 : i;
        line([rows[j][x],rows[j+1][x]],"rgba(255,255,255,.38)",1);
      }
    }
    if (slice === (front ? j+1 : j) || (a === 0 && slice === 24-front)) {
      line(rows[slice],"rgba(0,24,52,.75)",7);
      line(rows[slice],"white",4.5);
    }
  }
  const labels = [];
  function mark(x,y,s,ink) {
    const r = c.measureText(s).width/2+3;
    if (labels.some(([a,b,w]) => Math.abs(x-a)<w+r && Math.abs(y-b)<16)) return;
    label([x,y],s,"center",ink);
    labels.push([x,y,r]);
  }
  function axis(ticks, pos, format, title) {
    const [x,y] = pos(ticks[0]), [u,v] = pos(ticks.at(-1));
    const length = Math.hypot(x-u,y-v);
    if (length < 60) return;
    for (const i of ticks) {
      if (i === front && title === "Expiry") continue;
      const [a,b] = pos(i);
      mark(a,b+16,format(i),"soft");
    }
    if (length > 95) mark((x+u)/2,(y+v)/2+36,title,"ink");
  }
  axis(small ? [0,20,40] : [0,10,20,30,40], i=>floor(i,front),strike,"log(K/F)");
  axis(small ? [0,12,24] : [0,6,12,18,24], j=>floor(side,j),j=>Math.round(day.days[j])+"d","Expiry");
}

function drawSmile() {
  const {c,w,h,color,line,label} = chart(smile);
  const series = Object.keys(colors);
  const values = series.flatMap(k=>day.mesh[k][slice]);
  const lo = Math.floor(Math.min(...values))-1, hi = Math.ceil(Math.max(...values))+1;
  const ticks = Array.from({length:5}, (_,j) => lo+(hi-lo)*j/4);
  const labelRight = 6+Math.ceil(Math.max(...ticks.map(v=>c.measureText(pct(v)).width)));
  const left = labelRight+7, step = (w-23-left)/40;
  const x = i => left+step*i;
  smile.onpointermove = smile.onpointerdown = e => select(Math.round((e.offsetX-left)/step));
  const y = v => h-36-(h-50)*(v-lo)/(hi-lo);
  for (const v of ticks) {
    line([[x(0),y(v)],[x(40),y(v)]],color("line"));
    label([labelRight,y(v)],pct(v),"right");
  }
  for (let i=0;i<=40;i+=10) label([x(i),h-16],strike(i));
  line([[x(selected),14],[x(selected),h-36]],color("soft"));
  el("detail").replaceChildren();
  for (const k of series) {
    const vs = day.mesh[k][slice], ink = color(colors[k]);
    c.setLineDash(k==="bates" ? [7,4] : k==="heston" ? [2,3] : []);
    line(vs.map((v,i)=>[x(i),y(v)]),ink,k===model ? 3.5 : 2);
    c.setLineDash([]);
    c.beginPath();
    c.arc(x(selected),y(vs[selected]),4,0,2*Math.PI);
    c.fillStyle = ink;
    c.fill();
    const item = document.createElement("b");
    item.style.color = ink;
    item.textContent = names[k]+" "+pct(vs[selected]);
    el("detail").append(item);
  }
  text("strike","log(K/F) = "+strike(selected));
  text("days",day.days[slice].toFixed(1));
  el("expiry").setAttribute("aria-valuetext",day.days[slice].toFixed(1)+" days");
}

function render(now) {
  frame = null;
  if (tween) {
    const t = motion.matches ? 1 : clamp((now-tween.start)/360,0,1);
    const f = t*t*(3-2*t);
    surface = tween.from.map((row,j)=>row.map((v,i)=>v+(day.mesh[model][j][i]-v)*f));
    if (t < 1) schedule();
    else tween = null;
  }
  drawSurface();
}
function schedule() {
  if (!frame) frame = requestAnimationFrame(render);
}

function update() {
  day = markets[Number(el("date").value)];
  for (const k of Object.keys(colors)) el(k).setAttribute("aria-pressed",String(k===model));
  text("range",day.range_pct.toFixed(2)+"% morning range");
  const s = day.validation[model];
  text("summary",names[model]+" · "+s.rmse_pp.toFixed(2)+" points RMSE · "+s.inside+"/"+s.n+" inside the spread");
  text("count",day.train+" strikes to fit, "+s.n+" to test. "+(day.previous ?
       "The last column shows yesterday’s model on today’s test." : "This is the first morning in the pair."));
  el("scores").innerHTML = Object.entries(day.validation).map(([k,v])=>
    '<tr class="'+(k===model?"active":"")+'"><td>'+names[k]+'</td><td>'+v.rmse_pp.toFixed(2)+
    '</td><td>'+v.inside+'/'+v.n+'</td><td>'+(day.previous ? day.previous[k].rmse_pp.toFixed(2) : "·")+'</td></tr>').join("");
  text("warning",day.date === "2023-09-03" ?
    "The selected Bates fit reached the solver limit on 3 September. Its parameters may still have been moving." : "");
  const flat = day.asian.flat;
  el("prices").innerHTML = ["flat","heston","bates"].map(k=>{
    const result = k==="flat" ? {price:flat} : day.asian[k][0];
    const delta = result.price-flat;
    return '<tr><td>'+names[k]+'</td><td>'+result.price.toFixed(4)+'</td><td>'+
      (k==="flat" ? "·" : (delta>0?"+":"")+delta.toFixed(4))+'</td><td>'+
      (k==="flat" ? "·" : result.se.toFixed(5))+'</td></tr>';
  }).join("");
  tween = surface && !motion.matches ? {from:surface,start:performance.now()} : null;
  if (!tween) surface = day.mesh[model];
  drawSmile();
  schedule();
}

function turn(dx,dy) {
  yaw += dx;
  pitch = clamp(pitch+dy,.18,.78);
  schedule();
}
function reset() {
  yaw = 2.53;
  pitch = .47;
  schedule();
}
mesh.onpointerdown = e => {
  if (!e.isPrimary) return;
  mesh.setPointerCapture(e.pointerId);
  drag = [e.clientX,e.clientY];
};
mesh.onlostpointercapture = () => { drag = null; };
mesh.onpointermove = e => {
  if (!drag || !e.isPrimary) return;
  turn((e.clientX-drag[0])*4/mesh.clientWidth,(drag[1]-e.clientY)/mesh.clientHeight);
  drag = [e.clientX,e.clientY];
};
mesh.onkeydown = e => {
  const delta = {ArrowLeft:[-.1,0],ArrowRight:[.1,0],ArrowUp:[0,.05],ArrowDown:[0,-.05]};
  if (e.key === "Home") reset();
  else if (delta[e.key]) turn(...delta[e.key]);
  else return;
  e.preventDefault();
};
function select(i) {
  selected = clamp(i,0,40);
  drawSmile();
}
smile.onkeydown = e => {
  if (!["ArrowLeft","ArrowRight"].includes(e.key)) return;
  e.preventDefault();
  select(selected+(e.key==="ArrowLeft" ? -1 : 1));
};
el("reset").onclick = reset;
el("expiry").oninput = e => {
  slice = Number(e.target.value);
  drawSmile();
  schedule();
};
el("date").onchange = update;
for (const [id,step] of [["prev",-1],["next",1]]) el(id).onclick = () => {
  el("date").selectedIndex = (el("date").selectedIndex+step+markets.length)%markets.length;
  update();
};
for (const k of Object.keys(colors)) el(k).onclick = () => {
  model = k;
  update();
};
function redraw() {
  drawSmile();
  schedule();
}
dark.addEventListener("change",redraw);
window.addEventListener("resize",redraw);
update();
