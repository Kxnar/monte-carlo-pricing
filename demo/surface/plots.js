"use strict";
const el = id => document.getElementById(id);
const mesh = el("mesh"), smile = el("smile"), expiry = el("expiry");
const style = getComputedStyle(document.body);
let day, slice, selected, yaw = .56, pitch = .40, drag;
const text = (id, value) => el(id).textContent = value;

function chart(canvas) {
  const w = canvas.clientWidth, h = canvas.clientHeight, scale = devicePixelRatio;
  canvas.width = w*scale;
  canvas.height = h*scale;
  const c = canvas.getContext("2d");
  c.scale(scale, scale);
  c.font = (w < 450 ? "11" : "12")+"px Arial";
  function line(points, color, width=1, fill=null) {
    c.beginPath();
    for (const [x,y] of points) c.lineTo(x,y);
    if (fill) {c.closePath(); c.fillStyle = fill; c.fill();}
    c.strokeStyle = color;
    c.lineWidth = width;
    c.stroke();
  }
  function label([x,y], value, align="center") {
    c.fillStyle = style.getPropertyValue("--soft");
    c.textAlign = align;
    c.fillText(value, x, y);
  }
  return {c,w,h,line,label,blue:style.getPropertyValue("--blue"),ink:style.getPropertyValue("--ink"),
          red:style.getPropertyValue("--rust"),grid:style.getPropertyValue("--grid")};
}

function drawSurface() {
  const {w,h,line,label,blue,grid} = chart(mesh);
  const rows = day.slices;
  const start = Math.sqrt(rows[0].days), end = Math.sqrt(rows.at(-1).days);
  const time = row => (Math.sqrt(row.days)-start)/(end-start);
  const cos = Math.cos(yaw), sin = Math.sin(yaw);
  const depth = (x,t) => t*cos - x*sin;
  const extent = Math.abs(cos)+Math.abs(sin);
  function project(x,t,v) {
    const a = x/70, b = (t-.5)*.84;
    return [w/2+(w-86)*(a*cos+b*sin)/extent,
            h-53-(h-68)*(.50*pitch+(v-25)/50*(1-pitch)+pitch*depth(a,b)/extent)];
  }
  for (const x of [-35,-20,0,20,35]) {
    line([project(x,0,25),project(x,1,25)],grid);
    const [a,b] = project(x,cos>0?0:1,25);
    label([a,b+15],x+"%");
  }
  for (const t of [0,.5,1]) {
    line([project(-35,t,25),project(35,t,25)],grid);
    const [a,b] = project(sin>0?35:-35,t,25);
    label([a+(sin*cos>0?5:-5),b+2],Math.round((start+t*(end-start))**2)+"d",sin*cos>0?"left":"right");
  }
  const edge = sin>0 ? -35 : 35;
  const back = cos>0 ? 0 : 1;
  line([project(edge,back,25),project(edge,back,75)],"#99abaa");
  for (const v of [25,35,45,55,65,75]) {
    const [a,b] = project(edge,back,v);
    label([a+(edge*cos<0?-5:5),b],v+"%",edge*cos<0?"right":"left");
  }
  // Painter's order for an orthographic view of a rectangular grid.
  const tiles = [];
  for (let j=1;j<rows.length;j++) {
    const a = rows[j-1], b = rows[j];
    for (let i=0;i<70;i++) {
      const corners = [[a,i],[a,i+1],[b,i+1],[b,i]];
      const poly = corners.map(([r,k])=>project(k-35,time(r),r.line[k]));
      const v = corners.reduce((s,[r,k])=>s+r.line[k],0)/4;
      const z = Math.max(0,Math.min(1,(v-30)/40));
      const color = `hsl(${236-72*z} 68% ${23+47*z}%)`;
      tiles.push([depth((i-35)/70,.84*(time(a)+time(b))/2),poly,color]);
    }
  }
  tiles.sort((a,b)=>b[0]-a[0]);
  for (const [,poly,color] of tiles) line(poly,"#ffffff40",.8,color);
  line(slice.line.map((v,i)=>project(i-35,time(slice),v)),"#ffffff",4);
  line(slice.line.map((v,i)=>project(i-35,time(slice),v)),blue,2);
  label([w/2,h-10],"ln(strike / forward)     ·     Days to expiry");
}

function drawSmile() {
  const {c,w,h,line,label,blue,red,grid,ink} = chart(smile);
  const flat = 100*day.flat_iv;
  const top = Math.ceil(Math.max(...slice.line,flat)/5)*5+5;
  const low = Math.floor(Math.min(...slice.line,flat)/5)*5-5;
  const xy = (x,v) => [40+(w-60)*(x+35)/70, h-50-(v-low)/(top-low)*(h-77)];
  for (let v=low;v<=top;v+=top-low>40?10:5) {
    const [,y] = xy(0,v);
    line([[40,y],[w-20,y]],grid);
    label([33,y+4],v+"%","right");
  }
  for (const x of [-30,-15,0,15,30]) {
    const [a,b] = xy(x,low);
    label([a,b+18],x+"%");
    if (!x) line([[a,b],xy(0,top)],grid);
  }
  label([w/2,h-9],"ln(strike / forward)");
  line(slice.line.map((v,i)=>xy(i-35,v)),blue,2.7);
  c.setLineDash([6,4]);
  line([xy(-35,flat),xy(35,flat)],red,2);
  c.setLineDash([]);
  const v = slice.line[selected], x = selected-35;
  line([xy(x,low),xy(x,v)],ink);
  c.beginPath();
  c.arc(...xy(x,v),5,0,2*Math.PI);
  c.fillStyle = blue;
  c.fill();
  text("detail", `Log strike ${x}% · Heston ${v.toFixed(2)}% · Flat ${flat.toFixed(2)}% · Difference ${(v-flat).toFixed(2)} points`);
}

function pickExpiry() {
  slice = day.slices[+expiry.value];
  selected = 35;
  drawSurface();
  drawSmile();
}

function choose(i) {
  day = markets[i];
  el("calm").setAttribute("aria-pressed",i===0);
  el("stress").setAttribute("aria-pressed",i===1);
  expiry.replaceChildren();
  const n = day.groups.reduce((a,b)=>a+b.n,0);
  day.slices.forEach((s,j)=>{
    if (!s.expiry) return;
    expiry.add(new Option(Math.round(s.days)+" days",j));
  });
  const {flat, heston} = day.asian, price = heston.at(-1).price;
  const {validation:v} = day;
  text("count",`${n-v.heston.n} fitted · ${v.heston.n} withheld · ${expiry.length} expiries`);
  text("flat",flat.toFixed(3));
  text("price",price.toFixed(3));
  text("delta",(price-flat).toFixed(3));
  el("scores").replaceChildren();
  for (const [name,s] of [["Flat",v.flat],["Quadratic",v.quadratic],["Heston",v.heston]]) {
    const row = el("scores").insertRow();
    for (const value of [name,s.rmse_pp.toFixed(2),s.inside+" / "+s.n]) row.insertCell().textContent=value;
  }
  el("groups").replaceChildren();
  for (const [j,term] of ["5–60 days","Over 60"].entries()) {
    const row = el("groups").insertRow();
    row.insertCell().textContent = term;
    for (const group of day.groups.slice(3*j,3*j+3)) {
      const cell = row.insertCell();
      cell.textContent = group.mae_pp.toFixed(2);
      cell.title = group.n+" quotes";
      cell.style.background = `rgba(224,103,43,${Math.min(.52,group.mae_pp/22)})`;
    }
  }
  pickExpiry();
}

function rotate(x,y) {
  yaw += x;
  pitch = Math.max(.18,Math.min(.72,pitch+y));
  drawSurface();
}
mesh.onpointerdown = e => {
  mesh.setPointerCapture(e.pointerId);
  drag = e;
};
mesh.onpointermove = e => {
  if (!drag) return;
  rotate((e.clientX-drag.clientX)*.01,(e.clientY-drag.clientY)*.004);
  drag = e;
};
mesh.onlostpointercapture = () => drag=null;
mesh.onkeydown = e => {
  const step = {ArrowLeft:[-.15,0],ArrowRight:[.15,0],ArrowUp:[0,-.05],ArrowDown:[0,.05]}[e.key];
  if (step) {e.preventDefault();rotate(...step);}
};
smile.onpointermove = smile.onpointerdown = e => {
  const x = (e.offsetX-40)/(smile.clientWidth-60)*70-35;
  selected = Math.max(0,Math.min(70,Math.round(x+35)));
  drawSmile();
};
smile.onkeydown = e => {
  if (!["ArrowRight","ArrowLeft"].includes(e.key)) return;
  e.preventDefault();
  selected = Math.max(0,Math.min(70,selected+(e.key==="ArrowRight"?1:-1)));
  drawSmile();
};
el("reset").onclick = () => {yaw=.56;pitch=.40;drawSurface();};
el("calm").onclick = () => choose(0);
el("stress").onclick = () => choose(1);
expiry.onchange = pickExpiry;
function redraw() {drawSurface();drawSmile();}
matchMedia("(prefers-color-scheme: dark)").addEventListener("change",redraw);
window.onresize = redraw;
choose(1);
