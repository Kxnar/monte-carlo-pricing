"use strict";

const byId = id => document.getElementById(id);
const method = byId("method");
const labels = ["Score", "First move", "Cycles", "Survival"];
const explanations = [
  "The score multiplies the payoff by a weight from the first price move. More dates shorten that move and can make the weight very noisy.",
  "The first move is integrated over every value that would keep the path alive and in the money. Later moves are still simulated.",
  "Random cycles give the same distribution as integrating the first move. With 252 dates they used 6.10 normal draws plus 6.10 integer choices per sample on average, instead of 251 normal draws.",
  "One-step survival samples paths above the barrier, weights them by survival probabilities and integrates the last move. Each earlier date needs a truncated normal quantile."
];
const buttons = [];
let selected = 2;

function statistics(row, index) {
  const values = row.series[index];
  const wrong = values.filter(([g]) => g * row.gamma < 0).length;
  const covered = values.filter(([g, se]) => Math.abs(g - row.gamma) <= 1.96 * se).length;
  const rmse = Math.sqrt(values.reduce((sum, [g]) => sum + (g - row.gamma) ** 2, 0) / values.length);
  return {wrong, covered, rmse};
}

function selectCase(i) {
  selected = i;
  render();
}

function buildTable() {
  let body, tr;
  gammaStudy.forEach(({barrier, vol}, i) => {
    if (i % 12 === 0) body = byId("grid").createTBody();
    if (i % 4 === 0) {
      tr = body.insertRow();
      if (i % 12 === 0) {
        tr.className = "group";
        tr.innerHTML = `<th scope="rowgroup" rowspan="3">${barrier}</th>`;
      }
      tr.insertAdjacentHTML("beforeend", `<th scope="row">${vol}%</th>`);
    }
    const button = document.createElement("button");
    button.onclick = () => selectCase(i);
    button.onkeydown = event => {
      const move = {ArrowLeft:-1, ArrowRight:1, ArrowUp:-4, ArrowDown:4}[event.key];
      if (!move) return;
      event.preventDefault();
      const next = i + move;
      if (!buttons[next] || (Math.abs(move) === 1 && Math.floor(i/4) !== Math.floor(next/4))) return;
      selectCase(next);
      buttons[next].focus();
    };
    tr.insertCell().append(button);
    buttons.push(button);
  });
  labels.forEach((label, i) => {
    const tr = byId("scores").tBodies[0].insertRow();
    const button = document.createElement("button");
    button.className = "link";
    button.textContent = label;
    button.onclick = () => {
      method.selectedIndex = i;
      render();
    };
    tr.insertCell().append(button);
    for (let j = 0; j < 3; j++) tr.insertCell();
  });
}

function plot() {
  const svg = byId("intervals");
  const width = svg.clientWidth, height = svg.clientHeight;
  const row = gammaStudy[selected];
  const values = row.series[method.selectedIndex];
  const data = byId("lock").checked ? row.series.flat() : values;
  const lo = Math.min(0, row.gamma, ...data.map(([g, se]) => g - 1.96 * se));
  const hi = Math.max(0, row.gamma, ...data.map(([g, se]) => g + 1.96 * se));
  const step = (hi - lo) / 4, unit = 10 ** Math.floor(Math.log10(step));
  const tick = Math.ceil(step / unit) * unit;
  const bottom = Math.floor(lo / tick), top = Math.ceil(hi / tick);
  const left = 65, right = width - 10;
  const x = i => left + (i + .5) * (right - left) / values.length;
  const y = g => 14 + (top - g / tick) / (top - bottom) * (height - 45);
  const parts = [];
  for (let j = bottom; j <= top; j++) {
    const yy = y(j*tick);
    const text = j === 0 ? "0" : Number((j*tick).toPrecision(3));
    parts.push(`<path d="M${left} ${yy} H${right}" stroke="var(--${j ? "grid" : "soft"})" stroke-dasharray="${j ? "none" : "4 3"}"/>
      <text x="${left-6}" y="${yy+4}" text-anchor="end">${text}</text>`);
  }
  parts.push(`<path d="M${left} ${y(row.gamma)} H${right}" stroke="var(--blue)" stroke-width="2"/>`);
  values.forEach(([g, se], i) => {
    const xx = x(i), yy = y(g), wrong = g * row.gamma < 0;
    const marker = wrong ? `<path d="M${xx} ${yy-4} l4 4 -4 4 -4 -4Z"/>`
                         : `<circle cx="${xx}" cy="${yy}" r="3"/>`;
    parts.push(`<g fill="var(--${wrong ? "rust" : "ink"})">
      <title>Run ${i+1} · Gamma ${g.toPrecision(5)} · SE ${se.toPrecision(4)}</title>
      <path d="M${xx} ${y(g-1.96*se)} V${y(g+1.96*se)}" stroke="var(--${wrong ? "rust" : "soft"})"/>
      ${marker}</g>`);
  });
  for (const j of [1, 8, 16, 24, 32]) {
    parts.push(`<text x="${x(j-1)}" y="${height-9}" text-anchor="middle">${j}</text>`);
  }
  parts.push(`<text x="${left-6}" y="${height-9}" text-anchor="end">Run</text>`);
  svg.innerHTML = parts.join("");
}

function render() {
  const index = method.selectedIndex;
  const row = gammaStudy[selected];
  let total = 0;
  gammaStudy.forEach((item, i) => {
    const {wrong} = statistics(item, index);
    total += wrong;
    const button = buttons[i];
    button.textContent = wrong;
    button.setAttribute("aria-pressed", i === selected);
    button.tabIndex = i === selected ? 0 : -1;
    button.setAttribute("aria-label", `Barrier ${item.barrier}, volatility ${item.vol}%, ${item.dates} dates, ${wrong} wrong signs`);
    // The largest count in this frozen grid is 17. The two palettes
    // cross the accessible black/white text threshold at different values.
    const amount = 100 * wrong / 17;
    button.style.background = `color-mix(in srgb, var(--rust) ${amount}%, var(--control))`;
    button.style.color = `light-dark(${wrong < 15 ? "black" : "white"}, ${wrong < 10 ? "white" : "black"})`;
  });
  byId("total").textContent = `${total} / 1,152 wrong`;
  byId("contract").textContent = `Barrier ${row.barrier} · ${row.vol}% vol · ${row.dates} dates`;
  byId("reference").textContent = "Reference gamma " + row.gamma.toPrecision(5);
  byId("explanation").textContent = explanations[index];
  const {wrong, covered} = statistics(row, index);
  byId("cell").textContent = `${method.value} at barrier ${row.barrier}, ${row.vol}% volatility and ${row.dates} dates gave ${wrong} wrong signs in 32 runs. ${covered} intervals covered the reference.`;
  Array.from(byId("scores").tBodies[0].rows).forEach((tr, i) => {
    const stats = statistics(row, i);
    tr.classList.toggle("current", i === index);
    tr.querySelector("button").setAttribute("aria-pressed", i === index);
    tr.cells[1].textContent = stats.rmse.toPrecision(3);
    tr.cells[2].textContent = stats.wrong;
    tr.cells[3].textContent = stats.covered;
  });
  plot();
}

buildTable();
method.onchange = render;
byId("lock").onchange = plot;
window.addEventListener("resize", plot);
render();
