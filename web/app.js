"use strict";

const el = id => document.getElementById(id);
const primary = JSON.parse(el("run").textContent);
const studies = [primary, ...(primary.benchmarks || [])];
const pageSize = 12;
let run, meta, dates, actual, models, raw, sites, network, names, T, datasetKey;
let firstSite = 0;
const titles = {neural: "Quantile network", gbm: "Gradient boosting", weekday: "8-week median", lag7: "Last week"};
const sources = {tehran: "Tehran · Historical data", nn5: "NN5 · UK ATMs, 1996–98", synthetic: "Synthetic benchmark", custom: "Custom panel"};
const keys = Object.keys(titles);
let model = "neural", page = "review", start = 0, site = 0, day = 0;
let adjusted = true;
const percent = v => v == null ? "—" : (v * 100).toFixed(1) + "%";
const compact = new Intl.NumberFormat("en-US", {
  notation:"compact", maximumFractionDigits:1, maximumSignificantDigits:3
});
const amount = x => compact.format(x);
const when = (s, year = true) => new Date(s + "T00:00:00Z").toLocaleDateString("en-US", {
  month:"short", day:"numeric", year:year ? "numeric" : undefined, timeZone:"UTC"
});
const number = n => n.toLocaleString("en-US");

function selectStudy(index) {
  run = studies[index];
  ({summary:meta, dates, actual, models, raw} = run);
  sites = meta.sites;
  network = sites.map((_,i) => i);
  names = meta.source === "tehran" ? ["Residential", "Business", "Shopping"] : sites;
  datasetKey = meta.source === "synthetic" ? "synthetic" + sites.length : meta.source;

  // Retain the chosen model, policy and week count. Reset date and location
  // because they refer to a different experiment after a switch.
  const weeksInDays = T === undefined ? dates.length : T - start;
  T = dates.length;
  start = Math.max(0, T - weeksInDays);
  site = firstSite = 0;
  day = T - 1;
  el("dataset").value = String(index);
  el("site").innerHTML = network.map(i =>
    `<option value="${i}">${names[i] === sites[i] ? sites[i] : sites[i] + " · " + names[i]}</option>`
  ).join("");
  el("site").value = "0";
  el("source").textContent = sources[meta.source] + "   /   ATM demand";
  el("foot").textContent = sources[meta.source] + "   ·   " + meta.sha256.slice(0, 10);
  showAudit();
  refresh();
}

function showAudit() {
  const audit = el("audit");
  audit.hidden = !run.etl;
  audit.open = false;
  el("auditHeadline").textContent = "";
  el("auditBody").innerHTML = "";
  if (!run.etl) return;
  const {audit:a, days, atms, etl_seconds, rows_per_second} = run.etl;
  el("auditHeadline").textContent =
    `${number(a.rows)} synthetic events → ${number(days * atms)} daily totals · View SQLite audit`;
  const items = [["Accepted",a.accepted],["Invalid",a.invalid],["Duplicates",a.duplicates],["Conflicting rows",a.conflicts]];
  el("auditBody").innerHTML = `<dl>${items.map(([label,value]) =>
    `<div><dt>${label}</dt><dd>${number(value)}</dd></div>`).join("")}</dl>
    <p>SQLite processed ${number(rows_per_second)} events per second in a local run lasting ${etl_seconds.toFixed(2)} seconds.
    All ${number(days * atms)} totals matched the generator’s checksum. The audit covers the full ${days} days.
    The forecast test covers the last ${T} days.</p>
    <p>The generator simulates weekday patterns, paydays and demand shocks. These results measure performance on that simulation. Evaluate historical accuracy separately on the Tehran panel.</p>`;
}

function band(m, t, i, calibrated = adjusted) {
  const q = models[m][t][i];
  if (calibrated) return q;
  const [lo, hi] = raw[m][t][i];
  return [lo, q[1], hi];
}

// Pool over ATM-days. Carry the denominators to avoid averaging percentages.
function scores(m, from, to, indices = network, calibrated = adjusted) {
  let error = 0, volume = 0, hits = 0, width = 0;
  for (let t = from; t < to; t++) {
    for (const i of indices) {
      const y = actual[t][i], [lo, mid, hi] = band(m, t, i, calibrated);
      error += Math.abs(y - mid);
      volume += y;
      width += hi - lo;
      hits += Number(y >= lo && y <= hi);
    }
  }
  const n = (to - from) * indices.length;
  return {wape: volume ? error / volume : null, coverage: hits/n, mae:error/n, width:width/n, hits, n};
}

function kpi(label, value, detail) {
  return `<div><span>${label}</span><b>${value}</b><p>${detail}</p></div>`;
}
function review() {
  const s = scores(model, start, T);
  el("kpis").innerHTML =
    kpi("Network WAPE", percent(s.wape), "Weighted absolute error") +
    kpi("Mean absolute error", amount(s.mae), "Per ATM per day") +
    kpi("Interval coverage", percent(s.coverage), `${s.hits} of ${s.n} inside · target 80%`) +
    kpi("Mean interval width", amount(s.width), adjusted ? "After calibration" : "Before calibration");
  el("legendBand").textContent = adjusted ? "80% target band" :
    model === "lag7" ? "Point only" : "Raw P10–P90";
  const values = keys.map(k => scores(k, start, T).wape);
  const max = Math.max(.001, ...values);
  el("choices").innerHTML = keys.map((k, j) => `
    <button class="choice" data-model="${k}" aria-pressed="${k === model}">
      <span class="row">${titles[k]}<strong>${percent(values[j])}</strong></span>
      <span class="track"><i style="width:${100 * values[j] / max}%"></i></span>
    </button>`).join("");
  const coverage = cal => percent(scores(model, start, T, network, cal).coverage);
  el("coverageNote").textContent = `Raw coverage ${coverage(false)} · Calibrated ${coverage(true)}. The median stays fixed.`;
  plot();
  matrix();
  const prior = scores(model, 0, T-28), recent = scores(model, T-28, T);
  const mean = arr => arr.flat().reduce((a,b) => a+b, 0) / (arr.length * sites.length);
  el("shift").innerHTML = `<b>First 22 weeks vs. final 4</b> &nbsp; Network WAPE changed from ${percent(prior.wape)} to ${percent(recent.wape)}. Average withdrawals per ATM went from ${amount(mean(actual.slice(0,-28)))} to ${amount(mean(actual.slice(-28)))} a day.`;
}

let graph;
function plot() {
  const box = el("chart");
  const width = Math.max(220, box.clientWidth);
  const left = 54, end = width - 12, bottom = 208, top = 16;
  const rows = dates.slice(start).map((_, j) => {
    const t = start + j, [lo, mid, hi] = band(model, t, site);
    return {y:actual[t][site], lo, mid, hi};
  });
  const peak = Math.max(...rows.map(r => Math.max(r.hi, r.y))) || 1;
  const unit = 10 ** Math.floor(Math.log10(peak / 4));
  const step = [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].find(v => v * unit >= peak / 4) * unit;
  const ymax = Math.ceil(peak / step) * step;
  const x = j => left + j * (end - left) / (rows.length - 1);
  const y = v => bottom - (bottom - top) * v / ymax;
  const points = key => rows.map((r, j) => `${x(j).toFixed(2)},${y(r[key]).toFixed(2)}`);
  const line = (key, color, size) =>
    `<polyline points="${points(key).join(" ")}" fill="none" stroke="${color}" stroke-width="${size}" stroke-linejoin="round" stroke-linecap="round"/>`;
  let svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} 248" aria-hidden="true" font-family="Arial, sans-serif" font-size="11" fill="#536b73">`;
  for (let v = 0; v <= ymax; v += step) {
    svg += `<path d="M${left} ${y(v)}H${end}" stroke="#e1e9e6"/>
      <text x="${left - 7}" y="${y(v)+4}" text-anchor="end">${v === 0 ? "0" : amount(v)}</text>`;
  }
  const count = Math.max(2, Math.floor((end-left)/95));
  for (let a = 0; a <= count; a++) {
    const j = Math.round(a * (rows.length - 1) / count);
    svg += `<text x="${x(j)}" y="232" text-anchor="${a === count ? "end" : "middle"}">${when(dates[start+j], false)}</text>`;
  }
  svg += `<polygon points="${points("lo").concat(points("hi").reverse()).join(" ")}" fill="#cfeee5"/>`;
  svg += line("mid", "#008d73", rows.length > 100 ? 1.7 : 2.3);
  svg += line("y", "#163442", rows.length > 100 ? 1.3 : 1.9);
  rows.forEach((r,j) => {
    if (r.y < r.lo || r.y > r.hi) svg += `<circle cx="${x(j)}" cy="${y(r.y)}" r="3" fill="#df613d" stroke="white" stroke-width=".8"/>`;
  });
  box.innerHTML = svg + '<g id="probe"></g></svg>';
  box.setAttribute("aria-valuemax", rows.length);
  graph = {x, y, left, end, rows};
  inspect(day);
}

function inspect(t) {
  day = Math.min(T-1, Math.max(start, t));
  const {x, y, rows} = graph;
  const j = day - start, r = rows[j];
  el("probe").innerHTML = `<path d="M${x(j)} 12V208" stroke="#65858c" stroke-dasharray="3 3"/>
    <circle cx="${x(j)}" cy="${y(r.y)}" r="4.5" stroke="white" stroke-width="2" fill="#163442"/>
    <circle cx="${x(j)}" cy="${y(r.mid)}" r="4.5" stroke="white" stroke-width="2" fill="#008d73"/>`;
  el("cursor").innerHTML = `<strong>${when(dates[day])}</strong>
    <span>Observed <strong>${amount(r.y)}</strong></span>
    <span>Median <strong>${amount(r.mid)}</strong></span>
    <span>Band <strong>${amount(r.lo)} – ${amount(r.hi)}</strong></span>`;
  el("chart").setAttribute("aria-valuenow", j+1);
  el("chart").setAttribute("aria-valuetext", el("cursor").textContent);
}

function matrix() {
  const weeks = (T - start) / 7;
  const colors = ["#dcf0e9", "#a5ded0", "#69bdad", "#f8d38c", "#ee9b5e", "#db643c"];
  let html = `<div class="heat" style="--n:${weeks}">`;
  const end = Math.min(firstSite + pageSize, sites.length);
  el("pager").hidden = sites.length <= pageSize;
  el("previous").disabled = firstSite === 0;
  el("next").disabled = end === sites.length;
  el("slice").textContent = `ATMs ${firstSite + 1}–${end} of ${sites.length}`;
  for (const i of network.slice(firstSite, end)) {
    html += `<button data-site="${i}">${names[i]}</button>`;
    for (let t = start; t < T; t += 7) {
      const w = scores(model, t, t+7, [i]).wape;
      const color = w == null ? "#e2e8e9" : colors[Math.min(5, Math.floor(w * 10))];
      const text = `${names[i]}, ${when(dates[t])} – ${when(dates[t+6])} · WAPE ${percent(w)}`;
      html += `<button class="cell" aria-label="${text}" title="${text}" data-site="${i}" data-day="${t+3}" style="--level:${color}"></button>`;
    }
    html += `<b>${percent(scores(model, start, T, [i]).wape)}</b>`;
  }
  el("heatmap").innerHTML = html + "</div>";
  el("weekNote").textContent = "Oldest to newest · Select a week to inspect its midpoint. Each colour spans 10 percentage points of WAPE, ending at 50% or more. Grey means zero volume. The right column covers the selected period.";
}

const RULE = 1.3;  // rule-of-thumb incumbent: trailing 28-day mean plus 30%
const ratio = () => Math.max(1, Number(el("ratio").value) || 1);
function allocations(m, t, fraction = Number(el("buffer").value) / 100) {
  const targets = m === "rule" ? run.trailing[t].map(x => x * RULE)
    : models[m][t].map(([,mid,high]) => mid + (high - mid) * fraction);
  const total = targets.reduce((a,b)=>a+b,0);
  return el("cap").checked && total > run.budget[t]
    ? targets.map(x => x * run.budget[t] / total) : targets;
}

function plan(m, indices, daily = null, fraction = undefined) {
  let full = 0, total = 0, short = 0, unused = 0;
  for (let t = start; t < T; t++) {
    const targets = daily ? daily[t] : allocations(m, t, fraction);
    for (const i of indices) {
      const target = targets[i];
      const delta = target - actual[t][i];
      total += target;
      full += Number(delta >= 0);
      short += Math.max(0, -delta);
      unused += Math.max(0, delta);
    }
  }
  const days = T - start;
  // Cost in units of one idle unit held for a day; a short unit costs ratio() times that.
  return {full, rate: full/(days*indices.length), total: total/days, short:short/days, unused:unused/days,
          cost: (short * ratio() + unused) / days};
}

function planner() {
  el("bufferLabel").textContent = el("buffer").value + "%";
  // Allocate once per day, sharing targets across the network and site rows.
  const daily = dates.map((_,t) => t < start ? null : allocations(model, t));
  const p = plan(model, network, daily);
  // Sweep the buffer for this model over the same weeks. In-sample by construction.
  const sweep = Array.from({length: 21}, (_, j) => [j * 5, plan(model, network, null, j / 20).cost]);
  const [bestBuffer, bestCost] = sweep.reduce((a, b) => b[1] < a[1] ? b : a);
  const q = ratio() / (ratio() + 1);
  el("ratioNote").textContent = `Critical ratio ${(q * 100).toFixed(1)}%: holding one more unit pays off while P(demand > target) exceeds ${(100 - q * 100).toFixed(1)}%.`;
  el("planStats").innerHTML =
    kpi("Fully covered", percent(p.rate), `${p.full} ATM-days covered`) +
    kpi("Set aside / day", amount(p.total), "All sites combined") +
    kpi("Shortfall / day", amount(p.short), "Below observed amount") +
    kpi("Unused / day", amount(p.unused), "Above observed amount") +
    kpi("Cost / day", amount(p.cost), `Idle-unit equivalents at ${ratio()}× shortfall cost`) +
    kpi("Lowest-cost buffer", bestBuffer + "%", `${amount(bestCost)} / day on these same weeks (in-sample)`);
  const row = s => `<td>${amount(s.total)}</td><td>${amount(s.short)}</td><td>${amount(s.unused)}</td><td>${amount(s.cost)}</td>`;
  const rule = plan("rule", network);
  el("policyRows").innerHTML = keys.map(k => {
    const s = k === model ? p : plan(k, network);
    return `<tr class="${k===model?"active":""}"><td><button data-model="${k}" aria-pressed="${k===model}">${titles[k]}</button></td><td>${percent(s.rate)}</td>${row(s)}</tr>`;
  }).join("") + `<tr class="rule"><td>28-day mean + 30% <small>(rule of thumb, no forecast)</small></td><td>${percent(rule.rate)}</td>${row(rule)}</tr>`;
  el("locations").textContent = titles[model] + " by location";
  el("siteRows").innerHTML = network.map(i => {
    const s = plan(model, [i], daily);
    return `<tr><td>${names[i]}</td><td>${s.full} / ${T-start}</td>${row(s)}</tr>`;
  }).join("");
}

function monitorHtml() {
  const m = meta.monitor, imp = meta.importance;
  if (!m || !imp) return "";
  const test = m.alarms.filter(a => a.period === "test");
  const list = test.length ? test.map(a => `${when(a.date)} (${a.direction})`).join(", ") : "none";
  return `<h3>Monitoring after deployment</h3>
    <p>A two-sided CUSUM tracks the network-wide signed error of the median once each day's withdrawals are known. Its reference mean and spread come from the calibration period only (k = ${m.k}, h = ${m.h}). Test alarms: ${list}. Calibration-period alarms: ${m.alarms.length - test.length}. An alarm is a prompt to review the model, not an automatic retrain.</p>
    <h3>What the network relies on</h3>
    <div class="scroll"><table><thead><tr><th>Input group (shuffled together)</th><th>Inputs</th><th>Test WAPE increase</th></tr></thead>
    <tbody>${imp.map(r => `<tr><td>${r.group}</td><td>${r.inputs}</td><td>+${(r.wape_increase * 100).toFixed(2)} pts</td></tr>`).join("")}</tbody></table></div>
    <p>Permutation importance: each group is shuffled across test ATM-days ten times while the others stay fixed. It measures reliance, not causal effect.</p>`;
}

function method() {
  const f = meta.fit;
  const counts = [f.lookback + f.train_days, f.validation_days, meta.calibration_days, meta.test_days];
  const colors = ["#153844", "#457780", "#67c4ae", "#f3aa67"];
  const source = meta.source === "tehran"
    ? 'The <a href="https://doi.org/10.1007/s42979-021-01000-0">published study</a> describes three Tehran locations. The <a href="https://github.com/af551515/Forecasting_ATM_Cash_Demand">source CSV</a> reports daily totals. We dropped the mean column and kept zero observations.'
    : meta.source === "nn5"
      ? `The <a href="https://doi.org/10.5281/zenodo.4656110">NN5 competition panel</a> (Crone, 2008; Monash archive, CC BY 4.0) records daily withdrawals at 111 UK cash machines. ${run.observed_only ? `${number(run.observed_only.excluded_site_days)} test ATM-days were missing upstream and were filled from earlier same-weekday values only. Scoring only observed days gives network WAPE ${percent(run.observed_only.models.neural.wape)} and gradient boosting ${percent(run.observed_only.models.gbm.wape)}.` : ""}`
      : meta.source === "synthetic"
      ? "These withdrawals are simulated. A deterministic event generator includes rejected, duplicated and conflicting records. The pipeline aggregates accepted events into daily totals."
      : "This report uses a custom daily panel. Check the source files for context.";
  el("study").innerHTML = `<h2>From observations to forecasts</h2>
    <p>${source}</p>
    <div class="timeline">${counts.map((n,i)=>`<i style="flex:${n};background:${colors[i]}"></i>`).join("")}</div>
    <p>${counts[0]} days of history and training · ${counts[1]} validation · ${counts[2]} calibration · ${counts[3]} test</p>
    <h3>One step ahead</h3>
    <p>The shared PyTorch network uses ${f.lookback} past days to adjust a same-weekday median. It estimates three quantiles with ${f.parameter_count.toLocaleString("en-US")} parameters. Validation began ${when(meta.validation_start)} and selected epoch ${f.best_epoch}. Weights stayed fixed after selection.</p>
    <p>Calibration began ${when(meta.calibration_start)}. Each day, the last 112 realized interval errors at each ATM adjust tomorrow’s band. The next observation enters the history only after its forecast. The test spans ${when(meta.test_start)} to ${when(meta.last)}.</p>`;
  const gains = meta.neural_vs.weekday;
  const pp = x => (x * 100).toFixed(2);
  el("results").innerHTML = `<h2>Full test · ${meta.test_site_days.toLocaleString("en-US")} ATM-days</h2>
    <div class="scroll"><table><thead><tr><th>Model</th><th>WAPE</th><th>Final 4 weeks</th><th>Raw coverage</th><th>Calibrated</th><th>Mean width</th></tr></thead>
    <tbody>${keys.map(k => {
      const s = meta.scores[k], q = s.adjusted;
      return `<tr><td>${titles[k]}</td><td>${percent(q.wape)}</td><td>${percent(s.last_28_days.wape)}</td><td>${percent(s.raw.coverage)}</td><td>${percent(q.coverage)}</td><td>${amount(q.width)}</td></tr>`;
    }).join("")}</tbody></table></div>
    <p>${gains.ci95 ? `WAPE difference (8-week median minus network) was ${pp(gains.wape_gain)} percentage points. The paired 95% bootstrap interval was ${pp(gains.ci95[0])} to ${pp(gains.ci95[1])} points, resampling 7-day blocks across all ATMs together. Demand shifts weaken the stationarity assumption, so treat this interval as descriptive.` : "WAPE is undefined for a period with zero volume."}</p>
    ${meta.neural_vs.gbm && meta.neural_vs.gbm.ci95 ? `<p>Gradient boosting sees the same 28 inputs, training days and validation window as the network, with one booster per quantile. Its WAPE minus the network's was ${pp(-meta.neural_vs.gbm.wape_gain)} points (95% interval ${pp(-meta.neural_vs.gbm.ci95[1])} to ${pp(-meta.neural_vs.gbm.ci95[0])}). An interval that spans zero means the learners are statistically tied and the gain over the median comes from the inputs.</p>` : ""}
    ${monitorHtml()}
    <p>The eight-week baseline uses empirical weekday quantiles. Last week repeats a single value seven days later. Its raw interval has zero width.</p>`;
}

function refresh() {
  const headings = {review:"Withdrawal forecasts", planner:"Cash planner", method:"How it works"};
  el("title").textContent = headings[page];
  el("ranges").hidden = page === "method";
  el("export").hidden = page === "method";
  el("dates").textContent = (page === "method" ? when(meta.first) : when(dates[start])) +
    " – " + when(meta.last) + "   ·   " + sites.length + " ATMs   ·   " +
    (page === "planner" ? "Simulated daily reset" : "Source units");
  document.querySelectorAll("[data-page]").forEach(button => {
    const selected = button.dataset.page === page;
    button.setAttribute("aria-pressed", selected);
    el(button.dataset.page).hidden = !selected;
  });
  document.querySelectorAll("[data-days]").forEach(b => b.setAttribute("aria-pressed", T-start === +b.dataset.days));
  if (page === "review") review();
  if (page === "planner") planner();
  if (page === "method") method();
}

function csv() {
  const planning = page === "planner";
  const rows = [["dataset","date","atm","model","actual","lower","median","upper","calibrated"]];
  if (planning) rows[0].push("buffer_percent","fleet_cap","target","shortfall","unused");
  for (let t = start; t < T; t++) {
    const targets = planning ? allocations(model, t) : null;
    for (const i of network) {
      const q = band(model, t, i, planning || adjusted);
      const row = [datasetKey,dates[t],sites[i],model,actual[t][i],...q,planning || adjusted];
      if (planning) {
        const target = targets[i], delta = target - actual[t][i];
        row.push(+el("buffer").value, el("cap").checked ? run.budget[t] : "",target, Math.max(0,-delta),Math.max(0,delta));
      }
      rows.push(row);
    }
  }
  return rows.map(r => r.join(",")).join("\r\n") + "\r\n";
}

el("export").onclick = () => {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([csv()], {type:"text/csv;charset=utf-8"}));
  link.download = `floatline-${datasetKey}-${page}-${model}.csv`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
};
document.addEventListener("click", event => {
  const b = event.target.closest("button");
  if (!b || b.id === "export") return;
  const d = b.dataset;
  if (d.step) {
    firstSite += Number(d.step) * pageSize;
    matrix();
    return;
  }
  if (d.page) page = d.page;
  if (d.days) start = T - Number(d.days);
  if (d.model) model = d.model;
  if (d.site !== undefined) {
    site = Number(d.site);
    el("site").value = site;
    if (d.day) day = Number(d.day);
    plot();
    el("chart").focus();
    return;
  }
  refresh();
  if (d.model) el(page === "review" ? "choices" : "policyRows").querySelector(`[data-model="${model}"]`).focus({preventScroll:true});
});
el("heatmap").addEventListener("mouseover", event => {
  if (event.target.title) el("weekNote").textContent = event.target.title;
});
el("chart").onpointermove = el("chart").onpointerdown = event => {
  const pos = event.clientX - el("chart").getBoundingClientRect().left;
  inspect(start + Math.round((pos - graph.left) * (T-start-1) / (graph.end - graph.left)));
};
el("chart").onkeydown = event => {
  const targets = {ArrowRight:day+1, ArrowLeft:day-1, Home:start, End:T-1};
  if (event.key in targets) {
    event.preventDefault();
    inspect(targets[event.key]);
  }
};
el("adjust").onchange = event => { adjusted = event.target.checked; review(); };
el("buffer").oninput = planner;
el("cap").onchange = planner;
el("ratio").oninput = planner;
el("site").onchange = event => {
  site = +event.target.value;
  firstSite = Math.floor(site / pageSize) * pageSize;
  plot();
  matrix();
};
window.addEventListener("resize", () => { if (page === "review") plot(); });
el("datasetLabel").hidden = studies.length === 1;
el("dataset").innerHTML = studies.map(({summary:s},i) =>
  `<option value="${i}">${{tehran: "Historical · 3 ATMs (Tehran)", nn5: "Historical · 111 ATMs (NN5, UK)"}[s.source] || `Synthetic · ${s.sites.length} ATMs`}</option>`
).join("");
el("dataset").onchange = event => selectStudy(+event.target.value);
selectStudy(0);
