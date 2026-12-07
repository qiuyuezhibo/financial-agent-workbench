"use strict";

const $ = (id) => document.getElementById(id);
const all = (selector, root = document) => [...root.querySelectorAll(selector)];
const COLORS = ["#217e70", "#426b9c", "#8a63a1", "#b36a3d", "#749447", "#a65069"];
const PAGES = {
  workspace: ["Agent Workspace", "Review historical market evidence, forecasts, and the agent’s hedge proposal."],
  portfolio: ["Portfolio & Hedging", "Compare candidate hedges and apply a ratio to a historical holding period."],
  replay: ["Market Replay", "Step through historical decisions and daily portfolio marks."],
  evaluation: ["Evaluation", "Compare forecasting and hedging methods on paired out-of-sample experiments."],
};
const COST_FIELDS = {
  hedge_trade_bps: ["Hedge transaction cost (bp)", 0, 1000],
  long_trade_bps: ["Long transaction cost (bp)", 0, 1000],
  borrow_bps: ["Annual borrow fee (bp)", 0, 10000],
  financing_bps: ["Annual financing on collateral (bp)", -10000, 10000],
  additional_dividend_bps: ["Annual dividend surcharge (bp)", 0, 10000],
  collateral_fraction: ["Collateral / short notional", 0, 2],
  max_gross_exposure: ["Gross exposure at rebalance", 1, 2],
  risk_free_bps: ["Annual risk-free rate (bp)", -10000, 10000],
};
const PARTITIONS = {
  train_start: ["Training start", "2005-01-01"], train_end: ["Training end", "2015-12-31"],
  validation_start: ["Validation start", "2016-01-01"], validation_end: ["Validation end", "2018-12-31"],
  test_start: ["Test start", "2019-01-01"], test_end: ["Test end", "2025-12-31"],
};
const state = {
  page: "workspace", meta: null, datasets: [], snapshot: null, snapshotKey: "", windowRequest: 0,
  role: "hedging", marketChart: "index_level", review: null, proposalKey: "",
  costs: {}, split: null, seed: 42, gridStep: 0.1, current: 0, manual: 0, applied: null,
  report: null, evalChart: "cumulative_return",
  replay: {id: null, strategy: "", days: [], index: 0, playback: false, timer: null, version: 0},
};

const percentage = new Intl.NumberFormat("en", {style: "percent", minimumFractionDigits: 1, maximumFractionDigits: 2});
const compact = new Intl.NumberFormat("en", {maximumFractionDigits: 2});
const pct = (value) => Number.isFinite(value) ? percentage.format(value) : "—";
const num = (value) => Number.isFinite(value) ? compact.format(value) : "—";
const bp = (value) => Number.isFinite(value) ? `${num(value * 10000)} bp` : "—";

function element(tag, className, content) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (content !== undefined) node.textContent = content;
  return node;
}

function message(id, text) {
  const node = $(id);
  node.textContent = text || "";
  node.hidden = !text;
}

async function request(url, body) {
  const options = body === undefined ? {} : {method: "POST"};
  if (body instanceof FormData) options.body = body;
  else if (body !== undefined) {
    options.headers = {"Content-Type": "application/json"};
    options.body = JSON.stringify(body);
  }
  const response = await fetch(url, options);
  const payload = await response.json();
  if (!response.ok) {
    const detail = Array.isArray(payload.detail)
      ? payload.detail.map(({loc, msg}) => `${loc.slice(1).join(" ")} · ${msg}`).join(" ")
      : payload.detail;
    throw new Error(detail || "The local server could not complete the request.");
  }
  return payload;
}

async function withButton(button, label, task, onError) {
  const initial = button.textContent;
  button.dataset.running = "true";
  button.disabled = true;
  button.textContent = label;
  try {
    return await task();
  } catch (error) {
    onError(error.message);
    return undefined;
  } finally {
    delete button.dataset.running;
    button.textContent = initial;
    button.disabled = false;
    availability();
  }
}

function options(id, entries, chosen) {
  $(id).replaceChildren(...entries.map(([key, label]) => new Option(label, key, false, key === chosen)));
}

function toggleGroup(id, value) {
  all("button[data-chart]", $(id)).forEach((button) => {
    button.setAttribute("aria-pressed", String(button.dataset.chart === value));
  });
}

function plot(id, series, {percent = false, step = false, placeholder = "Waiting for historical observations.", height = 260} = {}) {
  const node = $(id);
  if (!series.some((line) => line.y.some(Number.isFinite)) || !window.Plotly) {
    if (node._fullLayout && window.Plotly) Plotly.purge(node);
    node.replaceChildren(element("div", "chart-placeholder", placeholder));
    return;
  }
  if (node.firstElementChild?.classList.contains("chart-placeholder")) node.replaceChildren();
  const traces = series.map((line, index) => ({
    type: "scatter", mode: line.x.length === 1 ? "markers" : "lines", name: line.name, x: line.x, y: line.y,
    line: {color: line.color || COLORS[index % COLORS.length], width: 2, shape: step ? "hv" : "linear", dash: line.dash},
    marker: {color: line.color || COLORS[index % COLORS.length], size: 7},
    connectgaps: false, hovertemplate: percent ? "%{y:.2%}" : "%{y:.3f}",
  }));
  const grid = "#e8eff1";
  Plotly.react(node, traces, {
    height, margin: {t: 12, b: series.length > 1 ? 63 : 37, l: 55, r: 18},
    paper_bgcolor: "#fff", plot_bgcolor: "#fff", font: {family: "Segoe UI, system-ui, sans-serif", color: "#5b737c", size: 11},
    hovermode: "x unified", hoverlabel: {bgcolor: "#f4faf8", bordercolor: "#cfe2dd"},
    showlegend: traces.length > 1, legend: {orientation: "h", x: 0, y: -.16},
    xaxis: {type: "date", gridcolor: grid, linecolor: grid, tickformat: "%b %d\n%Y", hoverformat: "%d %b %Y"},
    yaxis: {gridcolor: grid, zerolinecolor: "#cddfdf", tickformat: percent ? ".1%" : "~g", rangemode: step ? "tozero" : "normal"},
  }, {responsive: true, displayModeBar: false, scrollZoom: false}).catch(() => {
    node.replaceChildren(element("div", "chart-placeholder", "The local chart could not render."));
  });
}

function table(container, headings, rows, highlighted = -1) {
  const root = typeof container === "string" ? $(container) : container;
  const grid = document.createElement("table");
  const heading = grid.createTHead().insertRow();
  headings.forEach((text) => {
    const cell = element("th", "", text);
    cell.scope = "col";
    heading.append(cell);
  });
  const body = grid.createTBody();
  rows.forEach((values, index) => {
    const row = body.insertRow();
    if (index === highlighted) row.className = "chosen";
    values.forEach((value) => { row.insertCell().textContent = value ?? "—"; });
  });
  root.replaceChildren(grid);
}

function dataset() {
  return state.datasets.find((entry) => entry.id === $("dataset").value);
}

function selectedBasket() {
  return all("input:checked", $("basket-options")).map((input) => input.value);
}

function config() {
  if (!dataset()) throw new Error("Import or select a dataset first.");
  const symbols = selectedBasket();
  if (!symbols.length) throw new Error("Select at least one long instrument.");
  return {
    dataset: dataset().id, symbols, benchmark: $("benchmark").value, costs: state.costs,
    grid_step: state.gridStep, split: state.split, seed: state.seed,
  };
}

function snapshotBody() {
  return {
    ...config(), as_of: $("decision-date").value || null, chart_start: $("chart-start").value || null,
    focus: $("focus").value || null, forecast_model: $("forecast-model").value, current_ratio: state.current,
  };
}

function safeSnapshotKey() {
  return dataset() && selectedBasket().length ? JSON.stringify(snapshotBody()) : "";
}

function availability() {
  const current = dataset();
  all(".data-action").forEach((button) => { button.disabled = !current || Boolean(button.dataset.running); });
  ["focus", "chart-start", "decision-date"].forEach((key) => $(key).disabled = !current);
  $("benchmark").disabled = !current || current.kind === "french";
  $("apply-proposal").disabled = Boolean($("apply-proposal").dataset.running) ||
    !state.review || state.proposalKey !== safeSnapshotKey();
  $("ratio-slider").disabled = !state.snapshot?.candidates.length;
}

function setDataset(id) {
  const choice = state.datasets.find((entry) => entry.id === id) || state.datasets[0];
  options("dataset", state.datasets.length ? state.datasets.map((entry) => [entry.id, entry.label]) : [["", "No dataset imported"]], choice?.id);
  $("no-dataset").hidden = Boolean(choice);
  state.snapshot = null;
  state.snapshotKey = "";
  state.review = null;
  state.applied = null;
  state.current = 0;
  state.manual = 0;
  for (const id of ["forecast-return", "forecast-volatility", "portfolio-beta", "proposed-ratio"]) {
    $(id).textContent = "—";
  }
  $("forecast-interval").textContent = $("forecast-vol-interval").textContent = "Benchmark forecast";
  $("scope-note").textContent = "Trading dates and evidence appear after the window loads.";
  $("allocation").replaceChildren(element("p", "empty", "Load a portfolio to see its weights."));
  $("risk-delta").replaceChildren();
  $("candidates").replaceChildren(element("p", "empty", "A complete 60-session history is needed to compare ratios."));
  renderMarket();
  renderHold();
  renderReview();
  message("portfolio-message", "");
  $("decision-date").value = "";
  $("chart-start").value = "";
  $("data-mode").className = `tag ${choice?.kind === "synthetic" ? "synthetic" : "mode"}`;
  $("data-mode").replaceChildren(element("span", "dot"), document.createTextNode(
    choice?.kind === "synthetic" ? "Synthetic fixture" : choice?.kind === "french" ? "French return series" : choice ? "Historical prices" : "Local data"
  ));
  if (!choice) {
    options("benchmark", [["", "—"]]);
    options("focus", [["", "—"]]);
    $("basket-options").replaceChildren(element("p", "empty", "Import a dataset first."));
    availability();
    return;
  }
  options("benchmark", choice.symbols.map((symbol) => [symbol, symbol]), choice.benchmark);
  options("focus", choice.symbols.map((symbol) => [symbol, symbol]), choice.benchmark);
  setBasket(choice.default_symbols);
  availability();
}

function checkBox(name, label, checked) {
  const field = element("label", "check");
  const input = element("input");
  input.type = "checkbox";
  input.value = name;
  input.checked = checked;
  field.append(input, document.createTextNode(label));
  return field;
}

function setBasket(selected) {
  const labels = dataset().symbols.filter((symbol) => symbol !== $("benchmark").value);
  $("basket-options").replaceChildren(...labels.map((symbol) => checkBox(symbol, symbol, selected.includes(symbol))));
  basketLabel();
}

function basketLabel() {
  const picked = selectedBasket();
  $("basket-summary").textContent = picked.length === 1 ? picked[0] : `${picked.length} instruments`;
}

async function loadCatalog(preferred) {
  const response = await request("/api/datasets");
  state.datasets = response.datasets;
  setDataset(preferred || sessionStorage.getItem("finance-workbench.dataset"));
  if (dataset()) await refreshSnapshot();
}

function renderAgents() {
  const glyphs = {forecasting: "⌁", portfolio: "▥", hedging: "◇"};
  $("agent-picker").replaceChildren(...state.meta.agents.map((agent) => {
    const node = element("button", "agent-card");
    node.type = "button";
    node.setAttribute("aria-pressed", String(agent.id === state.role));
    const icon = element("span", `agent-avatar ${agent.id}`, glyphs[agent.id]);
    icon.setAttribute("aria-hidden", "true");
    const text = element("span");
    text.append(element("strong", "", agent.name), element("small", "", agent.description));
    node.append(icon, text);
    node.addEventListener("click", () => {
      state.role = agent.id;
      $("eval-agent").value = agent.id;
      renderAgents();
      renderReview();
    });
    return node;
  }));
  $("agent-active").textContent = state.meta.agents.find(({id}) => id === state.role).name;
}

function renderMarket() {
  const history = state.snapshot?.history;
  const kind = state.marketChart;
  const title = {index_level: "Growth of 100", returns: "Daily return", rolling_vol: "20-session volatility"}[kind];
  $("chart-caption").textContent = history
    ? `${kind === "rolling_vol" ? state.snapshot.benchmark : history.focus} · ${title} · through ${state.snapshot.as_of}`
    : "Import data to view past market movements.";
  plot("market-chart", history ? [{x: history.dates, y: history[kind], name: history.focus}] : [],
       {percent: kind !== "index_level", placeholder: "Import a market dataset to populate this chart."});
}

function renderSnapshot() {
  const view = state.snapshot;
  if (!view) return;
  const forecast = view.forecast;
  $("forecast-return").textContent = pct(forecast?.return);
  $("forecast-volatility").textContent = pct(forecast?.volatility);
  $("portfolio-beta").textContent = num(view.beta);
  const interval = (values) => `${pct(values[0])} to ${pct(values[1])} · 90% band`;
  $("forecast-interval").textContent = forecast ? interval(forecast.return_interval) : "Forecast unavailable";
  $("forecast-vol-interval").textContent = forecast ? interval(forecast.volatility_interval) : "Forecast unavailable";
  $("forecast-return").parentElement.title = view.forecast_note || "";
  $("scope-note").textContent = `${view.execution} · ${view.split?.mode || "Historical inspection"}`;
  renderMarket();
  renderPortfolio();
}

async function refreshSnapshot({preserve = false} = {}) {
  if (!dataset()) return;
  const seq = ++state.windowRequest;
  const body = snapshotBody();
  message("global-error", "");
  const view = await request("/api/snapshot", body);
  if (seq !== state.windowRequest || dataset()?.id !== view.dataset.id) return;
  state.snapshot = view;
  $("decision-date").value = view.as_of;
  const chartStart = $("chart-start");
  const date = $("decision-date");
  chartStart.min = date.min = view.common_coverage.start;
  chartStart.max = view.as_of;
  date.max = view.common_coverage.end;
  state.snapshotKey = safeSnapshotKey();
  if (!preserve) {
    state.review = null;
    state.applied = null;
    renderReview();
  }
  state.manual = view.action_space.reduce((nearest, ratio) => Math.abs(ratio - state.manual) < Math.abs(nearest - state.manual) ? ratio : nearest, 0);
  sessionStorage.setItem("finance-workbench.dataset", view.dataset.id);
  renderSnapshot();
  availability();
}

function showReview(target, review) {
  if (!review) {
    target.replaceChildren(element("p", "empty", "The review will use evidence available through the selected session close."));
    return;
  }
  const outcome = review.decision;
  const badges = element("div", "badges");
  badges.append(element("span", "tag mode", `${outcome.predicted_market_condition} market`),
                element("span", "tag", `${outcome.risk_level} risk`),
                element("span", "tag", `${review.backend_used}${review.cached ? " · cached" : ""}`));
  const details = element("details");
  details.append(element("summary", "", "Expected limitations"));
  const list = element("ul");
  outcome.expected_limitations.forEach((line) => list.append(element("li", "", line)));
  details.append(list);
  target.replaceChildren(element("h3", "", `Proposed hedge ${pct(outcome.proposed_hedge_ratio)}`), badges,
    element("p", "", outcome.decision_rationale),
    element("p", "muted", `Evidence ${outcome.evidence_ids.join(" · ")}`), details);
  if (review.selected_candidate) {
    const candidate = review.selected_candidate;
    details.before(element("p", "muted",
      `5-session estimate · volatility ${pct(candidate.estimated_volatility)} · CVaR ${pct(candidate.cvar_95)} · trade ${bp(candidate.estimated_transaction_cost)}`));
  }
  if (review.fallback) target.append(element("p", "notice warning", `Rules fallback. ${review.fallback}`));
}

function logTools(id, calls) {
  const node = $(id);
  node.replaceChildren();
  if (!calls.length) {
    node.append(element("p", "empty", "Tool records appear after a decision."));
    return;
  }
  for (const call of calls) {
    const entry = element("details", "tool-entry");
    const title = element("summary");
    title.append(element("code", "", call.tool), element("span", "", call.alias));
    entry.append(title);
    entry.addEventListener("toggle", () => {
      if (entry.open && entry.childElementCount === 1) {
        entry.append(element("pre", "", JSON.stringify(call, null, 2)));
      }
    });
    node.append(entry);
  }
}

function renderReview() {
  const result = state.review?.review.agent === state.role ? state.review : null;
  showReview($("review-result"), result?.review);
  logTools("workspace-tools", result?.tool_calls || []);
  $("tool-count").textContent = `${result?.tool_calls.length || 0} calls`;
}

async function runReview(role, question) {
  if (state.snapshotKey !== safeSnapshotKey()) await refreshSnapshot();
  const body = snapshotBody();
  const key = JSON.stringify(body);
  const result = await request("/api/review", {...body, agent: role, backend: $("backend").value, question});
  if (key !== safeSnapshotKey()) return;
  state.review = result;
  state.proposalKey = key;
  renderReview();
  renderPortfolio();
  availability();
}

function renderPortfolio() {
  const view = state.snapshot;
  if (!view) return;
  $("allocation-beta").textContent = `β ${num(view.beta)}`;
  $("allocation").replaceChildren(...view.positions.map(({symbol, weight}) => {
    const row = element("div", "allocation-row");
    const bar = element("div", "weight-track");
    const fill = element("i");
    fill.style.width = `${100 * weight}%`;
    bar.append(fill);
    row.append(element("strong", "", symbol), bar, element("span", "", pct(weight)));
    return row;
  }));
  const grid = view.action_space;
  $("current-ratio").textContent = pct(view.current_ratio);
  $("proposed-ratio").textContent = pct(state.review?.review.decision.proposed_hedge_ratio);
  const slider = $("ratio-slider");
  slider.max = String(grid.length - 1);
  slider.value = String(Math.max(0, grid.indexOf(state.manual)));
  $("ratio-maximum").textContent = pct(grid.at(-1));
  renderCandidates();
  renderHold();
}

function renderCandidates() {
  const view = state.snapshot;
  if (!view) return;
  $("manual-ratio").textContent = pct(state.manual);
  $("ratio-slider").setAttribute("aria-valuetext", pct(state.manual));
  const rows = view.candidates;
  if (!rows.length) {
    $("risk-delta").replaceChildren();
    $("candidates").replaceChildren(element("p", "empty", "A complete 60-session history is needed to compare ratios."));
    return;
  }
  $("candidate-mode").textContent = view.forecast
    ? "Forecast-conditioned estimates over five sessions, net of estimated costs."
    : "Trailing historical scenarios over five sessions, net of estimated costs.";
  const zero = rows[0], current = rows.find(({ratio}) => ratio === state.manual) || zero;
  $("risk-delta").replaceChildren(
    element("span", "", `Volatility ${pct(zero.estimated_volatility)} → ${pct(current.estimated_volatility)}`),
    element("span", "", `CVaR ${pct(zero.cvar_95)} → ${pct(current.cvar_95)}`));
  table("candidates", ["Hedge", "Mean return", "Volatility", "VaR 95%", "CVaR 95%", "Trade cost", "Carry", "Gross"],
    rows.map((row) => [pct(row.ratio), pct(row.estimated_return), pct(row.estimated_volatility), pct(row.var_95),
      pct(row.cvar_95), bp(row.estimated_transaction_cost), bp(row.estimated_carry), `${num(row.gross_exposure)}×`]),
    rows.indexOf(current));
}

function renderHold() {
  const apply = state.applied;
  const period = apply?.period;
  $("hold-caption").textContent = period
    ? `${period.execution_date} to ${period.label_end} · standalone hold starting with a flat overlay`
    : apply ? "The ratio was recorded. The archive ends before the full holding period."
      : "Apply a ratio to compare the next complete historical hold against the unhedged control.";
  const series = period ? Object.entries(apply.realized).map(([key, rows]) => ({
    name: key === "applied" ? `Applied ${pct(apply.ratio)}` : "No hedge",
    x: [period.execution_date, ...rows.map(({date}) => date)], y: [0, ...rows.map(({cumulative_return}) => cumulative_return)],
  })) : [];
  plot("hold-chart", series, {percent: true, placeholder: "No realised holding period selected."});
}

async function applyRatio(proposal) {
  if (state.snapshotKey !== safeSnapshotKey()) await refreshSnapshot();
  const selection = proposal ? {proposal: state.review?.review.id} : {ratio: state.manual};
  const result = await request("/api/portfolio/apply", {...snapshotBody(), ...selection});
  state.current = result.ratio;
  state.manual = result.ratio;
  state.applied = result;
  await refreshSnapshot({preserve: true});
  message("portfolio-message", `Recorded ${pct(result.ratio)} for offline analysis.`);
}

function renderProvenance() {
  const source = dataset();
  if (!source) return;
  $("provenance-range").textContent = `${source.kind_label} · ${source.coverage.start} to ${source.coverage.end}`;
  const body = $("provenance-body");
  body.replaceChildren(element("p", "", source.source),
    element("p", "muted", `Source download ${source.download_date || "unknown"} · imported ${source.imported_at.slice(0, 10)} UTC`));
  const versions = element("div", "stack tight");
  for (const file of source.files) {
    const row = element("div", "provenance-file");
    row.append(element("strong", "", file.source_file), element("div", "muted", file.role), element("code", "", `SHA-256 ${file.sha256}`));
    versions.append(row);
  }
  const normalized = element("div", "provenance-file");
  normalized.append(element("strong", "", "Normalised observations"), element("code", "", `SHA-256 ${source.normalized_sha256}`));
  body.append(versions, normalized, element("p", "muted", "Coverage by instrument"));
  const coverage = element("div", "table-wrap");
  body.append(coverage);
  table(coverage, ["Series", "From", "Through", "Sessions"], Object.entries(source.series).map(([symbol, span]) =>
    [symbol, span.start, span.end, span.observations]));
  $("provenance-dialog").showModal();
}

function progress(id, status, failed = false) {
  const node = $(id);
  node.hidden = false;
  node.classList.toggle("failed", failed);
  node.replaceChildren(element("div", "", status.stage));
  if (status.total > 1 && !failed) {
    const bar = element("progress");
    bar.max = status.total;
    bar.value = status.done;
    bar.setAttribute("aria-label", status.stage);
    node.append(bar);
  }
}

async function runExperiment(body, progressId) {
  progress(progressId, {stage: "Submitting experiment"});
  const {id} = await request("/api/experiments", body);
  while (true) {
    const status = await request(`/api/experiments/${id}`);
    if (status.status === "failed") throw new Error(status.detail);
    if (status.status === "complete") {
      progress(progressId, {stage: "Complete"});
      return id;
    }
    progress(progressId, status);
    await new Promise((resolve) => setTimeout(resolve, 650));
  }
}

function renderEvaluationCharts() {
  const report = state.report;
  if (!report) return;
  const field = state.evalChart;
  const lines = Object.entries(report.daily).map(([key, rows], index) => {
    const marks = field === "hedge" ? report.hedges[key] : rows;
    return {name: state.meta.strategies[key], x: marks.map((mark) => mark.date),
      y: marks.map((mark) => field === "hedge" ? mark.ratio : mark[field]), color: COLORS[index % COLORS.length]};
  });
  plot("evaluation-chart", lines, {percent: true, step: field === "hedge", height: 330});
  const chosen = $("forecast-filter").value;
  const rows = report.forecasts.filter(({model}) => model === chosen);
  const x = rows.map(({as_of}) => as_of);
  plot("forecast-chart", [
    {name: "Predicted return", x, y: rows.map(({predicted_return}) => predicted_return)},
    {name: "Realised return", x, y: rows.map(({actual_return}) => actual_return), color: "#7b668e", dash: "dot"},
  ], {percent: true});
}

function renderReport(report) {
  state.report = report;
  $("evaluation-results").hidden = false;
  const period = report.actual_period;
  $("eval-summary").textContent = `${report.dataset.kind_label} · ${period.first_execution} to ${period.last_mark} · ${period.holding_periods} complete holds`;
  $("export-json").href = `/api/experiments/${report.id}/export/json`;
  $("export-csv").href = `/api/experiments/${report.id}/export/csv`;
  const fallbacks = report.agent_metrics.filter(({fallback_frequency}) => fallback_frequency > 0);
  message("eval-fallback", fallbacks.length
    ? `Rules fallbacks · ${fallbacks.map((row) => `${state.meta.strategies[row.strategy]} ${pct(row.fallback_frequency)}`).join(" · ")}` : "");
  const name = ({strategy}) => state.meta.strategies[strategy];
  table("performance", ["Strategy", "Total return", "Annual return", "Annual vol", "Sharpe", "Sortino", "Drawdown",
    "VaR 95%", "CVaR 95%", "Hedge effect", "Turnover", "Trade cost", "Total cost"],
  report.metrics.map((row) => [name(row), pct(row.cumulative_return), pct(row.annualized_return),
    pct(row.annualized_volatility), num(row.sharpe), num(row.sortino), pct(row.max_drawdown), pct(row.var_95), pct(row.cvar_95),
    pct(row.hedging_effectiveness), num(row.turnover), bp(row.transaction_cost), bp(row.total_cost)]));
  table("conditions", ["Condition", "Strategy", "Sessions", "Total return", "Annual vol", "Drawdown", "CVaR 95%", "Hedge effect"],
    report.market_conditions.map((row) => [row.condition, name(row), row.sessions, pct(row.cumulative_return),
      pct(row.annualized_volatility), pct(row.max_drawdown), pct(row.cvar_95), pct(row.hedging_effectiveness)]));
  table("forecast-metrics", ["Model", "Holds", "Return MAE", "Return RMSE", "Direction", "Volatility MAE", "Volatility RMSE", "Return band coverage"],
    report.forecast_metrics.map((row) => [state.meta.models[row.model], row.count, pct(row.return_mae), pct(row.return_rmse),
      pct(row.return_directional_accuracy), pct(row.volatility_mae), pct(row.volatility_rmse), pct(row.return_interval_coverage)]));
  table("agent-metrics", ["Strategy", "Decisions", "Valid", "Evidence consistency", "Fallbacks", "Live inference", "Cache hits"],
    report.agent_metrics.map((row) => [name(row), row.count, pct(row.valid_decision_rate), pct(row.evidence_consistency),
      pct(row.fallback_frequency), Number.isFinite(row.mean_inference_ms) ? `${num(row.mean_inference_ms)} ms` : "—", row.cache_hits]));
  options("forecast-filter", report.forecast_metrics.map(({model}) => [model, state.meta.models[model]]), report.configuration.policy_model);
  renderEvaluationCharts();
}

function pauseReplay() {
  const replay = state.replay;
  replay.playback = false;
  clearTimeout(replay.timer);
  $("play").disabled = !replay.days.length;
  $("pause").disabled = true;
}

function renderReplay(view) {
  $("replay-results").hidden = false;
  $("replay-date").textContent = view.as_of;
  $("replay-label").textContent = `${view.dataset_label} · ${state.meta.strategies[view.strategy]}`;
  const history = view.history;
  plot("replay-market", [{name: history.focus, x: history.dates, y: history.index_level}], {height: 208});
  plot("replay-vol", [{name: "Volatility", x: history.dates, y: history.rolling_vol, color: COLORS[1]}], {percent: true, height: 208});
  const dates = view.rows.map(({date}) => date);
  const marks = view.rows.map(({nav}) => nav);
  if (dates.length) { dates.unshift(view.rows[0].entry_mark); marks.unshift(1); }
  plot("replay-nav", [{name: "Portfolio NAV", x: dates, y: marks}],
    {height: 208, placeholder: "NAV appears after the first holding interval closes."});
  plot("replay-hedge", [{name: "Short ratio", x: view.hedges.map(({date}) => date), y: view.hedges.map(({ratio}) => ratio), color: COLORS[2]}],
    {percent: true, step: true, height: 208, placeholder: "The first hedge has yet to execute."});
  const decisions = element("div", "decision-list");
  for (const row of [...view.decisions].reverse()) {
    const pick = element("button", `decision-row${row === view.decisions.at(-1) ? " active" : ""}`);
    pick.type = "button";
    pick.append(element("strong", "", row.as_of), element("span", "", row.fallback ? "Rules fallback" : row.backend_used),
      element("strong", "", pct(row.decision.proposed_hedge_ratio)));
    pick.addEventListener("click", () => { pauseReplay(); jumpReplay(row.as_of); });
    decisions.append(pick);
  }
  const latest = view.decisions.at(-1);
  if (latest) decisions.append(element("p", "decision-description", latest.decision.decision_rationale));
  $("replay-decisions").replaceChildren(decisions);
  logTools("replay-tools", view.tool_calls);
}

async function loadReplay(day) {
  const replay = state.replay;
  if (!replay.id) return;
  const current = ++replay.version;
  const suffix = day ? `&as_of=${encodeURIComponent(day)}` : "";
  const view = await request(`/api/experiments/${replay.id}/replay?strategy=${encodeURIComponent(replay.strategy)}${suffix}`);
  if (current !== replay.version) return;
  replay.days = view.timeline;
  replay.index = view.timeline.indexOf(view.as_of);
  $("timeline").max = String(view.timeline.length - 1);
  $("timeline").value = String(replay.index);
  $("timeline").setAttribute("aria-valuetext", view.as_of);
  $("jump").min = view.timeline[0];
  $("jump").max = view.timeline.at(-1);
  $("jump").value = view.as_of;
  $("play").disabled = replay.playback;
  $("pause").disabled = !replay.playback;
  renderReplay(view);
}

function jumpReplay(day) {
  loadReplay(day).catch((error) => progress("replay-progress", {stage: error.message}, true));
}

async function playReplay() {
  const replay = state.replay;
  if (!replay.days.length) return;
  replay.playback = true;
  $("play").disabled = true;
  $("pause").disabled = false;
  if (replay.index >= replay.days.length - 1) await loadReplay(replay.days[0]);
  async function step() {
    if (!replay.playback) return;
    if (replay.index >= replay.days.length - 1) { pauseReplay(); return; }
    await loadReplay(replay.days[replay.index + 1]);
    if (replay.playback) replay.timer = setTimeout(() => step().catch(replayFailure), 650 / Number($("speed").value));
  }
  await step();
}

function replayFailure(error) {
  pauseReplay();
  progress("replay-progress", {stage: error.message}, true);
}

function showPage(page, updateHash = false) {
  if (!PAGES[page]) page = "workspace";
  state.page = page;
  if (page !== "replay") pauseReplay();
  for (const key of Object.keys(PAGES)) $(key).hidden = key !== page;
  for (const link of all("nav a[data-page]")) {
    if (link.dataset.page === page) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  $("page-title").textContent = $("breadcrumb").textContent = PAGES[page][0];
  $("page-intro").textContent = PAGES[page][1];
  if (updateHash) {
    history.pushState(null, "", `#${page}`);
    window.scrollTo(0, 0);
  }
  if (page === "workspace") renderMarket();
  if (page === "portfolio") renderPortfolio();
  if (page === "evaluation") renderEvaluationCharts();
  if (page === "replay" && state.replay.id) jumpReplay(state.replay.days[state.replay.index]);
}

function inputField(container, id, label, type, value, attrs = {}) {
  const field = element("label", "field");
  const input = element("input");
  input.id = id;
  input.type = type;
  input.value = value;
  Object.entries(attrs).forEach(([key, setting]) => input.setAttribute(key, setting));
  field.append(element("span", "", label), input);
  container.append(field);
}

function renderSettings() {
  const costs = $("cost-inputs");
  const partitions = $("partition-inputs");
  costs.replaceChildren();
  partitions.replaceChildren();
  for (const [key, [label, min, max]] of Object.entries(COST_FIELDS)) {
    inputField(costs, `cost-${key}`, label, "number", state.costs[key], {min, max, step: ".01", required: ""});
  }
  for (const [key, [label, fallback]] of Object.entries(PARTITIONS)) {
    inputField(partitions, `split-${key}`, label, "date", state.split?.[key] || fallback);
  }
  $("custom-split").checked = Boolean(state.split);
  partitions.hidden = !state.split;
  $("grid-step").value = String(state.gridStep).replace(/^0/, "");
  $("seed").value = state.seed;
  message("settings-error", "");
  $("settings-dialog").showModal();
}

async function saveSettings() {
  const requestedSplit = $("custom-split").checked
    ? Object.fromEntries(Object.keys(PARTITIONS).map((key) => [key, $(`split-${key}`).value])) : null;
  if (requestedSplit) {
    const dates = Object.values(requestedSplit);
    if (!dates.every((value, index) => value && (!index || dates[index - 1] < value))) {
      throw new Error("Choose six ordered dates for separate training, validation, and test periods.");
    }
  }
  const previous = {costs: state.costs, split: state.split, seed: state.seed, gridStep: state.gridStep};
  state.costs = Object.fromEntries(Object.keys(COST_FIELDS).map((key) => [key, Number($(`cost-${key}`).value)]));
  state.split = requestedSplit;
  state.seed = Number($("seed").value);
  state.gridStep = Number($("grid-step").value);
  try {
    if (dataset()) await refreshSnapshot();
  } catch (error) {
    Object.assign(state, previous);
    throw error;
  }
  $("settings-dialog").close();
}

function bind() {
  all("nav a[data-page], .brand").forEach((link) => link.addEventListener("click", (event) => {
    event.preventDefault();
    showPage(link.dataset.page || "workspace", true);
  }));
  window.addEventListener("hashchange", () => showPage(location.hash.slice(1)));
  all(".dialog-close").forEach((button) => button.addEventListener("click", () => button.closest("dialog").close()));
  $("import-open").addEventListener("click", () => $("import-dialog").showModal());
  ["settings-open", "eval-settings"].forEach((id) => $(id).addEventListener("click", renderSettings));
  $("provenance-open").addEventListener("click", renderProvenance);
  $("custom-split").addEventListener("change", () => { $("partition-inputs").hidden = !$("custom-split").checked; });
  $("settings-form").addEventListener("submit", (event) => {
    event.preventDefault();
    saveSettings().catch((error) => message("settings-error", error.message));
  });
  $("import-type").addEventListener("change", () => {
    all("[data-import]").forEach((form) => { form.hidden = form.dataset.import !== $("import-type").value; });
    message("import-error", "");
  });
  all("[data-import]").forEach((form) => form.addEventListener("submit", (event) => {
    event.preventDefault();
    message("import-error", "");
    const data = new FormData(form);
    let body = data;
    if (form.dataset.import === "yahoo") {
      body = Object.fromEntries(data);
      body.symbols = body.symbols.split(",").filter((item) => item.trim());
    }
    withButton(event.submitter, "Importing…", async () => {
      const selected = await request(`/api/data/${form.dataset.import}`, body);
      $("import-dialog").close();
      await loadCatalog(selected.id).catch((error) => message("global-error", error.message));
    }, (error) => message("import-error", error));
  }));
  $("fixture").addEventListener("click", (event) => withButton(event.currentTarget, "Generating…", async () => {
    const fixture = await request("/api/data/fixture", {});
    await loadCatalog(fixture.id);
  }, (error) => message("global-error", error)));
  $("dataset").addEventListener("change", () => {
    state.windowRequest += 1;
    setDataset($("dataset").value);
    renderReview();
    refreshSnapshot().catch((error) => message("global-error", error.message));
  });
  $("benchmark").addEventListener("change", () => {
    const remain = selectedBasket().filter((symbol) => symbol !== $("benchmark").value);
    setBasket(remain.length ? remain : dataset().symbols.filter((symbol) => symbol !== $("benchmark").value).slice(0, 1));
    availability();
  });
  $("basket-options").addEventListener("change", () => { basketLabel(); availability(); });
  $("scope").addEventListener("change", availability);
  $("scope").addEventListener("submit", (event) => {
    event.preventDefault();
    withButton(event.submitter, "Loading…", () => refreshSnapshot(), (error) => message("global-error", error));
  });
  $("forecast-model").addEventListener("change", () => {
    refreshSnapshot().catch((error) => message("global-error", error.message));
  });
  $("backend").addEventListener("change", () => { state.proposalKey = ""; availability(); });
  $("question-form").addEventListener("submit", (event) => {
    event.preventDefault();
    message("review-error", "");
    withButton(event.submitter, "Reviewing…", () => runReview(state.role, $("question").value),
               (error) => message("review-error", error));
  });
  $("propose").addEventListener("click", (event) => withButton(event.currentTarget, "Reviewing…", async () => {
    await runReview("hedging", "");
    const review = state.review?.review;
    if (review) message("portfolio-message", review.fallback || review.decision.decision_rationale);
  }, (error) => message("portfolio-message", error)));
  [["apply-manual", false], ["apply-proposal", true]].forEach(([id, proposal]) => {
    $(id).addEventListener("click", (event) => withButton(event.currentTarget, "Applying…", () => applyRatio(proposal),
      (error) => message("portfolio-message", error)));
  });
  $("ratio-slider").addEventListener("input", () => {
    state.manual = state.snapshot.action_space[Number($("ratio-slider").value)];
    renderCandidates();
  });
  $("market-tabs").addEventListener("click", (event) => {
    const chart = event.target.dataset.chart;
    if (chart) { toggleGroup("market-tabs", chart); state.marketChart = chart; renderMarket(); }
  });
  $("eval-tabs").addEventListener("click", (event) => {
    const chart = event.target.dataset.chart;
    if (chart) { toggleGroup("eval-tabs", chart); state.evalChart = chart; renderEvaluationCharts(); }
  });
  $("forecast-filter").addEventListener("change", renderEvaluationCharts);
  $("test-period").addEventListener("change", () => {
    const window = {all: ["", ""], covid: ["2020-02-19", "2020-05-29"], "2022": ["2022-01-01", "2022-12-31"]}[$("test-period").value];
    if (window) [$("eval-start").value, $("eval-end").value] = window;
  });
  ["eval-start", "eval-end"].forEach((id) => $(id).addEventListener("change", () => { $("test-period").value = "custom"; }));
  $("evaluation-form").addEventListener("submit", (event) => {
    event.preventDefault();
    withButton(event.submitter, "Running…", async () => {
      const id = await runExperiment({
        ...config(), start: $("eval-start").value || null, end: $("eval-end").value || null,
        forecast_models: all("input:checked", $("eval-models")).map((input) => input.value),
        strategies: all("input:checked", $("eval-strategies")).map((input) => input.value),
        policy_model: $("policy-model").value, backend: $("eval-backend").value, agent: $("eval-agent").value,
        fixed_ratio: Number($("fixed-ratio").value), mask: $("mask").checked, cache_only: $("cache-only").checked,
      }, "eval-progress");
      renderReport(await request(`/api/experiments/${id}/report`));
    }, (error) => progress("eval-progress", {stage: error}, true));
  });
  $("replay-form").addEventListener("submit", (event) => {
    event.preventDefault();
    pauseReplay();
    withButton(event.submitter, "Building…", async () => {
      const strategy = $("replay-strategy").value;
      const model = $("forecast-model").value;
      const id = await runExperiment({...config(), start: $("replay-start").value || null, end: $("replay-end").value || null,
        forecast_models: [model], policy_model: model, strategies: [strategy], agent: state.role,
        backend: $("backend").value, mask: $("mask").checked, cache_only: $("cache-only").checked,
        fixed_ratio: Number($("fixed-ratio").value)}, "replay-progress");
      state.replay.id = id;
      state.replay.strategy = strategy;
      await loadReplay();
    }, (error) => progress("replay-progress", {stage: error}, true));
  });
  $("replay-experiment").addEventListener("click", () => {
    const report = state.report;
    const strategy = report.daily[$("replay-strategy").value] ? $("replay-strategy").value : report.configuration.strategies[0];
    pauseReplay();
    state.replay.id = report.id;
    state.replay.strategy = strategy;
    state.replay.days = [];
    $("replay-strategy").value = strategy;
    showPage("replay", true);
  });
  $("replay-strategy").addEventListener("change", () => {
    if (!state.replay.id) return;
    const selected = $("replay-strategy").value;
    if (state.report?.id === state.replay.id && state.report.daily[selected]) {
      pauseReplay();
      state.replay.strategy = selected;
      jumpReplay(state.replay.days[state.replay.index]);
    }
  });
  $("play").addEventListener("click", () => playReplay().catch(replayFailure));
  $("pause").addEventListener("click", pauseReplay);
  $("reset").addEventListener("click", () => { pauseReplay(); jumpReplay(state.replay.days[0]); });
  $("jump").addEventListener("change", () => { pauseReplay(); jumpReplay($("jump").value); });
  $("timeline").addEventListener("input", () => { pauseReplay(); jumpReplay(state.replay.days[Number($("timeline").value)]); });
}

async function initialize() {
  state.meta = await request("/api/meta");
  state.costs = state.meta.costs;
  const models = Object.entries(state.meta.models);
  const strategies = Object.entries(state.meta.strategies);
  const backends = Object.entries(state.meta.backends);
  options("forecast-model", models, "ewma");
  options("policy-model", models, "random_forest");
  options("backend", backends, "rules");
  options("eval-backend", backends, "rules");
  options("eval-agent", state.meta.agents.map((agent) => [agent.id, agent.name]), state.role);
  options("replay-strategy", strategies, "forecast_rules");
  $("eval-models").replaceChildren(...models.map(([key, label]) => checkBox(key, label, true)));
  $("eval-strategies").replaceChildren(...strategies.map(([key, label]) => checkBox(key, label, true)));
  $("import-type").querySelector('option[value="yahoo"]').hidden = !state.meta.yahoo_enabled;
  $("yahoo-symbols").value = state.meta.symbols.join(", ");
  renderAgents();
  bind();
  showPage(location.hash.slice(1));
  await loadCatalog();
}

initialize().catch((error) => message("global-error", error.message));
