// Prototype run browser: a table of runs, a page per run, and an overlay of
// the isentropic Mach number of several. Routing is by URL hash, so any view
// can be bookmarked: #, #run/<id>, #compare/<id>,<id>,...

"use strict";

const STATUSES = ["NONE", "DIVERGED", "UNSETTLED", "SETTLED"];

const state = {
  columns: [],
  runs: [],
  byId: new Map(),
  // Filters and selection survive moving between pages
  statuses: new Set(STATUSES),
  text: "",
  rangeColumn: "",
  rangeMin: "",
  rangeMax: "",
  sortKey: "id",
  sortDir: 1,
  showChildren: false,
  selected: new Set(),
};

const main = document.getElementById("main");

// ---------------------------------------------------------------------------
// THE COLUMN TREE
//
// Columns are config paths, so they form a tree: `blades[0].sections[0].
// thickness.coeff[1][2]` sits under blades[0], sections[0], thickness. The
// header follows it, a row per level, and any group folds into one column
// that draws each of its leaves as a coloured cell, shaded by where the run's
// value sits among all the runs'. Groups holding only what an iterator moves
// start folded; what was opened or folded is remembered by the browser.

const FOLDS_KEY = "turbigen-serve-folds";
const folds = new Map(Object.entries(JSON.parse(localStorage.getItem(FOLDS_KEY) || "{}")));

function saveFolds() {
  localStorage.setItem(FOLDS_KEY, JSON.stringify(Object.fromEntries(folds)));
}

// "blades[0].sections[0].thickness.coeff[1][2]" -> segments, each name keeping
// its indices: ["blades[0]", "sections[0]", "thickness", "coeff[1][2]"]
function segments(path) {
  return path.match(/[^.]+/g);
}

function columnTree(columns, owned) {
  const root = { id: "", label: "", children: [], leaves: [] };
  for (const path of columns) {
    let node = root;
    const parts = segments(path);
    parts.forEach((part, i) => {
      const id = parts.slice(0, i + 1).join(".");
      let child = node.children.find((c) => c.id === id);
      if (!child) {
        child = { id, label: part, children: [], leaves: [], path: null };
        node.children.push(child);
      }
      child.leaves.push(path);
      node = child;
    });
    node.path = path;
  }
  // A group with one child is drawn as that child, with both labels, so a
  // chain like iterate > correct[0] > Ma_peak takes one header row, not three
  const squash = (node) => {
    node.children = node.children.map((child) => {
      while (child.children.length === 1 && child.path === null) {
        const only = child.children[0];
        child = { ...only, label: `${child.label}.${only.label}` };
      }
      return squash(child);
    });
    return node;
  };
  squash(root);
  const mark = (node) => {
    node.owned = node.leaves.every((leaf) => owned.has(leaf));
    node.children.forEach(mark);
  };
  root.children.forEach(mark);
  return root;
}

// Folded unless told otherwise: a group of iterated knobs whose parent holds
// some inputs, so the inputs show as numbers and each lump of knobs as a strip
function folded(node, parent) {
  if (node.path !== null) return false;
  if (folds.has(node.id)) return folds.get(node.id);
  return node.owned && !(parent && parent.owned);
}

// The columns drawn, in order: {node, strip} for each leaf shown as a number
// or group folded into a strip, with the depth it sits at
function shownColumns(node = state.tree, depth = 0, parent = null, out = []) {
  for (const child of node.children) {
    if (child.path !== null || folded(child, node)) {
      out.push({ node: child, strip: child.path === null, depth: depth + 1 });
    } else {
      shownColumns(child, depth + 1, child, out);
    }
  }
  return out;
}

// Header rows: a cell per group, spanning the columns under it, and a cell
// per shown column reaching down to the last row
function headerRows(columns) {
  const nRows = Math.max(1, ...columns.map((c) => c.depth));
  const rows = Array.from({ length: nRows }, () => []);
  const visit = (node, depth, parent) => {
    let span = 0;
    for (const child of node.children) {
      if (child.path !== null || folded(child, node)) {
        rows[depth].push({ node: child, colspan: 1, rowspan: nRows - depth, shown: true,
          strip: child.path === null });
        span += 1;
      } else {
        const inner = visit(child, depth + 1, node);
        rows[depth].push({ node: child, colspan: inner, rowspan: 1, shown: false });
        span += inner;
      }
    }
    return span;
  };
  visit(state.tree, 0, null);
  return rows;
}

// Every node of the tree below the root, in the order its cells sit in a
// row: a group's strip just before the columns under it. The body holds a
// cell for each, and a fold only changes which are hidden, so folding never
// rebuilds the body.
function treeOrder(node, out = []) {
  for (const child of node.children) {
    child.col = out.length;
    out.push(child);
    treeOrder(child, out);
  }
  return out;
}

function toggleFold(node, nowFolded) {
  folds.set(node.id, nowFolded);
  saveFolds();
  applyFolds();
}

function columnRanges(runs, columns) {
  const ranges = {};
  for (const column of columns) {
    let lo = Infinity, hi = -Infinity;
    for (const run of runs) {
      const value = run.params[column];
      if (typeof value === "number") { lo = Math.min(lo, value); hi = Math.max(hi, value); }
    }
    ranges[column] = [lo, hi];
  }
  return ranges;
}

// Viridis, sampled at five stops and interpolated
const VIRIDIS = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];

function shade(t) {
  const x = Math.min(Math.max(t, 0), 1) * (VIRIDIS.length - 1);
  const i = Math.min(Math.floor(x), VIRIDIS.length - 2);
  const f = x - i;
  const rgb = VIRIDIS[i].map((a, k) => Math.round(a + f * (VIRIDIS[i + 1][k] - a)));
  return `rgb(${rgb.join(",")})`;
}

const CELL = 7;

// A strip is one element shaded by a CSS gradient with a hard stop per leaf,
// not an element per leaf: a table of a few hundred runs would otherwise
// hold tens of thousands of them, all rebuilt on every fold. Gradients are
// worked out once per run and group, and kept until the runs are reloaded.
let gradients = new Map();

function gradient(run, node) {
  const key = `${run.id}\n${node.id}`;
  let value = gradients.get(key);
  if (value === undefined) {
    const stops = node.leaves.map((leaf, i) => {
      const x = run.params[leaf];
      const [lo, hi] = state.ranges[leaf];
      const colour = typeof x === "number" ? shade(hi > lo ? (x - lo) / (hi - lo) : 0.5) : "#e8e8e8";
      return `${colour} ${i * CELL}px ${(i + 1) * CELL - 1}px, white ${(i + 1) * CELL - 1}px ${(i + 1) * CELL}px`;
    });
    value = `linear-gradient(to right, ${stops.join(", ")})`;
    gradients.set(key, value);
  }
  return value;
}

function strip(run, node) {
  const bar = el("div", {
    class: "bar",
    style: `width: ${node.leaves.length * CELL}px; background: ${gradient(run, node)}`,
  });
  bar.run = run;
  bar.leaves = node.leaves;
  return bar;
}

// One handler for every strip: the leaf under the pointer names the tooltip
function stripTooltip(event) {
  const bar = event.target;
  if (!bar.classList || !bar.classList.contains("bar")) return;
  const leaf = bar.leaves[Math.min(Math.floor(event.offsetX / CELL), bar.leaves.length - 1)];
  const title = `${leaf} = ${fmt(bar.run.params[leaf])}`;
  if (bar.title !== title) bar.title = title;
}

// ---------------------------------------------------------------------------
// COLUMN WIDTHS
//
// The table is laid out with fixed widths, so the browser sizes columns from
// the <col> elements and does not measure every cell again on each fold.
// Widths are measured once per load, from the text each column will hold.

// The fonts and padding of real cells, read once from a hidden sample table
let metrics = null;

function cellMetrics() {
  if (!metrics) {
    const td = el("td", {}, "0"), th = el("th", { class: "group" }, "0");
    const sample = el("table", { style: "position: absolute; visibility: hidden" },
      el("thead", {}, el("tr", {}, th)), el("tbody", {}, el("tr", {}, td)));
    document.body.append(sample);
    const read = (cell) => {
      const style = getComputedStyle(cell);
      return { font: style.font,
        pad: parseFloat(style.paddingLeft) + parseFloat(style.paddingRight) + 4,
        em: parseFloat(style.fontSize) };
    };
    metrics = { body: read(td), head: read(th) };
    sample.remove();
    metrics.canvas = document.createElement("canvas").getContext("2d");
  }
  return metrics;
}

// The widest of some strings in a cell's font, measuring each distinct one
// once, plus the cell's padding
function widest(texts, kind) {
  const { canvas, [kind]: cell } = cellMetrics();
  canvas.font = cell.font;
  let width = 0;
  for (const text of new Set(texts)) width = Math.max(width, canvas.measureText(text).width);
  return Math.ceil(width + cell.pad);
}

function columnWidths(runs, nodes) {
  const widths = nodes.map((node) => node.path === null
    ? Math.max(node.leaves.length * CELL + cellMetrics().body.pad, widest([`[+] ${node.label}`], "head"))
    : Math.max(widest(runs.map((run) => fmt(run.params[node.path])), "body"),
      widest([`${node.label} ^`], "head")));
  const em = cellMetrics().body.em;
  widths.select = Math.ceil(3.2 * em);
  // A child's id is indented by the 2em of td.child
  widths.id = Math.max(widest(runs.map((r) => r.id || "(root)"), "body") + Math.ceil(1.4 * em),
    widest(["run ^"], "head"));
  widths.status = Math.max(widest(STATUSES.map((s) => s.toLowerCase()), "body"),
    widest(["status ^"], "head"));
  return widths;
}

// ---------------------------------------------------------------------------
// DATA

async function api(path) {
  const response = await fetch(path);
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || response.statusText);
  return body;
}

async function loadRuns(rescan) {
  const listing = await api("/api/runs" + (rescan ? "?rescan=1" : ""));
  state.columns = listing.columns.map((c) => c.path);
  state.owned = new Set(listing.columns.filter((c) => c.fold).map((c) => c.path));
  state.runs = listing.runs;
  state.ranges = columnRanges(listing.runs, state.columns);
  gradients = new Map();
  state.tree = columnTree(state.columns, state.owned);
  state.nodes = treeOrder(state.tree);
  state.widths = columnWidths(state.runs, state.nodes);
  state.byId = new Map(listing.runs.map((run) => [run.id, run]));
  for (const id of [...state.selected]) {
    if (!state.byId.has(id)) state.selected.delete(id);
  }
  const counts = STATUSES.map(
    (s) => `${state.runs.filter((r) => r.status === s).length} ${s.toLowerCase()}`
  );
  document.getElementById("summary").textContent =
    `${state.runs.length} runs: ${counts.join(", ")}`;
}

function surface(id) {
  return api(`/api/plot?run=${encodeURIComponent(id)}&type=surface`);
}

// ---------------------------------------------------------------------------
// FORMATTING

function fmt(value) {
  if (value === null || value === undefined) return "";
  if (typeof value === "number") {
    return Number.isInteger(value) ? String(value) : String(Number(value.toPrecision(4)));
  }
  return String(value);
}

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (value !== undefined && value !== null) node.setAttribute(key, value);
  }
  for (const child of children) {
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

function runLink(id) {
  return el("a", { href: `#run/${encodeURIComponent(id)}` }, id || "(root)");
}

// The params where the given runs differ, for labelling them apart
function differing(runs) {
  return state.columns.filter((column) => {
    const values = runs.map((run) => run.params[column]);
    return values.some((value) => value !== values[0]);
  });
}

function label(run, columns) {
  if (!columns.length) return run.id || "(root)";
  return columns.map((c) => `${c.split(".").pop()}=${fmt(run.params[c])}`).join(", ");
}

// ---------------------------------------------------------------------------
// THE TABLE

function visibleRuns() {
  const text = state.text.toLowerCase();
  const lo = state.rangeMin === "" ? -Infinity : Number(state.rangeMin);
  const hi = state.rangeMax === "" ? Infinity : Number(state.rangeMax);
  const rows = state.runs.filter((run) => {
    if (!state.showChildren && run.parent !== null) return false;
    if (!state.statuses.has(run.status)) return false;
    if (text && !run.id.toLowerCase().includes(text)) return false;
    if (state.rangeColumn) {
      const value = run.params[state.rangeColumn];
      if (typeof value !== "number" || value < lo || value > hi) return false;
    }
    return true;
  });
  const key = (run) =>
    state.sortKey === "id" ? run.id
      : state.sortKey === "status" ? STATUSES.indexOf(run.status)
      : run.params[state.sortKey];
  rows.sort((a, b) => {
    const x = key(a), y = key(b);
    if (x === y) return a.id < b.id ? -1 : 1;
    if (x === undefined || x === null) return 1;
    if (y === undefined || y === null) return -1;
    return (x < y ? -1 : 1) * state.sortDir;
  });
  return rows;
}

function filters() {
  const statusBoxes = STATUSES.map((status) =>
    el("label", {},
      el("input", {
        type: "checkbox",
        ...(state.statuses.has(status) ? { checked: "" } : {}),
        onchange: (e) => {
          if (e.target.checked) state.statuses.add(status);
          else state.statuses.delete(status);
          renderTable();
        },
      }),
      " ", el("span", { class: `status-${status}` }, status.toLowerCase())
    )
  );

  const columnSelect = el("select", {
    onchange: (e) => { state.rangeColumn = e.target.value; renderTable(); },
  }, el("option", { value: "" }, "(column)"),
    ...state.columns.map((c) =>
      el("option", { value: c, ...(c === state.rangeColumn ? { selected: "" } : {}) }, c)));

  const number = (field, placeholder) => el("input", {
    type: "number", step: "any", size: 6, placeholder, value: state[field],
    onchange: (e) => { state[field] = e.target.value; renderTable(); },
  });

  const compare = el("button", {
    id: "compare",
    onclick: () => {
      const ids = [...state.selected].map(encodeURIComponent).join(",");
      location.hash = `#compare/${ids}`;
    },
  });
  updateCompare(compare);

  return el("div", { class: "filters" },
    ...statusBoxes,
    el("label", {}, "id contains ",
      el("input", {
        type: "search", value: state.text,
        oninput: (e) => { state.text = e.target.value; renderTable(true); },
      })),
    el("label", {}, columnSelect, " from ", number("rangeMin", "min"),
      " to ", number("rangeMax", "max")),
    el("label", {},
      el("input", {
        type: "checkbox", ...(state.showChildren ? { checked: "" } : {}),
        onchange: (e) => { state.showChildren = e.target.checked; renderTable(); },
      }), " show iterations and operating points"),
    compare,
    el("button", { onclick: () => { state.selected.clear(); renderTable(); } },
      "Clear selection"),
    el("button", {
      title: "Fold every group of iterated knobs and open the rest",
      onclick: () => { folds.clear(); saveFolds(); applyFolds(); },
    }, "Reset columns"),
  );
}

function updateCompare(button = document.getElementById("compare")) {
  button.disabled = state.selected.size < 2;
  button.textContent = `Compare ${state.selected.size} selected`;
}

function sortBy(key) {
  if (state.sortKey === key) state.sortDir = -state.sortDir;
  else { state.sortKey = key; state.sortDir = 1; }
  renderTable();
}

function header(key, text, rowspan) {
  const arrow = state.sortKey === key ? (state.sortDir > 0 ? " ^" : " v") : "";
  return el("th", {
    class: key === "id" ? "id" : "", title: key, rowspan,
    onclick: () => sortBy(key),
  }, text + arrow);
}

// One header cell of the column tree
function treeHeader(cell) {
  const { node } = cell;
  const attrs = {
    colspan: cell.colspan, rowspan: cell.rowspan,
    title: node.path || `${node.id} (${node.leaves.length} values)`,
    class: node.owned ? "group owned" : "group",
  };
  if (cell.shown && !cell.strip) {
    // A leaf: sort by it
    const arrow = state.sortKey === node.path ? (state.sortDir > 0 ? " ^" : " v") : "";
    return el("th", { ...attrs, onclick: () => sortBy(node.path) }, node.label + arrow);
  }
  if (cell.strip) {
    return el("th", { ...attrs, class: `${attrs.class} strip`, onclick: () => toggleFold(node, false) },
      `[+] ${node.label}`);
  }
  return el("th", { ...attrs, onclick: () => toggleFold(node, true) }, `[-] ${node.label}`);
}

// The body: a cell for every node of the column tree, hidden or not. Built
// when the rows change (filter, sort, rescan), never on a fold.
function tableBody(rows) {
  return el("tbody", {}, ...rows.map((run) => el("tr", {},
    el("td", {},
      el("input", {
        type: "checkbox", ...(state.selected.has(run.id) ? { checked: "" } : {}),
        onchange: (e) => {
          if (e.target.checked) state.selected.add(run.id);
          else state.selected.delete(run.id);
          updateCompare();
        },
      })),
    el("td", { class: run.parent !== null ? "id child" : "id" }, runLink(run.id)),
    el("td", { class: `status-${run.status}` }, run.status.toLowerCase()),
    ...state.nodes.map((node) => node.path === null
      ? el("td", { class: `strip c${node.col}` }, strip(run, node))
      : el("td", { class: `c${node.col}` }, fmt(run.params[node.path]))),
  )));
}

// One CSS rule per column, td.c<col>, kept for the page's life. A fold sets
// `display` on the rules that change and leaves the rest alone, so the
// browser restyles only those columns' cells: rewriting one sheet that
// listed every hidden column made it restyle the whole table.
const foldRules = [];

function foldRule(col) {
  if (!foldRules[col]) {
    let sheet = document.getElementById("folds");
    if (!sheet) {
      sheet = el("style", { id: "folds" });
      document.head.append(sheet);
    }
    const i = sheet.sheet.insertRule(`td.c${col} {}`, sheet.sheet.cssRules.length);
    foldRules[col] = sheet.sheet.cssRules[i];
  }
  return foldRules[col];
}

// Show the cells of the columns now shown and hide the rest, then redraw the header and the column widths: the only
// parts of the table that depend on the folds.
function applyFolds() {
  const table = main.querySelector("table");
  if (!table) return;
  const columns = shownColumns();
  const shown = new Set(columns.map((c) => c.node.col));
  for (const node of state.nodes) {
    const display = shown.has(node.col) ? "" : "none";
    const rule = foldRule(node.col);
    if (rule.style.display !== display) rule.style.display = display;
  }

  const widths = [state.widths.select, state.widths.id, state.widths.status,
    ...columns.map((c) => state.widths[c.node.col])];
  const colgroup = el("colgroup", {}, ...widths.map((w) => el("col", { style: `width: ${w}px` })));
  table.style.width = `${widths.reduce((a, b) => a + b, 0)}px`;

  const headRows = headerRows(columns);
  const nRows = headRows.length;
  const head = el("thead", {}, ...headRows.map((cells, i) => el("tr", {},
    ...(i === 0 ? [el("th", { rowspan: nRows }), header("id", "run", nRows),
      header("status", "status", nRows)] : []),
    ...cells.map(treeHeader))));

  table.querySelector("colgroup").replaceWith(colgroup);
  table.querySelector("thead").replaceWith(head);
}

let focusSearch = false;

function renderTable(keepFocus) {
  focusSearch = Boolean(keepFocus);
  const rows = visibleRuns();
  main.replaceChildren(filters(), el("p", {}, `${rows.length} shown`),
    el("table", { onmousemove: stripTooltip },
      el("colgroup"), el("thead"), tableBody(rows)));
  applyFolds();
  if (focusSearch) {
    const search = main.querySelector("input[type=search]");
    search.focus();
    search.setSelectionRange(search.value.length, search.value.length);
  }
}

// ---------------------------------------------------------------------------
// SURFACE MACH NUMBER PANELS

const COLOURS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e",
  "#8c564b", "#e377c2", "#17becf", "#7f7f7f", "#bcbd22"];

function panelKey(span) {
  return `${span.i_row}/${span.spf.toFixed(3)}`;
}

// series: [{name, colour, data}], data being a SurfaceData as JSON. One panel
// per row and span fraction found in any of them.
function drawSurfaces(container, series) {
  const panels = new Map();
  for (const s of series) {
    for (const span of s.data.spans) {
      const key = panelKey(span);
      if (!panels.has(key)) panels.set(key, { span, traces: [] });
      // As SurfacePlot.draw: |zeta| against Ma_s, one line round the section
      panels.get(key).traces.push({
        x: span.zeta.map((z) => (z === null ? null : Math.abs(z))),
        y: span.mas,
        mode: "lines",
        name: s.name,
        legendgroup: s.name,
        line: { color: s.colour },
        hovertemplate: `${s.name}<br>|zeta|=%{x:.3f}<br>Ma_s=%{y:.3f}<extra></extra>`,
      });
      for (const curve of span.target) {
        panels.get(key).traces.push({
          x: curve.x, y: curve.y, mode: "lines", name: `${s.name} target`,
          legendgroup: s.name, showlegend: false,
          line: { color: s.colour, dash: "dash", width: 1 },
        });
      }
    }
  }

  const sorted = [...panels.values()].sort(
    (a, b) => a.span.i_row - b.span.i_row || a.span.spf - b.span.spf);
  const grid = el("div", { class: "panels" });
  container.append(grid);
  for (const { span, traces } of sorted) {
    const div = el("div", { class: "panel" });
    grid.append(div);
    Plotly.newPlot(div, traces, {
      title: { text: `row ${span.i_row}, spf ${fmt(span.spf)}`, font: { size: 14 } },
      margin: { l: 50, r: 10, t: 40, b: 40 },
      xaxis: { title: "|zeta|", range: [0, 1] },
      yaxis: { title: "Ma_s" },
      showlegend: series.length > 1,
      legend: { orientation: "h", y: -0.2 },
    }, { responsive: true, displaylogo: false });
  }
  if (!sorted.length) container.append(el("p", {}, "No surface sections saved."));
}

// ---------------------------------------------------------------------------
// ONE RUN

async function renderRun(id) {
  const run = state.byId.get(id);
  if (!run) {
    main.replaceChildren(el("p", { class: "error" }, `No run ${id}`));
    return;
  }
  const file = (name) => el("a", {
    href: `/api/file?run=${encodeURIComponent(id)}&name=${name}`, target: "_blank",
  }, name);
  const children = state.runs.filter((r) => r.parent === id);

  const params = el("dl", {},
    ...state.columns.flatMap((c) => [el("dt", {}, c), el("dd", {}, fmt(run.params[c]))]));
  const plotsBox = el("div", {}, "Loading plots...");

  main.replaceChildren(
    el("h2", {}, id || "(root)", " ",
      el("span", { class: `status-${run.status}` }, run.status.toLowerCase())),
    el("p", {},
      run.parent !== null ? el("span", {}, "Part of ", runLink(run.parent), ". ") : "",
      run.answered_by && run.answered_by !== run.id
        ? el("span", {}, "Answer from ", runLink(run.answered_by), ". ") : "",
      run.post ? "" : "No post.npz stamped as this design. ",
      file("post.pdf"), " ", file("log_turbigen.txt"), " ",
      file("input.yaml"), " ", file("output.yaml")),
    children.length
      ? el("p", {}, "Contains: ", ...children.flatMap((c) => [runLink(c.id), " "]))
      : "",
    plotsBox,
    el("h3", {}, "Parameters"),
    params,
  );

  try {
    const entries = await api(`/api/plots?run=${encodeURIComponent(id)}`);
    plotsBox.replaceChildren(
      el("p", {}, "Saved plots: ", entries.map((e) => e.type).join(", ") || "none"));
    if (entries.some((e) => e.type === "surface")) {
      const { data } = await surface(id);
      drawSurfaces(plotsBox, [{ name: id, colour: COLOURS[0], data }]);
    }
  } catch (err) {
    plotsBox.replaceChildren(el("p", { class: "error" }, err.message));
  }
}

// ---------------------------------------------------------------------------
// COMPARING RUNS

async function renderCompare(ids) {
  const runs = ids.map((id) => state.byId.get(id)).filter(Boolean);
  const columns = differing(runs);
  const box = el("div", {}, "Loading...");
  main.replaceChildren(
    el("h2", {}, `Comparing ${runs.length} runs`),
    el("p", {}, ...runs.flatMap((run, i) => [
      el("span", { style: `color:${COLOURS[i % COLOURS.length]}` }, "--- "),
      runLink(run.id), ` ${label(run, columns)}; `,
    ])),
    box,
  );

  const series = [];
  const missing = [];
  await Promise.all(runs.map(async (run, i) => {
    try {
      const { data } = await surface(run.id);
      series[i] = { name: label(run, columns), colour: COLOURS[i % COLOURS.length], data };
    } catch (err) {
      missing.push(`${run.id}: ${err.message}`);
    }
  }));
  box.replaceChildren();
  if (missing.length) box.append(el("p", { class: "error" }, missing.join("; ")));
  drawSurfaces(box, series.filter(Boolean));
}

// ---------------------------------------------------------------------------
// ROUTING

async function route() {
  const hash = decodeURIComponent(location.hash.slice(1));
  try {
    if (hash.startsWith("run/")) await renderRun(hash.slice(4));
    else if (hash.startsWith("compare/")) await renderCompare(hash.slice(8).split(","));
    else renderTable();
  } catch (err) {
    main.replaceChildren(el("p", { class: "error" }, err.message));
  }
}

document.getElementById("rescan").addEventListener("click", async () => {
  main.replaceChildren("Rescanning...");
  await loadRuns(true);
  route();
});

window.addEventListener("hashchange", route);

loadRuns(false).then(route).catch((err) => {
  main.replaceChildren(el("p", { class: "error" }, err.message));
});
