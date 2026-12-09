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
  uniform: new Set(),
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

// The columns that read the same in every row shown, which tell those rows
// nothing apart and are hidden. Compared as shown, not as stored, so values
// apart only by round-off (r_rms at 2 and at 1.9999998) count as the same.
// A row with no value is left out: a run with no answer has no result, and
// its status already says so. One row or none hides nothing.
function uniformColumns(rows) {
  if (rows.length < 2) return new Set();
  return new Set(state.columns.filter((column) => {
    const shown = new Set();
    for (const run of rows) {
      const value = run.params[column];
      if (value === null || value === undefined) continue;
      shown.add(fmtIn(column, value));
      if (shown.size > 1) return false;
    }
    return true;
  }));
}

// Whether any column under a node varies among the rows shown
function varies(node) {
  return node.leaves.some((leaf) => !state.uniform.has(leaf));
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
    if (!varies(child)) continue;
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
      if (!varies(child)) continue;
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

// Decimal places for each column: enough for 3 significant figures of its
// largest magnitude, the same for every value in it so the column reads down
// evenly. A column of whole numbers keeps none.
const SIG = 3;

function columnDecimals(runs, columns) {
  const decimals = {};
  for (const column of columns) {
    let big = 0, whole = true;
    for (const run of runs) {
      const value = run.params[column];
      if (typeof value !== "number" || !Number.isFinite(value)) continue;
      big = Math.max(big, Math.abs(value));
      whole = whole && Number.isInteger(value);
    }
    decimals[column] = whole || big === 0 ? 0
      : Math.max(0, SIG - 1 - Math.floor(Math.log10(big)));
  }
  return decimals;
}

// A value as its column shows it
function fmtIn(column, value) {
  if (typeof value !== "number" || !Number.isFinite(value)) return fmt(value);
  return value.toFixed(state.decimals[column]);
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
      // Not style.font: with font-variant-numeric set the shorthand reads
      // as empty, and a canvas given an empty font measures in 10px
      return { font: `${style.fontStyle} ${style.fontWeight} ${style.fontSize} ${style.fontFamily}`,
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

// The width of a header label as headerLabel draws it, padding included:
// the widest of its lines, those after the first indented, the last
// carrying a sort arrow or the first a fold box
function labelWidth(label, folds) {
  const { head } = cellMetrics();
  const lines = labelLines(label);
  const last = lines.length - 1;
  return Math.max(...lines.map((line, i) =>
    widest([i === last && !folds ? `${line} ^` : line], "head")
    + (i > 0 ? INDENT * head.em : 0) + (i === 0 && folds ? TOGGLE * head.em : 0)));
}

function columnWidths(runs, nodes) {
  const widths = nodes.map((node) => node.path === null
    ? Math.max(node.leaves.length * CELL + cellMetrics().body.pad, labelWidth(node.label, true))
    : Math.max(widest(runs.map((run) => fmtIn(node.path, run.params[node.path])), "body"),
      labelWidth(node.label, false)));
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
  state.decimals = columnDecimals(listing.runs, state.columns);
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

// A label broken before each dot, so `correct[0].Ma_peak` takes two short
// lines, the second indented, not one long one
const INDENT = 1;   // em, the indent of lines after the first
const TOGGLE = 1.6; // em, the fold box and the space after it

function labelLines(label) {
  const [first, ...rest] = label.split(".");
  return [first, ...rest.map((part) => `.${part}`)];
}

function headerLabel(label, suffix = "") {
  const lines = labelLines(label);
  return el("span", { class: "label" },
    lines[0],
    ...lines.slice(1).map((line) => el("span", { class: "cont" }, line)),
    suffix);
}

// A box with + or - in it for folding: drawn by CSS, not with brackets that
// would read like an index such as blades[0]
function foldBox(open) {
  return el("span", { class: "fold" }, open ? "-" : "+");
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
    return el("th", { ...attrs, onclick: () => sortBy(node.path) }, headerLabel(node.label, arrow));
  }
  if (cell.strip) {
    return el("th", { ...attrs, class: `${attrs.class} strip`, onclick: () => toggleFold(node, false) },
      foldBox(false), headerLabel(node.label));
  }
  return el("th", { ...attrs, onclick: () => toggleFold(node, true) },
    foldBox(true), headerLabel(node.label));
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
      : el("td", { class: `c${node.col}` }, fmtIn(node.path, run.params[node.path]))),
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
  state.uniform = uniformColumns(rows);
  const same = state.columns.filter((c) => state.uniform.has(c)).length;
  main.replaceChildren(filters(),
    el("p", {}, `${rows.length} shown` + (same ? `, hiding ${same} column${same === 1 ? "" : "s"} the same in all` : "")),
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
// PLOTS
//
// Each saved plot draws as post.pdf draws it: the same figures, one per row
// where the report has one per row, with its titles, axes, line styles and
// limits, from the same saved data. A type turns a list of series, one per
// run, {name, colour, settings, data}, into figure specs {title, traces,
// layout}. With one run the span fractions take the colours, as C0, C1, ...
// do in the report; with several the runs take the colours and the span
// fractions the line styles. One bar of tick boxes shows or hides each span
// fraction, and the Clark target, in every figure on the page.

const COLOURS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
  "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"];
const DASHES = ["solid", "dot", "dashdot", "longdashdot", "longdash"];
const GREY = "#666666";

// Greek letters as HTML entities, which Plotly draws in titles and labels
const CHI = "&#967;", ZETA = "&#950;", THETA = "&#952;", PSI = "&#968;",
  EPSILON = "&#949;", ELL = "&#8467;";

// Span fractions hidden by the tick boxes, by their 3-decimal key, and whether
// the Clark target and samples are drawn: kept as the page changes
const hiddenSpf = new Set();
let showClark = true;

function spfKey(spf) {
  return Number(spf).toFixed(3);
}

function spfLabel(spf) {
  return `spf=${Number(spf).toFixed(2)}`;
}

// A trace is drawn unless its span fraction is unticked or it is Clark's and
// that is; meta holds {spf, clark}
function traceVisible(trace) {
  const meta = trace.meta || {};
  if (meta.spf !== undefined && hiddenSpf.has(meta.spf)) return false;
  return !meta.clark || showClark;
}

function rgba(hex, alpha) {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${n >> 16},${(n >> 8) & 255},${n & 255},${alpha})`;
}

function absolute(values) {
  return values.map((v) => (v === null ? null : Math.abs(v)));
}

function finiteMax(arrays) {
  let top = -Infinity;
  for (const values of arrays) {
    for (const v of values) if (v !== null && Number.isFinite(v)) top = Math.max(top, v);
  }
  return top;
}

// Whether `series` is one run's page, drawn as the report draws it, rather
// than a comparison, where each run keeps its colour and name even in a plot
// only one of them saved
function alone(series) {
  return series.length === 1 && !series[0].compared;
}

// What every figure shares: the page's font, room for a horizontal legend
function baseLayout(title, xlabel, ylabel) {
  return {
    title: { text: title, font: { size: 14 } },
    font: { family: getComputedStyle(document.body).fontFamily, size: 12 },
    margin: { l: 60, r: 15, t: 40, b: 50 },
    xaxis: { title: { text: xlabel }, zeroline: false },
    yaxis: { title: { text: ylabel }, zeroline: false },
    legend: { orientation: "h", y: -0.22 },
    hovermode: "closest",
  };
}

// ROW PLOTS: a figure per row, a curve per span fraction, as RowPlot draws

// The sections of every series, grouped by row: Map i_row -> [{s, span}]
function byRow(series) {
  const rows = new Map();
  for (const s of series) {
    for (const span of s.data.spans) {
      if (!rows.has(span.i_row)) rows.set(span.i_row, []);
      rows.get(span.i_row).push({ s, span });
    }
  }
  return new Map([...rows.entries()].sort((a, b) => a[0] - b[0]));
}

// How each series and span fraction is drawn: colours and names
function spanLooks(series) {
  const spfs = [...new Set(series.flatMap((s) => s.data.spans.map((span) => spfKey(span.spf))))]
    .sort((a, b) => a - b);
  const one = alone(series);
  return (s, spf) => {
    const key = spfKey(spf);
    const k = spfs.indexOf(key);
    return {
      key,
      colour: one ? COLOURS[k % COLOURS.length] : s.colour,
      dash: one ? "solid" : DASHES[k % DASHES.length],
      name: one ? spfLabel(spf) : `${s.name}, ${spfLabel(spf)}`,
    };
  };
}

function line(x, y, look, extra = {}) {
  return {
    x, y, mode: "lines", name: look.name, legendgroup: look.name,
    meta: { spf: look.key, clark: false },
    line: { color: look.colour, dash: look.dash, width: 1.8 },
    hovertemplate: `${look.name}<br>%{x:.3f}, %{y:.4g}<extra></extra>`,
    ...extra,
  };
}

// The reference_csv curves of the first series that has any: black dashes
function referenceTraces(series) {
  const s = series.find((one) => (one.data.reference || []).length);
  if (!s) return [];
  return s.data.reference.map((curve, i) => ({
    x: curve.x, y: curve.y, mode: "lines", name: "Reference", showlegend: i === 0,
    legendgroup: "Reference", line: { color: "black", dash: "dash", width: 1.2 },
  }));
}

// One figure per row: `traces(s, span, look)` gives a section's traces and
// `finish(layout, items)` sets what the report's _finish does
function rowFigures(series, { title, xlabel, ylabel, traces, finish, extra }) {
  const looks = spanLooks(series);
  return [...byRow(series).entries()].map(([iRow, items]) => {
    const layout = baseLayout(title(iRow), xlabel, ylabel);
    layout.xaxis.range = [0, 1];
    // Always, as the report's ax.legend(): Plotly leaves out a legend of one
    layout.showlegend = true;
    if (finish) finish(layout, items);
    return {
      traces: [
        ...items.flatMap(({ s, span }) => traces(s, span, looks(s, span.spf))),
        ...(extra ? extra(series) : []),
      ],
      layout,
    };
  });
}

function surfaceFigures(series) {
  return rowFigures(series, {
    title: (i) => `Row ${i} Surface Distribution`,
    xlabel: `Normalised Surface Distance, |${ZETA}|`,
    ylabel: "Isentropic Mach Number, <i>Ma</i><sub>s</sub>",
    traces: (s, span, look) => [
      // Folded onto the positive axis, so both surfaces run from the
      // stagnation point at zero to the trailing edge at one
      line(absolute(span.zeta), span.mas, look),
      // The clark_profile target, thin dashes, and its samples, open circles
      ...(span.target || []).map((curve) => ({
        x: curve.x, y: curve.y, mode: "lines", name: `${look.name} target`,
        legendgroup: look.name, showlegend: false, meta: { spf: look.key, clark: true },
        line: { color: look.colour, dash: "dash", width: 1 },
        hovertemplate: `${look.name} target<br>%{x:.3f}, %{y:.3f}<extra></extra>`,
      })),
      ...(span.samples || []).map((curve) => ({
        x: curve.x, y: curve.y, mode: "markers", name: `${look.name} samples`,
        legendgroup: look.name, showlegend: false, meta: { spf: look.key, clark: true },
        marker: { color: "rgba(0,0,0,0)", size: 6, line: { color: look.colour, width: 1 } },
        hovertemplate: `${look.name} sample<br>%{x:.3f}, %{y:.3f}<extra></extra>`,
      })),
    ],
    // As the report: from zero to the next 0.1 above everything drawn
    finish: (layout, items) => {
      const top = finiteMax(items.flatMap(({ span }) =>
        [span.mas, ...[...(span.target || []), ...(span.samples || [])].map((c) => c.y)]));
      if (top > 0) layout.yaxis.range = [0, Math.ceil(top / 0.1) * 0.1];
    },
  });
}

function yplusFigures(series) {
  return rowFigures(series, {
    title: (i) => `Row ${i} Wall <i>y</i><sup>+</sup>`,
    xlabel: `Normalised Surface Distance, |${ZETA}|`,
    ylabel: "Wall Distance, <i>y</i><sup>+</sup>",
    traces: (s, span, look) => [line(absolute(span.zeta), span.yplus, look)],
    finish: (layout) => { layout.yaxis.rangemode = "tozero"; },
  });
}

function thicknessFigures(series) {
  return rowFigures(series, {
    title: (i) => `Row ${i} Thickness`,
    xlabel: "Camber Line Arc Length, <i>s</i>",
    ylabel: `Thickness, <i>t</i>/${ELL}<sub>ref</sub>`,
    traces: (s, span, look) => {
      const total = span.t_s.map((t, i) => t + span.t_p[i]);
      const out = [line(span.s, total, look)];
      // A distribution that differs between the surfaces draws each half,
      // doubled to the same scale: suction dashed, pressure dotted
      const same = span.t_s.every((t, i) => Math.abs(t - span.t_p[i]) <= 1e-8 + 1e-5 * Math.abs(span.t_p[i]));
      if (!same) {
        out.push(line(span.s, span.t_s.map((t) => 2 * t), { ...look, dash: "dash" },
          { showlegend: false, line: { color: look.colour, dash: "dash", width: 1.2 } }));
        out.push(line(span.s, span.t_p.map((t) => 2 * t), { ...look, dash: "dot" },
          { showlegend: false, line: { color: look.colour, dash: "dot", width: 1.2 } }));
      }
      return out;
    },
    extra: referenceTraces,
    finish: (layout) => { layout.yaxis.rangemode = "tozero"; },
  });
}

function camberFigures(series) {
  const normalised = Boolean(series[0].settings.normalised);
  return rowFigures(series, {
    title: (i) => `Row ${i} Camber`,
    xlabel: "Meridional Distance, <i>m</i>/<i>c</i><sub>m</sub>",
    ylabel: normalised ? `Normalised Camber, ${CHI}&#770;` : `Metal Angle, ${CHI} / deg`,
    traces: (s, span, look) => {
      let chi = span.chi;
      if (normalised) {
        const a = chi[0], b = chi[chi.length - 1];
        chi = chi.map((c) => (c - a) / (b - a));
      }
      return [line(span.m, chi, look)];
    },
    extra: referenceTraces,
  });
}

// SECTIONS: blade-to-blade on the conformal (m', theta) plane, axes off,
// a pair of coordinate arrows in their place, the legend on the right

function sectionsFigures(series, { fill = false } = {}) {
  const looks = spanLooks(series);
  return [...byRow(series).entries()].map(([iRow, items]) => {
    const traces = [];
    for (const { s, span } of items) {
      const look = looks(s, span.spf);
      const [a, b] = span.surfaces;
      if (fill && a && b) {
        // The section closed round both surfaces and filled, under its lines
        traces.push({
          x: [...a.x, ...[...b.x].reverse()], y: [...a.y, ...[...b.y].reverse()],
          mode: "lines", fill: "toself", fillcolor: rgba(look.colour, 0.12),
          line: { width: 0 }, hoverinfo: "skip", showlegend: false,
          meta: { spf: look.key, clark: false },
        });
      }
      span.surfaces.forEach((surface, i) => traces.push(line(surface.x, surface.y, look,
        { showlegend: i === 0 })));
    }

    // Framed off the curves, with room for the arrows below, as _finish
    const curves = items.flatMap(({ span }) => span.surfaces);
    const xs = curves.flatMap((c) => c.x).filter((v) => v !== null);
    const ys = curves.flatMap((c) => c.y).filter((v) => v !== null);
    const mpMin = Math.min(...xs), mpMax = Math.max(...xs);
    const thMin = Math.min(...ys), thMax = Math.max(...ys);
    const extent = mpMax - mpMin;
    const length = 0.32 * extent;
    const gy = thMin - 0.1 * extent - length;
    const pad = 0.15 * length;
    const arrow = (x, y, ax, ay) => ({
      x, y, ax, ay, xref: "x", yref: "y", axref: "x", ayref: "y", text: "",
      showarrow: true, arrowhead: 2, arrowsize: 1.2, arrowwidth: 1.5, arrowcolor: "#4d4d4d",
    });

    const layout = baseLayout(`Row ${iRow} Sections`, "", "");
    layout.xaxis = { visible: false, range: [mpMin - 0.12 * extent, mpMax + 0.05 * extent] };
    layout.yaxis = { visible: false, range: [gy - 0.1 * extent, thMax + 0.05 * extent],
      scaleanchor: "x", scaleratio: 1 };
    layout.legend = { x: 1, y: 1, xanchor: "left", yanchor: "top" };
    layout.margin = { l: 10, r: 80, t: 40, b: 10 };
    layout.annotations = [
      arrow(mpMin + length, gy, mpMin, gy),
      arrow(mpMin, gy + length, mpMin, gy),
      { x: mpMin + length, y: gy - pad, text: "<i>m</i>'", showarrow: false, yanchor: "top" },
      { x: mpMin - pad, y: gy + length, text: `<i>${THETA}</i>`, showarrow: false, xanchor: "right" },
    ];
    layout.showlegend = true;
    return { traces, layout };
  });
}

// ANNULUS: the meridional view, axes off and to scale

function annulusFigures(series, { fill = false } = {}) {
  const one = alone(series);
  const traces = [];
  const xs = (points) => points.map((p) => p[0]);
  const rs = (points) => points.map((p) => p[1]);
  for (const s of series) {
    const { hub, casing, cuts, blades, ends } = s.data;
    const wall = one ? "black" : s.colour;
    const settings = s.settings || {};
    if (fill) {
      // The passage, then each blade row between its leading and trailing
      // edges, filled under the lines
      traces.push({
        x: [...xs(casing), ...xs(hub).reverse()], y: [...rs(casing), ...rs(hub).reverse()],
        mode: "lines", fill: "toself", fillcolor: one ? "#eaf0f7" : rgba(s.colour, 0.06),
        line: { width: 0 }, hoverinfo: "skip", showlegend: false,
      });
      if (settings.show_blades !== false) {
        for (let i = 0; i + 3 < blades.length; i += 4) {
          const le = blades[i].xr, te = blades[i + 3].xr;
          traces.push({
            x: [...xs(le), ...xs(te).reverse()], y: [...rs(le), ...rs(te).reverse()],
            mode: "lines", fill: "toself", fillcolor: "rgba(110,110,110,0.28)",
            line: { width: 0 }, hoverinfo: "skip", showlegend: false,
          });
        }
      }
    }
    const plain = (points, colour, dash, width, extra = {}) => ({
      x: xs(points), y: rs(points), mode: "lines", hoverinfo: "skip", showlegend: false,
      legendgroup: s.name, line: { color: colour, dash, width }, ...extra,
    });
    for (const cut of cuts) traces.push(plain(cut.xr, one ? COLOURS[0] : s.colour, "solid", 1.5));
    // Blade rows before the hub and casing, so those stay on top
    if (settings.show_blades !== false) {
      for (const blade of blades) traces.push(plain(blade.xr, one ? GREY : rgba(s.colour, 0.6), "solid", 1));
    }
    traces.push(plain(hub, wall, "solid", 2, { name: s.name, showlegend: !one }));
    traces.push(plain(casing, wall, "solid", 2));
    // Dotted lines closing the annulus at inlet and exit
    for (const end of ends) traces.push(plain(end.xr, wall, "dot", 1.2));
    if (settings.show_axis) {
      traces.push(plain([[hub[0][0], 0], [hub[hub.length - 1][0], 0]], "black", "dashdot", 1));
    }
  }
  // Ranges from the lines drawn, padded: left to autorange, the equal aspect
  // took a sliver at the inlet
  const points = series.flatMap((s) => [...s.data.hub, ...s.data.casing,
    ...(s.settings && s.settings.show_axis ? [[s.data.hub[0][0], 0]] : [])]);
  const px = points.map((q) => q[0]), pr = points.map((q) => q[1]);
  const pad = 0.05 * Math.max(Math.max(...px) - Math.min(...px), Math.max(...pr) - Math.min(...pr));
  const layout = baseLayout("Annulus", "", "");
  layout.xaxis = { visible: false };
  layout.yaxis = { visible: false };
  layout.margin = { l: 10, r: 10, t: 40, b: 10 };
  layout.showlegend = !one;
  return [{ traces, layout, equal: {
    x: [Math.min(...px) - pad, Math.max(...px) + pad],
    y: [Math.min(...pr) - pad, Math.max(...pr) + pad],
  } }];
}

// Keep a figure the size of its panel, which Plotly's own `responsive` does
// only when the window resizes, not when the panel does. With `equal`, a box
// {x, y}, the ranges are set too, to show that box to one scale on both axes:
// Plotly's scaleanchor did not hold for the annulus, a long thin box.
function followSize(div, equal) {
  const fit = () => {
    if (!div.isConnected || !div._fullLayout) return;
    Plotly.Plots.resize(div);
    if (!equal) return;
    const size = div._fullLayout._size;
    if (!size.w || !size.h) return;
    const dx = equal.x[1] - equal.x[0], dy = equal.y[1] - equal.y[0];
    const scale = Math.max(dx / size.w, dy / size.h);
    const cx = (equal.x[0] + equal.x[1]) / 2, cy = (equal.y[0] + equal.y[1]) / 2;
    const hx = (scale * size.w) / 2, hy = (scale * size.h) / 2;
    Plotly.relayout(div, { "xaxis.range": [cx - hx, cx + hx], "yaxis.range": [cy - hy, cy + hy] });
  };
  let waiting = false;
  new ResizeObserver(() => {
    if (waiting) return;
    waiting = true;
    requestAnimationFrame(() => { waiting = false; fit(); });
  }).observe(div);
  fit();
}

// CONVERGENCE: residuals, then the three integral errors side by side

const RESIDUALS = ["rho", "rhoVx", "rhoVr", "rhorVt", "rhoe"];

function convergenceFigures(series) {
  const one = alone(series);
  const resid = [];
  for (const s of series) {
    RESIDUALS.forEach((name, i) => {
      const label = one ? name : `${s.name} ${name}`;
      resid.push({
        x: s.data.step, y: s.data.residual.map((row) => row[i]), mode: "lines", name: label,
        line: { color: one ? COLOURS[i] : s.colour, dash: one ? "solid" : DASHES[i], width: 1.6 },
        hovertemplate: `${label}<br>step %{x}<br>%{y:.3e}<extra></extra>`,
      });
    });
  }
  const first = baseLayout("Convergence History", "Step", "Residual");
  first.yaxis.type = "log";
  first.yaxis.exponentformat = "power";

  // Each error in its own panel, titled with the quantity and no axis labels,
  // on a fixed four decades of size or, linear, symmetric about zero
  const semilogy = series[0].settings.semilogy !== false;
  const panels = [["err_mass", `Mass, ${EPSILON}`], ["err_work", `Work, ${PSI}`],
    ["err_loss", `Loss, ${ZETA}`]];
  const errors = [];
  const layout = baseLayout("", "", "");
  layout.margin = { l: 50, r: 15, t: 40, b: 50 };
  layout.annotations = [];
  const steps = series.flatMap((s) => s.data.step);
  const stepRange = [Math.min(...steps), Math.max(...steps)];
  panels.forEach(([field, title], k) => {
    const n = k === 0 ? "" : String(k + 1);
    const lo = k * 0.355, hi = lo + 0.29;
    layout[`xaxis${n}`] = { domain: [lo, hi], anchor: `y${n}`, zeroline: false,
      ...(stepRange[1] > stepRange[0] ? { range: stepRange } : {}) };
    const values = series.map((s) => s.data[field]);
    if (semilogy) {
      // Decades only, as the report's NullLocator leaves the minor ticks bare
      layout[`yaxis${n}`] = { anchor: `x${n}`, type: "log", range: [-2, 2], dtick: 1,
        exponentformat: "power", zeroline: false };
    } else {
      const top = finiteMax(values.map(absolute));
      const extent = Number.isFinite(top) ? Math.max(1.05 * top, 2) : 2;
      layout[`yaxis${n}`] = { anchor: `x${n}`, range: [-extent, extent], zeroline: false };
    }
    layout.annotations.push({ text: title, x: (lo + hi) / 2, y: 1.02, xref: "paper",
      yref: "paper", xanchor: "center", yanchor: "bottom", showarrow: false, font: { size: 13 } });
    series.forEach((s, i) => {
      // Exact zeros, as the final work and loss are, are left out of a log axis
      const y = semilogy ? s.data[field].map((v) => (v === null || v === 0 ? null : Math.abs(v)))
        : s.data[field];
      errors.push({
        x: s.data.step, y, mode: "lines", name: s.name, xaxis: `x${n}`, yaxis: `y${n}`,
        legendgroup: s.name, showlegend: !one && k === 0,
        line: { color: one ? COLOURS[0] : s.colour, width: 1.6 },
        hovertemplate: `${s.name}<br>step %{x}<br>%{y:.3g}%<extra></extra>`,
      });
    });
  });
  layout.showlegend = !one;
  return [{ traces: resid, layout: first }, { traces: errors, layout, wide: true }];
}

// THE PAGE'S PLOTS

const FIGURES = {
  annulus: (series) => annulusFigures(series, { fill: true }),
  sections: (series) => sectionsFigures(series, { fill: true }),
  surface: surfaceFigures,
  yplus: yplusFigures,
  thickness: thicknessFigures,
  camber: camberFigures,
  convergence: convergenceFigures,
};

// In page order: the machine at the top, then the flow, the blades and the
// march, each under its heading
const GROUPS = [
  { heading: null, types: ["annulus", "sections"], hero: true },
  { heading: "Flow", types: ["surface", "yplus"] },
  { heading: "Blades", types: ["thickness", "camber"] },
  { heading: "Convergence", types: ["convergence"] },
];

// A run's saved plot of one type, {settings, data}, kept until a rescan
let plotCache = new Map();

function plotOf(id, type) {
  const key = `${id}\n${type}`;
  if (!plotCache.has(key)) {
    const request = api(`/api/plot?run=${encodeURIComponent(id)}&type=${type}`);
    request.catch(() => plotCache.delete(key));
    plotCache.set(key, request);
  }
  return plotCache.get(key);
}

// Draw every plot type `runs` saved into `container`, in GROUPS order, with
// one bar of tick boxes for span fractions over all of them. `runs` is
// [{id, name, colour}].
async function drawPlots(container, runs) {
  const types = GROUPS.flatMap((g) => g.types);
  const loaded = {};
  const missing = [];
  await Promise.all(types.flatMap((type) => runs.map(async (run, i) => {
    try {
      const { settings, data } = await plotOf(run.id, type);
      (loaded[type] = loaded[type] || [])[i] = { ...run, settings, data, compared: runs.length > 1 };
    } catch (err) {
      if (!String(err.message).startsWith("not found")) missing.push(`${run.id} ${type}: ${err.message}`);
    }
  })));

  const divs = [];
  const redraw = () => {
    for (const div of divs) Plotly.restyle(div, { visible: div.data.map(traceVisible) });
  };
  const spfs = new Set();
  let clark = false;
  for (const series of Object.values(loaded)) {
    for (const s of series.filter(Boolean)) {
      for (const span of s.data.spans || []) {
        if (s.data.spans) spfs.add(spfKey(span.spf));
        if ((span.target || []).length || (span.samples || []).length) clark = true;
      }
    }
  }
  const box = (checked, onchange, text) => el("label", {},
    el("input", { type: "checkbox", ...(checked ? { checked: "" } : {}),
      onchange: (e) => { onchange(e.target.checked); redraw(); } }),
    ` ${text}`);
  const bar = el("div", { class: "filters plotbar" }, "Span fractions:",
    ...[...spfs].sort((a, b) => a - b).map((spf) => box(!hiddenSpf.has(spf), (on) => {
      if (on) hiddenSpf.delete(spf);
      else hiddenSpf.add(spf);
    }, Number(spf).toFixed(2))),
    clark ? box(showClark, (on) => { showClark = on; }, "Clark target and samples") : "");

  container.replaceChildren();
  if (missing.length) container.append(el("p", { class: "error" }, missing.join("; ")));
  // Every panel is placed before any is drawn: a figure takes the size of
  // its panel when drawn, and the first panel of a grid is the whole width
  // until the rest arrive
  const pending = [];
  for (const group of GROUPS) {
    const specs = group.types.flatMap((type) =>
      loaded[type] ? FIGURES[type](loaded[type].filter(Boolean)) : []);
    if (!specs.length) continue;
    if (group.heading) container.append(el("h3", {}, group.heading));
    const grid = el("div", { class: group.hero ? "panels hero" : "panels" });
    container.append(grid);
    if (group.hero) container.append(bar);
    for (const spec of specs) {
      const div = el("div", { class: spec.wide ? "panel wide" : "panel" });
      grid.append(div);
      pending.push({ div, spec, hero: group.hero });
    }
  }
  for (const { div, spec, hero } of pending) {
    for (const trace of spec.traces) trace.visible = traceVisible(trace);
    Plotly.newPlot(div, spec.traces, spec.layout,
      { displaylogo: false, displayModeBar: hero ? false : "hover" });
    followSize(div, spec.equal);
    divs.push(div);
  }
  const drawn = pending.length;
  if (!bar.isConnected && spfs.size) container.prepend(bar);
  if (!drawn) container.append(el("p", {}, "No plots saved that the page can draw."));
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
    await drawPlots(plotsBox, [{ id, name: id || "(root)", colour: COLOURS[0] }]);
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
  const colourOf = (i) => COLOURS[i % COLOURS.length];
  main.replaceChildren(
    el("h2", {}, `Comparing ${runs.length} runs`),
    el("p", {}, ...runs.flatMap((run, i) => [
      el("span", { style: `color:${colourOf(i)}` }, "--- "),
      runLink(run.id), ` ${label(run, columns)}; `,
    ])),
    box,
  );
  // Named by id: what they differ in is listed above, and too long for a
  // legend once a sweep moves more than a knob or two
  await drawPlots(box, runs.map((run, i) => ({
    id: run.id, name: run.id || "(root)", colour: colourOf(i),
  })));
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
  plotCache = new Map();
  route();
});

window.addEventListener("hashchange", route);

loadRuns(false).then(route).catch((err) => {
  main.replaceChildren(el("p", { class: "error" }, err.message));
});
