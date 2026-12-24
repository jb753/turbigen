// Prototype run browser, on plots.js: a table of runs, a page per run, and an overlay of
// the isentropic Mach number of several. Routing is by URL hash, so any view
// can be bookmarked: #, #run/<id>, #compare/<id>,<id>,...

"use strict";

const STATUSES = ["NONE", "DIVERGED", "UNSETTLED", "SETTLED"];

const state = {
  columns: [],
  runs: [],
  groups: [],
  byId: new Map(),
  // Filters and selection survive moving between pages
  statuses: new Set(STATUSES),
  kind: "",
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

// What any run has, whatever its machine: always shown, beside its status
const GENERAL = [
  { key: "iterations", label: "iters", format: (n) => fmt(n) },
  { key: "elapsed", label: "solve time", format: fmtDuration },
  { key: "finished", label: "finished", format: fmtTime },
];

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

// Whether the rows are of more than one type of mean line. Their design
// variables and results are then different quantities, so no column of them
// is shown: each would be empty for most of the rows
function mixedKinds(rows) {
  return new Set(rows.map((run) => run.mean_line).filter((kind) => kind !== null)).size > 1;
}

// The columns not shown for these rows
function hiddenColumns(rows) {
  return mixedKinds(rows) ? new Set(state.columns) : uniformColumns(rows);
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
  for (const { key, label, format } of GENERAL) {
    widths[key] = Math.max(widest(runs.map((run) => format(run[key])), "body"),
      widest([`${label} ^`], "head"));
  }
  return widths;
}

// ---------------------------------------------------------------------------
// DATA

// Everything the page reads is a file, laid out as the runs are on disk:
// runs.json beside the page, and each run's files at its own path below. So
// the live server and a static host of an export serve the same page, and
// every address is relative, for a host that puts it below a path of its own

async function api(path) {
  const response = await fetchFile(path);
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || response.statusText);
  return body;
}

// The directories that may hold a run's files, the one holding its answer
// first: for an iterate still going, the last iteration answered
runDirs = (id) => {
  const run = state.byId.get(id);
  const answered = run && run.answered_by !== null ? run.answered_by : id;
  return answered === id ? [id] : [answered, id];
};

async function loadRuns(rescan) {
  const listing = await api("runs.json" + (rescan ? "?rescan=1" : ""));
  // Scanning again needs the live server; an export is what it was
  document.getElementById("rescan").hidden = !listing.live;
  // Each run's values come in column order, null where it has none, and are
  // keyed by column here, as the rest of the page reads them
  const paths = listing.columns.map((c) => c.path);
  for (const run of listing.runs) {
    run.params = Object.fromEntries(paths.map((path, i) => [path, run.params[i]]));
  }
  state.columns = listing.columns.map((c) => c.path);
  state.owned = new Set(listing.columns.filter((c) => c.fold).map((c) => c.path));
  state.runs = listing.runs;
  state.groups = listing.groups;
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

// Seconds as 45 s, 12.3 min or 2.1 h
function fmtDuration(seconds) {
  if (seconds === null || seconds === undefined) return "";
  if (seconds < 60) return `${Math.round(seconds)} s`;
  return seconds < 3600 ? `${(seconds / 60).toFixed(1)} min` : `${(seconds / 3600).toFixed(1)} h`;
}

// An ISO time as 2026-12-15 19:35, where the reader is
function fmtTime(iso) {
  if (!iso) return "";
  const time = new Date(iso);
  const two = (n) => String(n).padStart(2, "0");
  return `${time.getFullYear()}-${two(time.getMonth() + 1)}-${two(time.getDate())} `
    + `${two(time.getHours())}:${two(time.getMinutes())}`;
}

function runLink(id) {
  return el("a", { href: `#run/${encodeURIComponent(id)}` }, id || "(root)");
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
    if (state.kind && run.mean_line !== state.kind) return false;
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
      : GENERAL.some((column) => column.key === state.sortKey) ? run[state.sortKey]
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

  // Only where there is a choice: the columns of one type show once the rows
  // are all of it
  const kinds = [...new Set(state.runs.map((run) => run.mean_line).filter(Boolean))].sort();
  const kindSelect = kinds.length < 2 ? [] : [el("label", {}, "mean line ", el("select", {
    onchange: (e) => { state.kind = e.target.value; renderTable(); },
  }, el("option", { value: "" }, "(any)"),
    ...kinds.map((kind) =>
      el("option", { value: kind, ...(kind === state.kind ? { selected: "" } : {}) }, kind))))];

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
    ...kindSelect,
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

// Whether the table on the page sorts by a click on a header: the table of
// all runs does, the few rows on a run's page or a comparison do not
let sortable = true;

function sortArrow(key) {
  return sortable && state.sortKey === key ? (state.sortDir > 0 ? " ^" : " v") : "";
}

function header(key, text, rowspan) {
  return el("th", {
    class: key === "id" ? "id" : "", title: key, rowspan,
    onclick: sortable ? () => sortBy(key) : undefined,
  }, text + sortArrow(key));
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
    return el("th", { ...attrs, onclick: sortable ? () => sortBy(node.path) : undefined },
      headerLabel(node.label, sortArrow(node.path)));
  }
  if (cell.strip) {
    return el("th", { ...attrs, class: `${attrs.class} strip`, onclick: () => toggleFold(node, false) },
      foldBox(false), headerLabel(node.label));
  }
  return el("th", { ...attrs, onclick: () => toggleFold(node, true) },
    foldBox(true), headerLabel(node.label));
}

// A tick box adding the run to those to compare
function selectBox(run) {
  return el("input", {
    type: "checkbox", ...(state.selected.has(run.id) ? { checked: "" } : {}),
    onchange: (e) => {
      if (e.target.checked) state.selected.add(run.id);
      else state.selected.delete(run.id);
      const button = document.getElementById("compare");
      if (button) updateCompare(button);
    },
  });
}

// The body: a cell for every node of the column tree, hidden or not. Built
// when the rows change (filter, sort, rescan), never on a fold. The first
// cell of each row holds what `lead` gives for its run.
function tableBody(rows, lead) {
  return el("tbody", {}, ...rows.map((run) => el("tr", {},
    el("td", {}, lead(run)),
    el("td", { class: run.parent !== null ? "id child" : "id" }, runLink(run.id)),
    el("td", { class: `status-${run.status}` }, run.status.toLowerCase()),
    ...GENERAL.map(({ key, format }) => el("td", {}, format(run[key]))),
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
    ...GENERAL.map(({ key }) => state.widths[key]),
    ...columns.map((c) => state.widths[c.node.col])];
  const colgroup = el("colgroup", {}, ...widths.map((w) => el("col", { style: `width: ${w}px` })));
  table.style.width = `${widths.reduce((a, b) => a + b, 0)}px`;

  const headRows = headerRows(columns);
  const nRows = headRows.length;
  const head = el("thead", {}, ...headRows.map((cells, i) => el("tr", {},
    ...(i === 0 ? [el("th", { rowspan: nRows }), header("id", "run", nRows),
      header("status", "status", nRows),
      ...GENERAL.map(({ key, label }) => header(key, label, nRows))] : []),
    ...cells.map(treeHeader))));

  table.querySelector("colgroup").replaceWith(colgroup);
  table.querySelector("thead").replaceWith(head);
}

let focusSearch = false;

// The rows given under the column tree; applyFolds draws its header once
// it is on the page
function runTable(rows, lead) {
  return el("table", { class: "runs table table-sm table-hover", onmousemove: stripTooltip },
    el("colgroup"), el("thead"), tableBody(rows, lead));
}

function renderTable(keepFocus) {
  unpin();
  sortable = true;
  focusSearch = Boolean(keepFocus);
  const rows = visibleRuns();
  state.uniform = hiddenColumns(rows);
  const same = state.uniform.size;
  const hidden = mixedKinds(rows)
    ? ", of different mean lines: choose one to see its design and results"
    : same ? `, hiding ${same} column${same === 1 ? "" : "s"} the same in all` : "";
  main.replaceChildren(filters(),
    el("p", {}, `${rows.length} shown${hidden}`),
    runTable(rows, selectBox));
  applyFolds();
  if (focusSearch) {
    const search = main.querySelector("input[type=search]");
    search.focus();
    search.setSelectionRange(search.value.length, search.value.length);
  }
}

// ---------------------------------------------------------------------------
// ONE RUN

// Where drawPlots puts things: one after another in `box`, under headings
function inOrder(box) {
  return {
    width: () => main.clientWidth,
    start: () => box.replaceChildren(),
    bar: (node) => box.append(node),
    group: (group) => {
      if (group.heading) box.append(el("h3", {}, group.heading));
      return box;
    },
    note: (node) => box.append(node),
  };
}

// One of the run's files, folded, fetched the first time it is opened
function filePanel(id, name) {
  const text = el("pre", {}, "Loading...");
  const panel = el("details", { class: "log" }, el("summary", {}, name), text);
  panel.addEventListener("toggle", async () => {
    if (!panel.open || panel.dataset.loaded) return;
    panel.dataset.loaded = "1";
    const response = await fetchRunFile(id, name);
    text.textContent = response ? await response.text() : `No ${name} found.`;
  });
  return panel;
}

async function renderRun(id) {
  const run = state.byId.get(id);
  if (!run) {
    main.replaceChildren(el("p", { class: "error" }, `No run ${id}`));
    return;
  }

  // The run's row of the table, with the columns the table shows: those
  // that vary over its filter, and any where this run differs from them; or
  // all that this run has a value in, if those are of different mean lines
  sortable = false;
  const around = [...visibleRuns(), run];
  state.uniform = mixedKinds(around)
    ? new Set(state.columns.filter((c) => run.params[c] === null || run.params[c] === undefined))
    : uniformColumns(around);
  const plotsBox = el("div", {}, "Loading plots...");

  main.replaceChildren(
    el("h2", {}, id || "(root)", " ",
      el("span", { class: `status-${run.status}` }, run.status.toLowerCase())),
    el("p", {},
      run.parent !== null ? el("span", {}, "Part of ", runLink(run.parent), ". ") : "",
      run.answered_by && run.answered_by !== run.id
        ? el("span", {}, "Answer from ", runLink(run.answered_by), ". ") : "",
      run.post ? "" : "No post.json.gz stamped as this design."),
    pinned(runTable([run], selectBox)),
    plotsBox,
    filePanel(id, "output.yaml"),
    filePanel(id, "log_turbigen.txt"),
  );
  applyFolds();

  try {
    await drawPlots(inOrder(plotsBox), [{ id, name: id || "(root)", colour: COLOURS[0] }],
      state.groups);
  } catch (err) {
    plotsBox.replaceChildren(el("p", { class: "error" }, err.message));
  }
}

// ---------------------------------------------------------------------------
// COMPARING RUNS

// The rows of a run's page or a comparison, kept at the top of the window
// while the plots scroll under them, with the span fraction bar held just
// below. The row's height
// changes as groups fold, so the bar follows it.
let pinObserver = null;

function pinned(table) {
  const box = el("div", { class: "pinned" }, table);
  if (pinObserver) pinObserver.disconnect();
  pinObserver = new ResizeObserver(() => {
    document.documentElement.style.setProperty("--pinned-height", `${box.offsetHeight}px`);
  });
  pinObserver.observe(box);
  return box;
}

// Nothing pinned: the bar goes back to the top of the window
function unpin() {
  if (pinObserver) pinObserver.disconnect();
  pinObserver = null;
  document.documentElement.style.setProperty("--pinned-height", "0px");
}

async function renderCompare(ids) {
  const runs = ids.map((id) => state.byId.get(id)).filter(Boolean);
  const box = el("div", {}, "Loading...");
  const colourOf = (i) => COLOURS[i % COLOURS.length];
  const colours = new Map(runs.map((run, i) => [run.id, colourOf(i)]));
  // The key to the plots: the runs' rows, with only the columns where they
  // differ, each led by a stroke of its colour
  sortable = false;
  state.uniform = hiddenColumns(runs);
  main.replaceChildren(
    el("h2", {}, `Comparing ${runs.length} runs`),
    pinned(runTable(runs, (run) => el("span", { class: "swatch", style: `border-color: ${colours.get(run.id)}` }))),
    box,
  );
  applyFolds();
  // Named by id in the plots' legends: what they differ in is in the table
  await drawPlots(inOrder(box), runs.map((run, i) => ({
    id: run.id, name: run.id || "(root)", colour: colourOf(i),
  })), state.groups);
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
  reportCache = new Map();
  route();
});

window.addEventListener("hashchange", route);

loadRuns(false).then(route).catch((err) => {
  main.replaceChildren(el("p", { class: "error" }, err.message));
});
