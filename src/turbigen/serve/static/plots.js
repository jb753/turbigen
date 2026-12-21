// Draws the plots a run's report saved, from its post.json.gz, into whatever page
// loads this: the run browser, whose app.js calls drawPlots, or a page of
// documentation holding what `python -m turbigen.serve DIR --export OUT --rst`
// wrote, whose plots are drawn as it loads. Needs Plotly loaded before it, and
// plots.css.

"use strict";

// ---------------------------------------------------------------------------
// FILES

// Files an export put in the page itself, {path: base 64 of gzip}, so that it
// opens from disk, where a browser lets a page read nothing beside it
const embeddedBlock = document.getElementById("embedded");
const EMBEDDED = embeddedBlock ? JSON.parse(embeddedBlock.textContent) : null;

// A file as `fetch` would give it, from the page if it holds its files: then
// `path`, not `url`, names it, and one it does not hold is not found
async function fetchFile(path, url = path) {
  if (!EMBEDDED) return fetch(url);
  if (!Object.hasOwn(EMBEDDED, path)) return new Response(null, { status: 404 });
  const bytes = Uint8Array.from(atob(EMBEDDED[path]), (c) => c.charCodeAt(0));
  return new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip")));
}

// Where a run's file `name` is, in directory `dir` relative to the runs' root
function fileUrl(dir, name) {
  return dir ? `${dir.split("/").map(encodeURIComponent).join("/")}/${name}` : name;
}

// The directories that may hold a run's files: its own, unless the page knows
// better and puts a function of its own here
let runDirs = (id) => [id];

// The first of a run's copies of file `name` that exists, or null
async function fetchRunFile(id, name) {
  for (const dir of runDirs(id)) {
    const response = await fetchFile(dir ? `${dir}/${name}` : name, fileUrl(dir, name));
    if (response.ok) return response;
  }
  return null;
}

// ---------------------------------------------------------------------------
// ELEMENTS

// The Bootstrap class a control takes when it is given none of its own
function controlClass(tag, type) {
  if (tag === "button") return "btn btn-sm btn-outline-primary";
  if (tag === "select") return "form-select form-select-sm";
  if (tag !== "input") return null;
  if (type === "checkbox") return "form-check-input mt-0 me-1";
  return "form-control form-control-sm";
}

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  const control = attrs.class === undefined && controlClass(tag, attrs.type);
  if (control) node.className = control;
  for (const [key, value] of Object.entries(attrs)) {
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (value !== undefined && value !== null) node.setAttribute(key, value);
  }
  for (const child of children) {
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

// ---------------------------------------------------------------------------
// TEXT WIDTHS

// The fonts and padding of the cells of a table, read once from a hidden sample table
let metrics = null;

function cellMetrics() {
  if (!metrics) {
    const td = el("td", {}, "0"), th = el("th", { class: "group" }, "0");
    const sample = el("table", { class: "runs table table-sm", style: "position: absolute; visibility: hidden" },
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
// once, plus the cell's padding. Every digit, hyphen and colon as a 0: the
// table's figures are all of one width, which the canvas does not know
function widest(texts, kind) {
  const { canvas, [kind]: cell } = cellMetrics();
  canvas.font = cell.font;
  let width = 0;
  const zeros = texts.map((text) => String(text).replace(/[-:\d]/g, "0"));
  for (const text of new Set(zeros)) width = Math.max(width, canvas.measureText(text).width);
  return Math.ceil(width + cell.pad);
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

// The house style, after turbigen.mplstyle: FreeSans at one size for text and
// titles alike, a black frame on all four sides with ticks out on the bottom
// and left only, no grid, a framed legend in smaller text. Sizes are scaled
// from the 3.4 inch figure the style is for to a panel on screen.
// The page's one text size, which the plots take too: as the body text comes
// out, in pixels, since the page sets it in rem and Plotly wants a number
const TEXT = parseFloat(getComputedStyle(document.body).fontSize) || 14;

// Figures in FreeSans, or the Helvetica clone the system has instead, as
// turbigen-brand.css lists them for the docs' figures too
const HOUSE_FONT = getComputedStyle(document.documentElement)
  .getPropertyValue("--turbigen-font-figure").trim()
  || "FreeSans, 'Liberation Sans', Arial, Helvetica, sans-serif";
const HOUSE_AXIS = {
  showgrid: false, zeroline: false,
  showline: true, mirror: true, linecolor: "black", linewidth: 1,
  ticks: "outside", ticklen: 5, tickwidth: 1, tickcolor: "black", automargin: true,
};

// Put the house style under whatever `layout` already sets, on every axis it
// shows
function house(layout) {
  layout.font = { family: HOUSE_FONT, size: TEXT, color: "black", ...(layout.font || {}) };
  layout.paper_bgcolor = "white";
  layout.plot_bgcolor = layout.plot_bgcolor || "white";
  if (layout.title && layout.title.text) {
    layout.title.font = { size: TEXT, ...(layout.title.font || {}) };
  }
  layout.legend = {
    font: { size: TEXT }, bgcolor: "rgba(255,255,255,0.8)", bordercolor: "#cccccc",
    borderwidth: 1, ...(layout.legend || {}),
  };
  for (const key of Object.keys(layout)) {
    if (/^[xy]axis\d*$/.test(key) && layout[key].visible !== false) {
      layout[key] = { ...HOUSE_AXIS, ...layout[key] };
    }
  }
  for (const note of layout.annotations || []) {
    if (!note.showarrow) note.font = { size: TEXT, ...(note.font || {}) };
  }
  return layout;
}

// What every figure shares: room for a horizontal legend; the look is house()
function baseLayout(title, xlabel, ylabel) {
  return {
    title: { text: title },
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
      // The total; or, for a distribution that differs between the surfaces,
      // each half doubled to the same scale, both in the span's style
      const same = span.t_s.every((t, i) => Math.abs(t - span.t_p[i]) <= 1e-8 + 1e-5 * Math.abs(span.t_p[i]));
      if (same) return [line(span.s, span.t_s.map((t, i) => t + span.t_p[i]), look)];
      return [
        line(span.s, span.t_s.map((t) => 2 * t), look, { hovertemplate:
          `${look.name} suction<br>%{x:.3f}, %{y:.4g}<extra></extra>` }),
        line(span.s, span.t_p.map((t) => 2 * t), look, { showlegend: false, hovertemplate:
          `${look.name} pressure<br>%{x:.3f}, %{y:.4g}<extra></extra>` }),
      ];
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
  for (const s of series) {
    const { hub, casing, cuts, blades, outlines, ends } = s.data;
    const wall = one ? "black" : s.colour;
    const settings = s.settings || {};
    if (fill) {
      // The passage, then each blade row, filled under the lines
      traces.push({
        x: [...casing.x, ...[...hub.x].reverse()], y: [...casing.r, ...[...hub.r].reverse()],
        mode: "lines", fill: "toself", fillcolor: one ? "#eaf0f7" : rgba(s.colour, 0.06),
        line: { width: 0 }, hoverinfo: "skip", showlegend: false,
      });
      if (settings.show_blades !== false) {
        for (const outline of outlines) {
          traces.push({
            x: outline.x, y: outline.r,
            mode: "lines", fill: "toself", fillcolor: "rgba(110,110,110,0.28)",
            line: { width: 0 }, hoverinfo: "skip", showlegend: false,
          });
        }
      }
    }
    const plain = (line, colour, dash, width, extra = {}) => ({
      x: line.x, y: line.r, mode: "lines", hoverinfo: "skip", showlegend: false,
      legendgroup: s.name, line: { color: colour, dash, width }, ...extra,
    });
    for (const cut of cuts) traces.push(plain(cut, one ? COLOURS[0] : s.colour, "solid", 1.5));
    // Blade rows before the hub and casing, so those stay on top
    if (settings.show_blades !== false) {
      for (const blade of blades) traces.push(plain(blade, one ? GREY : rgba(s.colour, 0.6), "solid", 1));
    }
    traces.push(plain(hub, wall, "solid", 2, { name: s.name, showlegend: !one }));
    traces.push(plain(casing, wall, "solid", 2));
    // Dotted lines closing the annulus at inlet and exit
    for (const end of ends) traces.push(plain(end, wall, "dot", 1.2));
    if (settings.show_axis) {
      traces.push(plain({ x: [hub.x[0], hub.x[hub.x.length - 1]], r: [0, 0] }, "black", "dashdot", 1));
    }
  }
  // Ranges from the lines drawn, padded: left to autorange, the equal aspect
  // took a sliver at the inlet
  const px = series.flatMap((s) => [...s.data.hub.x, ...s.data.casing.x]);
  const pr = series.flatMap((s) => [...s.data.hub.r, ...s.data.casing.r,
    ...(s.settings && s.settings.show_axis ? [0] : [])]);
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

  // Each error in its own panel, titled with the quantity, in percent: its size
  // on a fixed four decades, or signed and linear, symmetric about zero. The
  // saved errors are fractions
  const semilogy = series[0].settings.semilogy !== false;
  const panels = [["err_mass", `Mass Error, <i>${EPSILON}</i>/%`],
    ["err_work", `Work Error, <i>${PSI}</i>/%`], ["err_loss", `Loss Error, <i>${ZETA}</i>/%`]];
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
      title: { text: "Step" },
      ...(stepRange[1] > stepRange[0] ? { range: stepRange } : {}) };
    const values = series.map((s) => s.data[field].map((v) => (v === null ? null : 100 * v)));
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
      yref: "paper", xanchor: "center", yanchor: "bottom", showarrow: false, font: { size: TEXT } });
    series.forEach((s, i) => {
      // Exact zeros, as the final work and loss are, are left out of a log axis
      const y = semilogy ? s.data[field].map((v) => (v === null || v === 0 ? null : 100 * Math.abs(v)))
        : s.data[field].map((v) => (v === null ? null : 100 * v));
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

// Below tolerance in blues, darker the further inside it; above in reds,
// darker the further out; a hard step at one, since crossing it is what
// converged means. Grey, the plot's background, is no data: a knob with no
// tolerance, or one not measured that iteration.
// Pale, for black figures to read on them
const TOLERANCE_SCALE = [[0, "#94bfe0"], [0.5, "#eaf3f9"], [0.5, "#fdeee6"], [1, "#ec9c90"]];
const NO_DATA = "#efefef";
const ROW = Math.round(2.2 * TEXT);  // px, the height of a knob's row
const CELL_WIDTH = Math.round(5.4 * TEXT);  // px, the widest a cell is, room for an error and a dot
const CELL_TEXT = Math.round(4.2 * TEXT);  // px, the narrowest that an error fits in
const RIGHT = Math.round(16.5 * TEXT);  // px, for the brackets, the iterators' names and the colour bar

// An error to three figures in as few characters as it takes
function shortError(e) {
  const size = Math.abs(e);
  if (size > 0 && (size < 0.001 || size >= 10000)) return e.toExponential(1).replace("e+", "e");
  return String(Number(e.toPrecision(3)));
}

// One run's loop at a glance: a row per knob, grouped by iterator, a column
// per iteration, shaded by |error| / tolerance on a log scale from 0.01 to
// 100 with the error itself written in, in the knob's own units, and a dot in
// the corner where the step taken from that iteration was clipped
function iterationHeatmap(s, one) {
  const rows = [];
  const groups = [];
  for (const group of s.data.groups) {
    const first = rows.length;
    for (const page of group.pages) {
      for (const knob of page.knobs) rows.push({ ...knob, tolerance: page.tolerance });
    }
    if (rows.length > first) groups.push({ name: group.iterator, first, last: rows.length - 1 });
  }
  const n = s.data.n;
  const iterations = Array.from({ length: n }, (_, i) => i);
  const z = [], text = [], errors = [];
  for (const row of rows) {
    z.push(iterations.map((i) => {
      const e = row.error[i];
      if (e === null || e === undefined || !row.tolerance) return null;
      return Math.min(Math.max(Math.log10(Math.max(Math.abs(e) / row.tolerance, 1e-12)), -2), 2);
    }));
    errors.push(iterations.map((i) => {
      const e = row.error[i];
      return e === null || e === undefined ? "" : shortError(e);
    }));
    text.push(iterations.map((i) => {
      const e = row.error[i];
      const head = `${row.name}<br>iteration ${i}`;
      if (e === null || e === undefined) return `${head}<br>not measured`;
      if (!row.tolerance) return `${head}<br>${EPSILON} = ${e.toPrecision(3)}, no tolerance`;
      return `${head}<br>${EPSILON} = ${e.toPrecision(3)}, tolerance ${row.tolerance.toPrecision(3)}`
        + `<br>|${EPSILON}| / tolerance = ${(Math.abs(e) / row.tolerance).toPrecision(3)}`
        + (row.clipped[i] ? "<br>step clipped" : "");
    }));
  }

  // The knob names set the left margin, measured as the axis will draw them.
  // A long run's cells are as narrow as the page makes them, and its errors
  // are then left to the hover text
  const left = widest(rows.map((r) => r.name), "body") + 20;
  const fits = (plotWidth - left - RIGHT) / n >= CELL_TEXT;

  const traces = [{
    type: "heatmap", x: iterations, y: rows.map((_, k) => k), z, text: errors, customdata: text,
    ...(fits ? { texttemplate: "%{text}", textfont: { size: TEXT, color: "black" } } : {}),
    zmin: -2, zmax: 2, colorscale: TOLERANCE_SCALE, xgap: 1, ygap: 1,
    hovertemplate: "%{customdata}<extra></extra>", hoverongaps: false,
    // At the figure's right edge, beyond the iterators' names
    colorbar: { title: { text: `|${EPSILON}| / tolerance`, side: "right" },
      tickvals: [-2, -1, 0, 1, 2], ticktext: ["0.01", "0.1", "1", "10", "100"],
      xref: "container", x: 1, xanchor: "right", y: 1, yanchor: "top",
      lenmode: "pixels", len: Math.min(250, ROW * rows.length), thickness: 10, outlinewidth: 0 },
  }];
  const clipped = rows.flatMap((row, k) => iterations.filter((i) => row.clipped[i]).map((i) => [i, k]));
  if (clipped.length) {
    traces.push({ type: "scatter", mode: "markers", x: clipped.map((c) => c[0] + 0.42),
      y: clipped.map((c) => c[1] - 0.3), name: "step clipped", hoverinfo: "skip",
      marker: { color: "black", size: 5 } });
  }

  const layout = baseLayout(one ? "" : s.name, "Iteration", "");
  Object.assign(layout.xaxis, { dtick: Math.max(1, Math.ceil(n / 10)), range: [-0.5, n - 0.5],
    ticks: "", showline: false, mirror: false });
  Object.assign(layout.yaxis, { tickvals: rows.map((_, k) => k), ticktext: rows.map((r) => r.name),
    range: [rows.length - 0.5, -0.5], ticks: "", showline: false, mirror: false,
    tickfont: { size: TEXT } });
  layout.plot_bgcolor = NO_DATA;
  layout.margin = { l: 60, r: RIGHT, t: one ? 30 : 50, b: 50 };
  layout.legend = { orientation: "h", x: 0, y: 1.0, yanchor: "bottom" };
  layout.showlegend = clipped.length > 0;
  // The iterators: a white rule between them, and a bracket in the right
  // margin spanning each one's rows, named beside it
  const inset = 0.15;
  layout.shapes = [
    ...groups.slice(1).map((g) => ({ type: "line", xref: "paper", x0: 0, x1: 1,
      y0: g.first - 0.5, y1: g.first - 0.5, line: { color: "white", width: 3 } })),
    ...groups.map((g) => ({ type: "path", xref: "paper", yref: "y",
      path: `M 1.006,${g.first - 0.5 + inset} H 1.014 V ${g.last + 0.5 - inset} H 1.006`,
      line: { color: "black", width: 1 } })),
  ];
  layout.annotations = groups.map((g) => ({ text: g.name, xref: "paper", x: 1.02, xanchor: "left",
    y: (g.first + g.last) / 2, yref: "y", showarrow: false }));
  // Cells no wider than they need: a short run is a compact block, not a few
  // long smears across the page
  layout.margin.l = left;
  const width = left + RIGHT + n * CELL_WIDTH;
  return { traces, layout, wide: true, width, height: 90 + (one ? 0 : 20) + ROW * rows.length };
}

// THE PAGE'S PLOTS

// MESH: the grid lines of each run, as MeshPlot saved them; never overlaid,
// as two grids on one axis cannot be read

// A piece's nodes as coordinates, [ni][nk]: stored as whole steps of its
// quantum, differenced along i and then k, as turbigen.post._data.GridPiece
function decoded(n, q) {
  const out = n.map((row) => row.slice());
  for (const row of out) for (let k = 1; k < row.length; k++) row[k] += row[k - 1];
  for (let i = 1; i < out.length; i++) {
    for (let k = 0; k < out[i].length; k++) out[i][k] += out[i - 1][k];
  }
  return out.map((row) => row.map((v) => q * v));
}

// Every grid line of `pieces`, both families, as one trace's x and y with a
// null between lines
function gridLines(pieces) {
  const x = [], y = [];
  for (const piece of pieces) {
    const px = decoded(piece.x, piece.quantum), py = decoded(piece.y, piece.quantum);
    const ni = px.length, nk = ni ? px[0].length : 0;
    for (let i = 0; i < ni; i++) {
      for (let k = 0; k < nk; k++) { x.push(px[i][k]); y.push(py[i][k]); }
      x.push(null); y.push(null);
    }
    for (let k = 0; k < nk; k++) {
      for (let i = 0; i < ni; i++) { x.push(px[i][k]); y.push(py[i][k]); }
      x.push(null); y.push(null);
    }
  }
  return { x, y };
}

// The box round `x` and `y`, padded, nulls skipped
function paddedBox(x, y, pad = 0.03) {
  const fx = x.filter((v) => v !== null), fy = y.filter((v) => v !== null);
  const box = { x: [Math.min(...fx), Math.max(...fx)], y: [Math.min(...fy), Math.max(...fy)] };
  const p = pad * Math.max(box.x[1] - box.x[0], box.y[1] - box.y[0]);
  return { x: [box.x[0] - p, box.x[1] + p], y: [box.y[0] - p, box.y[1] + p] };
}

let plotWidth = 0;  // px, set by drawPlots

// The height of a figure as wide as the page showing the box `equal` to scale:
// only what it needs, between a strip still worth seeing and a screenful.
// `beside` is the width its colour bar takes
function heightFor(equal, beside = 0) {
  const width = plotWidth - 20 - beside;
  const shape = (equal.y[1] - equal.y[0]) / (equal.x[1] - equal.x[0]);
  return Math.round(Math.min(Math.max(50 + width * shape, beside ? 260 : 160), 560));
}

// One figure of grid lines to scale, with a button per edge that closes in
// on it at `closeup` of its chord, and one back to the whole view
function gridFigure(title, pieces, edges, closeup) {
  const { x, y } = gridLines(pieces);
  const equal = paddedBox(x, y);
  const layout = baseLayout(title, "", "");
  layout.xaxis = { visible: false };
  // Held to one scale as it is zoomed, the cells keep their shape
  layout.yaxis = { visible: false, scaleanchor: "x", scaleratio: 1 };
  layout.margin = { l: 10, r: 10, t: 40, b: 10 };
  layout.showlegend = false;
  layout.dragmode = "zoom";
  if (edges.length && closeup > 0) {
    const view = (label, box) => ({
      label, method: "relayout", args: [{ "xaxis.range": box.x, "yaxis.range": box.y }],
    });
    const prefix = new Set(edges.map((e) => e.row)).size > 1;
    const short = (e) => `${prefix ? `Row ${e.row} ` : ""}${e.name === "Leading Edge" ? "LE" : "TE"}`;
    layout.updatemenus = [{
      type: "buttons", direction: "right", showactive: false,
      x: 0, y: 1, xanchor: "left", yanchor: "top", pad: { t: 2, l: 2 },
      font: { size: 0.8 * TEXT },
      buttons: [view("All", equal), ...edges.map((e) => {
        const half = closeup * e.chord, [cx, cy] = e.centre;
        return view(short(e), { x: [cx - half, cx + half], y: [cy - half, cy + half] });
      })],
    }];
  }
  const traces = [{
    type: "scattergl", mode: "lines", x, y, hoverinfo: "skip", connectgaps: false,
    line: { color: "black", width: 0.5 },
  }];
  return { traces, layout, equal, wide: true, height: heightFor(equal) };
}

function meshFigures(series) {
  const one = alone(series);
  return series.flatMap((s) => {
    const name = one ? "" : `${s.name}: `;
    const closeup = s.settings && s.settings.closeup !== undefined ? s.settings.closeup : 0.03;
    const { title, meridional, sections } = s.data;
    return [
      gridFigure(`${name}${title}`, meridional, [], 0),
      ...sections.map((section) => ({
        ...(section.casing ? {} : { spf: spfKey(section.spf) }),
        ...gridFigure(
          section.casing
            ? `${name}Row ${section.edges[0].row} Tip Gap Casing`
            : `${name}Blade-to-Blade Grid, ${spfLabel(section.spf)}`,
          section.pieces, section.edges, closeup),
      })),
    ];
  });
}

// CONTOURS: filled bands of a nodal value, on blade-to-blade sections and on
// cuts across the flow, as SpanContourPlot and TraverseContourPlot draw them

// A value's name on the colour bar; one not here goes by its own
const CONTOUR_LABELS = {
  Ma_rel: "Relative Mach Number, <i>Ma</i><sup>rel</sup>",
  Ma: "Mach Number, <i>Ma</i>",
  Ys: "Entropy Loss Coefficient, <i>Y</i><sub>s</sub>",
};

// The colour maps of turbigen.post, sampled evenly: reversed cubehelix from
// just above white, and any other drawn in viridis
const CUBEHELIX_R = ["#e3f6f0", "#c6e0f1", "#c4bcf1", "#d297d2", "#d07e93", "#a97951",
  "#697b30", "#2f7137", "#16554b", "#182f49", "#181027", "#000000"];

function colourScale(cmap) {
  if (cmap !== "cubehelix_r") return "Viridis";
  return CUBEHELIX_R.map((colour, i) => [i / (CUBEHELIX_R.length - 1), colour]);
}

// Band edges for `fields`, as turbigen.post._levels takes them: the range
// between percentiles, out to whole steps of 1, 2 or 5 times a power of ten,
// the smallest that takes at most `nLevel` bands
function bandEdges(fields, nLevel, clip) {
  const all = Float64Array.from(fields.flat(2)).sort();
  const at = (percent) => {
    const x = (percent / 100) * (all.length - 1), i = Math.floor(x);
    return all[i] + (x - i) * (all[Math.min(i + 1, all.length - 1)] - all[i]);
  };
  const lo = at(clip), hi = at(100 - clip);
  if (!(hi > lo)) return { start: lo, end: lo + 1, size: 1 };
  let power = 10 ** Math.floor(Math.log10((hi - lo) / nLevel));
  for (;; power *= 10) {
    for (const digit of [1, 2, 5]) {
      const size = digit * power;
      const start = Math.floor(lo / size + 1e-9), end = Math.ceil(hi / size - 1e-9);
      if (end - start <= nLevel) return { start: start * size, end: end * size, size };
    }
  }
}

// One figure of `tiles`, each {x, y, z} of [ni][nk] on its own curved grid,
// to scale and on one set of bands
function contourFigure(title, tiles, variable, settings) {
  const bands = bandEdges(tiles.map((tile) => tile.z), settings.n_level, settings.clip_percentile);
  const layout = baseLayout(title, "", "");
  layout.xaxis = { visible: false };
  layout.yaxis = { visible: false, scaleanchor: "x", scaleratio: 1 };
  layout.margin = { l: 10, r: 10, t: 40, b: 10 };
  layout.showlegend = false;
  layout.coloraxis = {
    colorscale: colourScale(settings.cmap), cmin: bands.start, cmax: bands.end,
    colorbar: { title: { text: CONTOUR_LABELS[variable] || variable, side: "right" }, thickness: 15, len: 0.8 },
  };
  // A carpet is an axis a curved grid wide, and draws nothing itself
  const hidden = { showgrid: false, showline: false, showticklabels: "none", smoothing: 0,
    startline: false, endline: false, title: { text: "" } };
  const traces = tiles.flatMap(({ x, y, z }, n) => {
    const a = x[0].map((_, k) => k), b = x.map((_, i) => i);
    const clamped = z.map((row) => row.map((v) => Math.min(Math.max(v, bands.start), bands.end)));
    return [
      { type: "carpet", carpet: `c${n}`, a, b, x, y, aaxis: hidden, baxis: hidden },
      { type: "contourcarpet", carpet: `c${n}`, a, b, z: clamped, coloraxis: "coloraxis",
        autocontour: false, contours: { ...bands, coloring: "fill", showlines: false },
        line: { width: 0, smoothing: 0 }, hoverinfo: "skip" },
    ];
  });
  const equal = paddedBox(tiles.flatMap((t) => t.x).flat(), tiles.flatMap((t) => t.y).flat());
  return { traces, layout, equal, wide: true, height: heightFor(equal, 110) };
}

const range = (n) => Array.from({ length: n }, (_, i) => i);

function spanContourFigures(series) {
  const one = alone(series);
  return series.flatMap((s) => s.data.sections.map((section) => {
    const tiles = section.blocks.flatMap(({ piece, field }) => {
      const x = decoded(piece.x, piece.quantum), y = decoded(piece.y, piece.quantum);
      const z = decoded(field.values, field.quantum);
      return range(s.settings.n_passage).map((n) => (
        { x, y: y.map((row) => row.map((v) => v + n * piece.pitch)), z }));
    });
    return { spf: spfKey(section.spf),
      ...contourFigure(`${one ? "" : `${s.name}: `}${spfLabel(section.spf)}`,
        tiles, s.data.variable, s.settings) };
  }));
}

function traverseContourFigures(series) {
  const one = alone(series);
  const extent = (v) => Math.max(...v) - Math.min(...v);
  return series.flatMap((s) => s.data.stations.map((station) => {
    const t = decoded(station.t.values, station.t.quantum);
    let z = decoded(station.field.values, station.field.quantum);
    // A loss is a rise over the inlet: under zero is round-off
    if (s.data.variable === "Ys") z = z.map((row) => row.map((v) => Math.max(v, 0)));
    const n = s.settings.n_passage, ends = t.flatMap((row) => [row[0], row[row.length - 1]]);
    const middle = 0.5 * (Math.min(...ends) + Math.max(...ends) + (n - 1) * station.pitch);
    // Looking along the axis, or for a cut facing out across a radial exit,
    // from outside it, unrolled
    const radial = extent(station.r) < extent(station.x);
    const tiles = range(n).map((p) => {
      const angle = (v) => v + p * station.pitch - middle;
      return {
        x: t.map((row, i) => row.map((v) => station.r[i] * (radial ? angle(v) : Math.sin(angle(v))))),
        y: t.map((row, i) => row.map((v) => (radial ? station.x[i] : station.r[i] * Math.cos(angle(v))))),
        z,
      };
    });
    return contourFigure(
      `${one ? "" : `${s.name}: `}Row ${station.i_row} ${station.k % 2 ? "Outlet" : "Inlet"}`,
      tiles, s.data.variable, s.settings);
  }));
}

const FIGURES = {
  annulus: (series) => annulusFigures(series, { fill: true }),
  sections: (series) => sectionsFigures(series, { fill: true }),
  surface: surfaceFigures,
  yplus: yplusFigures,
  thickness: thicknessFigures,
  camber: camberFigures,
  convergence: convergenceFigures,
  iteration: (series) => series.map((s) => iterationHeatmap(s, alone(series))),
  mesh: meshFigures,
  span_contour: spanContourFigures,
  traverse_contour: traverseContourFigures,
};

// How post.json.gz is laid out, as turbigen.post._report.POST_DATA_FORMAT
const POST_DATA_FORMAT = 1;

// The text of a fetched file that may be gzipped. Unpacked here when it is,
// as a static host sends a .gz as it is; a host that marks it as compressed
// has had the browser unpack it already, which the first two bytes tell
async function gunzipped(response) {
  const bytes = new Uint8Array(await response.arrayBuffer());
  if (bytes[0] !== 0x1f || bytes[1] !== 0x8b) return new TextDecoder().decode(bytes);
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Response(stream).text();
}

// Each grid's nodes are in the file once, a plot on the same ones saying
// which they are; put back in each, as turbigen.post._report._restore_nodes does
function restoreNodes(data, seen) {
  if (Array.isArray(data)) {
    // An array of numbers, which is most of a file, holds none
    if (data.length && typeof data[0] === "object" && !Array.isArray(data[0])) {
      for (const item of data) restoreNodes(item, seen);
    }
  } else if (data && typeof data === "object") {
    if ("same" in data) Object.assign(data, seen[data.same]);
    else if ("quantum" in data && "x" in data) {
      seen.push({ quantum: data.quantum, x: data.x, y: data.y });
    } else for (const item of Object.values(data)) restoreNodes(item, seen);
  }
}

// Every plot a run's report saved, [{key, type, settings, data}] in the order
// it drew them, read from its post.json.gz: a header line, then a line a plot.
// None for a run with no report
async function readReport(id) {
  const response = await fetchRunFile(id, "post.json.gz");
  if (!response) return [];
  const [header, ...plots] = (await gunzipped(response)).split("\n")
    .filter((line) => line).map((line) => JSON.parse(line));
  const seen = [];
  for (const plot of plots) restoreNodes(plot.data, seen);
  if (header && header.format !== POST_DATA_FORMAT) {
    throw new Error(`post data format ${header.format}, where this page reads ` +
      `${POST_DATA_FORMAT}: run turbigen report on it again`);
  }
  return plots;
}

// Kept until a rescan
let reportCache = new Map();

function reportOf(id) {
  if (!reportCache.has(id)) {
    const request = readReport(id);
    request.catch(() => reportCache.delete(id));
    reportCache.set(id, request);
  }
  return reportCache.get(id);
}

// Panels further than this below the window wait to be drawn until they are
// scrolled near: Plotly takes tens of milliseconds a figure, and a page can
// have a dozen or more, most of them out of sight
const DRAW_AHEAD = "800px 0px";
let plotObserver = null;

// The slots of `loaded` holding plots of `type`: the type itself, then
// "type#1", "type#2" for a second and third plot of it, in order
function slotsOf(loaded, type) {
  const slots = [];
  for (let n = 0; loaded[n ? `${type}#${n}` : type]; n++) slots.push(n ? `${type}#${n}` : type);
  return slots;
}

// Draw every plot `runs` saved of the types in `groups`, with one bar of tick
// boxes for span fractions over all of them. `runs` is [{id, name, colour}] and
// `groups` [{heading, types, hero}], in page order, as turbigen.serve.GROUPS.
// `place` says where on the page things go:
//   width()       the width a figure may have, in pixels
//   start()       called once the data is read, to clear any placeholder
//   bar(node)     put the bar of tick boxes
//   group(group)  return the element to add a group's panels to
//   note(node)    put a message
async function drawPlots(place, runs, groups) {
  if (plotObserver) plotObserver.disconnect();
  const loaded = {};
  const missing = [];
  await Promise.all(runs.map(async (run, i) => {
    try {
      const seen = {};
      for (const { type, settings, data } of await reportOf(run.id)) {
        // The n-th plot of a type in one run lines up with the n-th of each
        // other run compared
        const n = (seen[type] = (seen[type] || 0) + 1) - 1;
        const slot = n ? `${type}#${n}` : type;
        (loaded[slot] = loaded[slot] || [])[i] = { ...run, settings, data, compared: runs.length > 1 };
      }
    } catch (err) {
      missing.push(`${run.id}: ${err.message}`);
    }
  }));

  const divs = [];
  const redraw = () => {
    for (const div of divs) Plotly.restyle(div, { visible: div.data.map(traceVisible) });
    showPanels();
  };
  // A figure of one span fraction alone, its contours or grid, goes with its
  // tick box, panel and all; one not yet drawn is, once it is in view
  const panels = [];
  const showPanels = () => {
    for (const { div, spec } of panels) {
      div.style.display = spec.spf !== undefined && hiddenSpf.has(spec.spf) ? "none" : "";
    }
  };
  const spfs = new Set();
  let clark = false;
  for (const series of Object.values(loaded)) {
    for (const s of series.filter(Boolean)) {
      for (const span of s.data.spans || []) {
        if (s.data.spans) spfs.add(spfKey(span.spf));
        if ((span.target || []).length || (span.samples || []).length) clark = true;
      }
      for (const section of s.data.sections || []) {
        if (!section.casing) spfs.add(spfKey(section.spf));
      }
    }
  }
  // One span fraction to start with, the nearest to the middle: all of them
  // at once is a long page
  const middle = [...spfs].sort((a, b) => Math.abs(a - 0.5) - Math.abs(b - 0.5))[0];
  hiddenSpf.clear();
  for (const spf of spfs) if (spf !== middle) hiddenSpf.add(spf);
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

  place.start();
  plotWidth = place.width();
  if (spfs.size) place.bar(bar);
  if (missing.length) place.note(el("p", { class: "error" }, missing.join("; ")));
  // Every panel is placed before any is drawn: a figure takes the size of
  // its panel when drawn, and the first panel of a grid is the whole width
  // until the rest arrive
  const pending = [];
  for (const group of groups) {
    // A grid per type, so each type starts a line of its own, except the
    // hero, whose annulus and sections sit side by side
    const slots = group.types.flatMap((type) => slotsOf(loaded, type));
    const lines = (group.hero ? [slots] : slots.map((slot) => [slot]))
      .map((line) => line.flatMap((slot) =>
        FIGURES[slot.split("#")[0]](loaded[slot].filter(Boolean))))
      .filter((specs) => specs.length);
    if (!lines.length) continue;
    const container = place.group(group);
    for (const specs of lines) {
      const grid = el("div", { class: group.hero ? "panels hero" : "panels" });
      container.append(grid);
      for (const spec of specs) {
        const div = el("div", { class: spec.wide ? "panel wide" : "panel",
          style: [spec.height ? `height: ${spec.height}px` : "",
          spec.width ? `width: ${spec.width}px; max-width: 100%; justify-self: start` : ""].join(";") });
        grid.append(div);
        pending.push({ div, spec, hero: group.hero });
        panels.push({ div, spec });
      }
    }
  }
  showPanels();
  // Said rather than left out without a word
  const undrawn = [...new Set(Object.keys(loaded).map((slot) => slot.split("#")[0]))]
    .filter((type) => !FIGURES[type]);
  if (undrawn.length) {
    place.note(el("p", {}, `In post.pdf only, not drawn here: ${undrawn.join(", ")}.`));
  }
  if (!pending.length) {
    place.note(el("p", {}, "No plots saved that the page can draw."));
    return;
  }

  const draw = ({ div, spec, hero }) => {
    // With the span fractions as they are now, which may have changed since
    // the page was built
    for (const trace of spec.traces) trace.visible = traceVisible(trace);
    Plotly.newPlot(div, spec.traces, house(spec.layout),
      { displaylogo: false, displayModeBar: hero ? false : "hover" });
    followSize(div, spec.equal);
    divs.push(div);
  };
  // The machine at the top at once; the rest as each nears the window
  const waiting = new Map();
  for (const item of pending) {
    if (item.hero) draw(item);
    else waiting.set(item.div, item);
  }
  plotObserver = new IntersectionObserver((entries, observer) => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      observer.unobserve(entry.target);
      draw(waiting.get(entry.target));
      waiting.delete(entry.target);
    }
  }, { rootMargin: DRAW_AHEAD });
  for (const div of waiting.keys()) plotObserver.observe(div);
}

// ---------------------------------------------------------------------------
// IN A PAGE OF DOCUMENTATION

// Draw into the elements an exported snippet left: one .turbigen-plots for each
// group, naming its run and its types, and a .turbigen-plotbar for the tick
// boxes. One run to a page, since those are for every figure on it
async function drawSnippet() {
  const mounts = [...document.querySelectorAll(".turbigen-plots")];
  if (!mounts.length) return;
  const id = mounts[0].dataset.run;
  const slot = document.querySelector(".turbigen-plotbar");
  const own = mounts.filter((mount) => mount.dataset.run === id);
  for (const mount of mounts) {
    if (!own.includes(mount)) mount.textContent = "Only one run's plots are drawn on a page.";
  }
  const place = {
    width: () => own[0].clientWidth,
    start: () => own.forEach((mount) => mount.replaceChildren()),
    bar: (node) => slot.replaceWith(node),
    group: (group) => group.mount,
    note: (node) => own[own.length - 1].append(node),
  };
  const groups = own.map((mount) => ({
    mount, types: mount.dataset.types.split(","), hero: "hero" in mount.dataset,
  }));
  try {
    await drawPlots(place, [{ id, name: id, colour: COLOURS[0] }], groups);
  } catch (err) {
    place.start();
    place.note(el("p", { class: "error" }, err.message));
  }
}

if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", drawSnippet);
else drawSnippet();
