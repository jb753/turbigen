// Runs turbigen and ember in Pyodide, away from the page so that the page stays responsive.
// The page starts two of these: one draws the shape as the sliders move, one solves.
// Pyodide comes from its CDN, as it is 30 MB that need not be in the history of a site.
import { loadPyodide } from 'https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs';
const EMBER = 'ember_cfd-0.4.11.dev235+gb1402c3b5.d20261231-cp314-cp314-pyemscripten_2026_0_wasm32.whl';
const say = (type, data, move = []) => postMessage({ type, ...data }, move);
const bytes = async f => {
  const r = await fetch(f);
  if (!r.ok) throw new Error(`${f}: ${r.status}`);
  return new Uint8Array(await r.arrayBuffer());
};
const ready = (async () => {
  const site = '/lib/python3.14/site-packages';
  say('status', { text: 'Loading Python' });
  const py = await loadPyodide({ indexURL: 'https://cdn.jsdelivr.net/pyodide/v314.0.8/full/' });
  say('status', { text: 'Loading numpy and scipy' });
  await py.loadPackage(['numpy', 'pyyaml', 'scipy'], { messageCallback() {} });
  say('status', { text: 'Loading turbigen and ember' });
  py.unpackArchive(await bytes(EMBER), 'zip', { extractDir: site });
  py.unpackArchive(await bytes('turbigen.zip'), 'zip', { extractDir: site });
  py.FS.mkdirTree('/demo');
  py.FS.chdir('/demo');
  for (const f of ['stage.py', 'sweep.npz', 'datum.yaml']) py.FS.writeFile(f, await bytes(f));
  py.runPython(`
import gc, sys, warnings, js
sys.path.insert(0, "/demo")
warnings.simplefilter("ignore")
from pyodide.ffi import to_js
import numpy as np
# Pyodide hands JavaScript garbage for an array above 2 GB of memory, where some land once
# the full mesh is there. So all go through this one, made while there is little in memory.
low = np.empty(2 << 20, "f8").view("u1")
import stage
the_stage = stage.Stage()
def by_low(value):
    if isinstance(value, dict): return {k: by_low(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [by_low(v) for v in value]
    if not isinstance(value, np.ndarray): return value
    if value.nbytes > low.nbytes: raise ValueError("Too large an array for the page: %d bytes" % value.nbytes)
    at = low[: value.nbytes].view(value.dtype)
    at[:] = value.ravel()
    return to_js(at)
def as_js(value): return to_js(by_low(value), dict_converter=js.Object.fromEntries)
def march(x, *args, **kwargs):
    # The grids of a run refer to themselves, and an error to all that it came through. They
    # are 2.8 GB of the 4 there can be, so are not left for Python to find in its own time.
    sys.last_exc = sys.last_value = sys.last_traceback = None
    gc.collect()
    try: return as_js(the_stage.march(the_stage.point(x), *args, **kwargs))
    finally: gc.collect()`);
  return py;
})();
ready.then(py => {
  const out = py.runPython('as_js(the_stage.sliders)');
  say('ready', out);
}, e => say('error', { text: String(e) }));
onmessage = async ({ data: { task, x } }) => {
  try {
    const py = await ready;
    const given = py.toPy(x); py.globals.set('x', given); given.destroy();
    if (task == 'shape') say('shape', { x, ...py.runPython('as_js(the_stage.shape(the_stage.point(x)))') });
    else {
      py.globals.set('on_mesh', m => say('mesh', m));
      py.globals.set('on_step', (step, values) => say('step', { step, values }, [values.buffer]));
      py.globals.set('on_say', text => say('status', { text }));
      say('done', py.runPython(`march(
    x, lambda m: on_mesh(as_js(m)), lambda i, v: on_step(i, by_low(v)), say=on_say)`));
    }
  } catch (e) { say('error', { x, text: String(e) }); }
};
