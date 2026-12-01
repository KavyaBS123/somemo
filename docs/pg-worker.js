/* Runs the real opensomem package in a background thread with Pyodide (Python compiled to WebAssembly).
   Model calls go straight from this browser to the chosen provider; nothing passes through any other server. */
importScripts("https://cdn.jsdelivr.net/pyodide/v0.26.4/full/pyodide.js");
let handle = null;
const ready = (async () => {
  self.postMessage({ type: "status", text: "Loading Python in your browser…" });
  const py = await loadPyodide();
  py.registerJsModule("pgjs", { post: s => self.postMessage(JSON.parse(s)) });
  const [whl, src] = await Promise.all([
    fetch("opensomem-0.1.1-py3-none-any.whl", { cache: "no-cache" }).then(r => { if (!r.ok) throw new Error("package " + r.status); return r.arrayBuffer(); }),
    fetch("pg_engine.py", { cache: "no-cache" }).then(r => { if (!r.ok) throw new Error("engine " + r.status); return r.text(); })
  ]);
  py.FS.writeFile("/tmp/opensomem.whl", new Uint8Array(whl));
  py.runPython(src);
  handle = py.globals.get("handle");
  self.postMessage({ type: "loaded" });
})().catch(e => self.postMessage({ type: "fatal", message: "Could not load the playground: " + (e && e.message || e) }));

self.onmessage = async e => {
  await ready;
  if (!handle) return;
  try { handle(JSON.stringify(e.data)); }
  catch (err) { self.postMessage({ type: "error", message: String(err && err.message || err).split("\n").slice(-2).join(" ") }); }
};
