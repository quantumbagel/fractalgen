// One WebAssembly heap per editor. Only the final encoded image crosses threads.
let dispatch, fs, image, db, gpu, mode = 'auto';

function disable(reason) {
  gpu.reason = 'WebGPU failed; using CPU';
  console.warn(gpu.reason, reason);
}

function compute(lo, hi, op, ...args) {
  if (op === 'reaction') {
    args.push((f) => postMessage({ progress: lo + (hi - lo) * f, stage: 'GPU simulation' }));
  }
  return call(gpu.compute, op, ...args);
}

const status = (text) => postMessage({ status: text });

function call(fn, ...args) {
  // A PyBuffer pins the numpy array for this synchronous call. Don't retain
  // its typed view: the next WASM allocation can grow and detach the heap.
  const buffers = [];
  try {
    return fn(...args.map((arg) => {
      if (!arg?.getBuffer) return arg;
      const view = arg.getBuffer();
      buffers.push(view);
      return view.data;
    }));
  } finally {
    for (const buf of buffers) buf.release();
  }
}

function binary(bytes) {
  const view = bytes.getBuffer('u8');
  try { image = view.data.slice(); } finally { view.release(); }
}

function transaction(mode, action) {
  return new Promise((resolve, reject) => {
    const tx = db.transaction('files', mode);
    const request = action(tx.objectStore('files'));
    tx.oncomplete = () => resolve(request.result);
    tx.onabort = () => reject(tx.error);
  });
}

async function restoreLibrary(restore) {
  db = await new Promise((resolve, reject) => {
    const open = indexedDB.open(`fractalgen:${new URL('.', location.href).pathname}`, 1);
    open.onupgradeneeded = () => open.result.createObjectStore('files');
    open.onerror = () => reject(open.error);
    open.onsuccess = () => resolve(open.result);
  });
  fs.mkdirTree('/app/custom/uploads');
  const keys = await transaction('readonly', (store) => store.getAllKeys());
  for (const key of keys) {
    const data = await transaction('readonly', (store) => store.get(key));
    if (/^uploads\/[\p{L}\p{N}_-]+\.(png|jpe?g|webp|gif|bmp|tiff?)$/iu.test(key)) {
      fs.writeFile(`/app/custom/${key}`, data);
    } else if (/^[A-Za-z0-9_-]+$/.test(key)) {
      try { restore(key, data); } catch (e) { console.warn('Could not restore recipe', key, e); }
    }
  }
}

async function init() {
  status('Loading the local WebAssembly renderer…');
  importScripts('./runtime/pyodide.js');
  const indexURL = new URL('./runtime/', location.href).href;
  const [runtime, source, orbits, fields, particles, adapter] = await Promise.all([
    loadPyodide({ indexURL }), fetch('./engine.zip'), import('./orbits.js'), import('./fields.js'), import('./particles.js'),
    import('./gpu.js').then(({ createGPU }) => createGPU()).catch((e) => ({ reason: e.message })),
  ]);
  gpu = adapter;
  if (!source.ok) throw new Error(`engine.zip: ${source.status}`);
  status('Loading image and math libraries…');
  await runtime.loadPackage(['numpy', 'scipy', 'pillow']);
  runtime.registerJsModule('web_buffers', {
    call, binary, orbits, fields, particles, compute, disable,
    report: (progress, stage) => postMessage({ progress, stage }),
  });
  fs = runtime.FS;
  runtime.unpackArchive(await source.arrayBuffer(), 'zip', { extractDir: '/app' });
  status('Preparing recipes…');
  dispatch = runtime.runPython("import sys; sys.path.insert(0, '/app')\nfrom backend import dispatch, restore\ndispatch");
  const restore = runtime.globals.get('restore');
  try { await restoreLibrary(restore); } catch (e) {
    db = null;
    console.warn('Browser storage unavailable', e);
  } finally { restore.destroy(); }
  postMessage({ ready: true });
}

onmessage = async ({ data: { path, payload, upload } }) => {
  try {
    if (!db && (upload || path === '/api/save')) throw new Error('Enable browser storage to save recipes and image layers.');
    if (upload) fs.writeFile('/tmp/upload', upload);
    const frame = path === '/api/render' || path === '/api/export' || path === '/api/thumb';
    if (path === '/api/render') mode = payload.computeMode || 'auto';
    if (path === '/api/export') mode = payload.state?.computeMode || 'auto';
    const body = JSON.stringify(payload);
    const result = JSON.parse(frame && mode !== 'cpu' && !gpu.reason
      ? await dispatch.callPromising(path, body, mode)
      : dispatch(path, body));
    if (path === '/api/catalog') result.gpu = { name: gpu.name, reason: gpu.reason };
    if (path === '/api/render' && gpu.reason) result['X-GPU-Unavailable'] = '1';
    if (upload || path === '/api/save') {
      await transaction('readwrite', (store) => upload ? store.put(upload, result.path) : store.put(result.toml, result.name));
    }
    postMessage({ result, image }, image ? [image.buffer] : []);
  } catch (e) {
    postMessage({ error: e.message || String(e) });
  } finally {
    image = null;
    if (upload && fs.analyzePath('/tmp/upload').exists) fs.unlink('/tmp/upload');
  }
};

init().catch((e) => postMessage({ fatal: e.message || String(e) }));
