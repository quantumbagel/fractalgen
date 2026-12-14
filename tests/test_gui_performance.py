"""GUI workflow regressions. Run the measurements separately from the tests:

PYTHONPATH=. python -B tests/test_gui_performance.py --bench
"""

import gzip
import io
import json
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import tracemalloc
import unittest
from contextlib import contextmanager
from dataclasses import replace
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import numpy as np

from fractalgen.gui import server as gui


@contextmanager
def _server():
    exports = gui.Exports()
    with ThreadingHTTPServer(
        ("127.0.0.1", 0), gui.make_handler(gui.Renderer(), exports)
    ) as http:
        thread = threading.Thread(target=http.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        try:
            yield http.server_address, exports
        finally:
            http.shutdown()
            thread.join()
            exports.close()


def _get(address, path, **headers):
    conn = HTTPConnection(*address, timeout=10)
    try:
        conn.request("GET", path, headers=headers)
        with conn.getresponse() as r:
            return r.status, r.headers, r.read()
    finally:
        conn.close()


def _supports_browser_modules():
    # Node 22.7 enables syntax detection for ES modules in plain .js files by default.
    if not shutil.which("node"):
        return False
    version = subprocess.check_output(
        ["node", "-p", "process.versions.node"], text=True, timeout=5
    )
    return tuple(map(int, version.split(".")[:2])) >= (22, 7)


def _node(script):
    return subprocess.check_output(
        ["node", "--input-type=module", "-e", script],
        cwd=gui.STATIC / "js",
        text=True,
        timeout=10,
    )


# Exercise the actual Preact handlers and two-pass scheduler, without a browser or real timers.
_PANEL = """
import { LookPanel } from './panels.js';
import { S, resetHistory, setPath } from './store.js';
S.aspects = [{id:'screen', w:16, h:9}];
S.catalog = {recipes:[], coefficients:{}, tone_ops:[], generators:{demo:{params:[
  {name:'speed', label:'Speed', advanced:true}
]}}};
S.state = {generator:'demo', params:{speed:1}, layers:[], post:[]};
S.baseline = structuredClone(S.state);
resetHistory();
let task, calls = [];
globalThis.setTimeout = fn => { task = fn; };
globalThis.fetch = async (url, opts) => {
  const {width, height, params} = JSON.parse(opts.body);
  calls.push([width, height, params.speed]);
  return new Response('png');
};
async function flush() { const run = task; task = null; if (run) await run(); }
function* nodes(v) {
  if (!v?.props) return;
  yield v;
  for (const child of [v.props.children].flat(Infinity)) yield* nodes(child);
}
const panel = [...nodes(LookPanel())];
const search = panel.find(v => v.props.type === 'search');
const browse = panel.find(v => v.props.children === 'Browse looks');
for (const value of ['s','sp','spe','spee','speed']) {
  search.props.onInput({currentTarget:{value}});
  await flush();
}
browse.props.onClick();
await flush();
const uiCalls = calls.length;
setPath('params.speed', 2);
await flush();
console.log(JSON.stringify([S.ui.filter, S.ui.overlay, uiCalls, calls.slice(uiCalls), S.history.undo.length]));
"""


class GuiPerformanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        gui.bootstrap()

    def test_http_negotiation_and_revalidation(self):
        with _server() as (address, _):
            for path in ("/", "/static/js/main.js", "/static/app.css", "/api/catalog"):
                with self.subTest(path=path):
                    status, headers, original = _get(
                        address, path, **{"Accept-Encoding": "*, gzip;q=0"}
                    )
                    self.assertEqual(status, 200)
                    self.assertNotIn("Content-Encoding", headers)
                    self.assertEqual(headers["Vary"], "Accept-Encoding")
                    status, encoded, body = _get(
                        address, path, **{"Accept-Encoding": "br, GZip;q=0.8"}
                    )
                    self.assertEqual(encoded["Content-Encoding"], "gzip")
                    self.assertEqual(int(encoded["Content-Length"]), len(body))
                    self.assertEqual(gzip.decompress(body), original)
                    self.assertLess(len(body), len(original))
                    self.assertEqual(encoded["ETag"], headers["ETag"])
                    tag = headers["ETag"]
                    status, cached, data = _get(
                        address, path, **{"If-None-Match": '"older", ' + tag}
                    )
                    self.assertEqual((status, data), (304, b""))
                    self.assertEqual(cached["ETag"], tag)
                    self.assertNotIn("Content-Length", cached)
            for path in (
                "/api/state?recipe=julia_dragon",
                "/api/progress",
                "/api/thumb?recipe=__missing__",
            ):
                status, headers, _ = _get(address, path, **{"If-None-Match": "*"})
                self.assertNotEqual(status, 304)
                self.assertEqual(headers.get_all("Cache-Control"), ["no-store"])

    def test_same_url_changes(self):
        name = "julia_dragon"
        recipe = gui.RECIPES.get(name)
        with (
            tempfile.TemporaryDirectory() as tmp,
            _server() as (address, _),
            patch.object(gui, "STATIC", Path(tmp)),
        ):
            asset = Path(tmp) / "app.css"
            asset.write_bytes(b"red")
            _, hdr, _ = _get(address, "/static/app.css")
            asset.write_bytes(b"tan")
            status, _, body = _get(
                address, "/static/app.css", **{"If-None-Match": hdr["ETag"]}
            )
            self.assertEqual((status, body), (200, b"tan"))
            recipes = {name: recipe}
            with (
                patch.object(gui, "RECIPES", recipes),
                patch.object(gui, "_cache_root", return_value=Path(tmp)),
            ):
                _, catalog, _ = _get(address, "/api/catalog")
                url = "/api/thumb?recipe=" + name
                land = gui._thumb_path(name, "land")
                self.assertNotEqual(land, gui._thumb_path(name, "port"))
                gui._store_thumb(land, b"original")
                _, headers, _ = _get(address, url)
                self.assertEqual(
                    headers.get_all("Cache-Control"), ["private, no-cache"]
                )
                validator = {"If-None-Match": headers["ETag"]}
                self.assertEqual(_get(address, url, **validator)[0], 304)
                recipes[name] = replace(
                    recipe,
                    description="updated",
                    params={**recipe.params, "max_iter": 79},
                )
                status, _, body = _get(
                    address, "/api/catalog", **{"If-None-Match": catalog["ETag"]}
                )
                self.assertEqual(status, 200)
                self.assertEqual(
                    json.loads(body)["recipes"][0]["description"], "updated"
                )
                self.assertEqual(
                    _get(address, url, **validator)[0], 404
                )  # no queue in this fixture
                gui._store_thumb(gui._thumb_path(name, "land"), b"replacement")
                status, _, body = _get(address, url, **validator)
                self.assertEqual((status, body), (200, b"replacement"))

    def test_thumbnail_storage_limit(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(gui, "_THUMB_LIMIT", 3):
            root = Path(tmp)
            other = root / "unrelated.png"
            other.write_bytes(b"untouched")
            for i in range(10):
                path = root / f"{i:064x}_192x108.png"
                gui._store_thumb(path, bytes([i]))
                self.assertEqual(path.read_bytes(), bytes([i]))
            self.assertEqual(other.read_bytes(), b"untouched")
            self.assertEqual(len(list(root.iterdir())), 4)

    def test_download_streams_unchanged_bytes(self):
        with tempfile.TemporaryDirectory() as tmp, _server() as (address, exports):
            path = Path(tmp) / "wallpaper.png"
            payload = bytes(range(256)) * 1025
            path.write_bytes(payload)
            exports.jobs["test"] = {
                "path": str(path),
                "status": "done",
                "_tracker": gui.progress.Tracker(),
            }
            with patch.object(
                Path,
                "read_bytes",
                side_effect=AssertionError("buffered entire download"),
            ):
                status, hdr, body = _get(
                    address, "/api/export/test/file", **{"Accept-Encoding": "gzip"}
                )
            self.assertEqual(status, 200)
            self.assertNotIn("Content-Encoding", hdr)
            self.assertEqual(int(hdr["Content-Length"]), len(payload))
            self.assertEqual(body, payload)

    def test_superseded_during_render_skips_png(self):
        renderer = gui.Renderer()
        state = dict(gui.recipe_state("julia_dragon", 64, 36), client="page", seq=1)

        def supersede(*args):
            with renderer.seq_lock:
                renderer.latest["page"] = 2

        with (
            patch.object(gui.Recipe, "render", side_effect=supersede),
            patch.object(gui, "to_image") as encode,
        ):
            self.assertEqual(renderer.render_png(state), (None, 0.0, "", ""))
            encode.assert_not_called()
            self.assertNotIn("page", renderer.active)
            self.assertNotIn("page", renderer.hints)


@unittest.skipUnless(
    _supports_browser_modules(), "Node >= 22.7 required for GUI modules"
)
class BrowserWorkflowTests(unittest.TestCase):
    def test_filter_and_browse_are_not_edits(self):
        self.assertEqual(
            json.loads(_node(_PANEL)),
            ["speed", "browse", 0, [[480, 270, 2], [960, 540, 2]], 1],
        )

    def test_variation_urls_released_on_reroll_and_pick(self):
        _node(
            _PANEL
            + """
import assert from 'node:assert/strict';
import { makeVariations, pickVariation } from './store.js';
const live = new Set();
let count = 0;
URL.createObjectURL = () => { live.add(++count); return count; };
URL.revokeObjectURL = url => live.delete(url);
await makeVariations(3);
assert.equal(live.size, 3);
await makeVariations(2);
assert.equal(live.size, 2);
S.variations[1].state.params.speed = 9;
pickVariation(1);
assert.equal(S.state.params.speed, 9);
assert.equal(live.size, 0);
"""
        )

    def test_shared_thumbnail_poll_and_invalidation(self):
        _node("""
import assert from 'node:assert/strict';
// Minimal DOM for the bundled Preact renderer; drive timers without sleeping.
let timers = new Map(), id = 0;
globalThis.setTimeout = fn => { timers.set(++id, fn); return id; };
globalThis.clearTimeout = key => timers.delete(key);
async function flush() {
  while (timers.size) {
    const [key, fn] = timers.entries().next().value;
    timers.delete(key);
    fn();
    await new Promise(setImmediate);
  }
}
class El {
  childNodes = [];
  appendChild(node) { node.parentNode = this; this.childNodes.push(node); }
  insertBefore(node, before) { node.parentNode = this; this.childNodes.splice(this.childNodes.indexOf(before), 0, node); }
  removeChild(node) { this.childNodes.splice(this.childNodes.indexOf(node), 1); }
  setAttribute(k, v) { this[k] = v; }
}
globalThis.document = {createElement: () => new El()};
globalThis.IntersectionObserver = class {
  constructor(fn) { this.fn = fn; }
  observe() { this.fn([{isIntersecting:true}]); }
  disconnect() {}
};
const { render, h } = await import('../vendor/preact-htm.js');
const { Thumb } = await import('./thumbs.js');
const { S } = await import('./store.js');
const a = new El(), b = new El(), revoked = [];
let gets = 0;
globalThis.fetch = async () => ({status: ++gets === 1 ? 202 : 200, blob: async () => 'png'});
URL.createObjectURL = () => 'image' + gets;
URL.revokeObjectURL = u => revoked.push(u);
const draw = (root, orient='land') => render(h(Thumb, {recipe:'demo', orient}), root);
const src = root => root.childNodes[0].childNodes[0].src;
draw(a); draw(b); await flush();
assert.equal(gets, 2);
assert.equal(src(a), 'image2');
assert.equal(src(b), src(a));
render(null, a);
assert.deepEqual(revoked, []);
S.catalog = {}; draw(b); await flush();
assert.equal(src(b), 'image3');
draw(b, 'port'); await flush();
assert.equal(src(b), 'image4');
render(null, b);
assert.deepEqual(revoked, ['image2', 'image3', 'image4']);
""")


def _bench():
    gui.bootstrap()
    paths = ["/"] + [
        "/static/" + p.relative_to(gui.STATIC).as_posix()
        for p in sorted(gui.STATIC.rglob("*"))
        if p.suffix in (".js", ".css")
    ]
    paths += ["/api/catalog", "/api/state?recipe=julia_dragon&w=960&h=540"]
    print("recipes:", len(gui.catalog()["recipes"]))
    times = []
    for _ in range(21):
        t0 = time.process_time_ns()
        gui.catalog()
        times.append((time.process_time_ns() - t0) / 1e6)
    print("catalog median CPU ms:", round(statistics.median(times), 3))
    with _server() as (address, exports), tempfile.TemporaryDirectory() as temp:
        for label in ("cold", "reload"):
            if label == "cold":
                tags = {}
            sizes = []
            for path in paths:
                headers = {"Accept-Encoding": "gzip"}
                if path in tags:
                    headers["If-None-Match"] = tags[path]
                status, hdr, data = _get(address, path, **headers)
                assert status in (200, 304)
                if "ETag" in hdr:
                    tags[path] = hdr["ETag"]
                sizes.append(len(data))
            print(
                label,
                "body bytes: static, catalog, state, total:",
                sum(sizes[:-2]),
                *sizes[-2:],
                sum(sizes),
            )
        fp = Path(temp) / "export.png"
        fp.write_bytes(bytes(16 * 1024**2))
        exports.jobs["bench"] = {
            "path": str(fp),
            "status": "done",
            "_tracker": gui.progress.Tracker(),
        }
        conn = HTTPConnection(*address, timeout=10)
        tracemalloc.start()
        conn.request("GET", "/api/export/bench/file")
        with conn.getresponse() as response:
            assert response.status == 200
            assert (
                sum(len(chunk) for chunk in iter(lambda: response.read(65536), b""))
                == fp.stat().st_size
            )
        print("16 MiB download peak traced bytes:", tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
        conn.close()
    # Replay successive cache misses using a deterministic high-entropy PNG.
    # Older versions wrote the buffer directly from ThumbQueue._run.
    buf = io.BytesIO()
    rgb = np.random.default_rng(42).random((108, 192, 3), dtype=np.float32)
    gui.to_image(rgb).save(buf, format="PNG", compress_level=3)
    store = getattr(gui, "_store_thumb", Path.write_bytes)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for i in range(1024):
            store(root / f"{i:064x}_192x108.png", buf.getvalue())
        files = list(root.iterdir())
        print(
            "1024 thumbnail misses: retained files, bytes:",
            len(files),
            sum(p.stat().st_size for p in files),
        )
    if _supports_browser_modules():
        print(
            "filter, overlay, UI render requests, edit requests, undo steps:",
            _node(_PANEL).strip(),
        )


if __name__ == "__main__":
    if sys.argv[1:] == ["--bench"]:
        _bench()
    else:
        unittest.main()
