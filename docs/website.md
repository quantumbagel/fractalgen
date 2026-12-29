# The browser edition

`build/site/` is a static website. Visitors need a modern browser with WebAssembly and Web Workers, not a Python installation, GPU, Node, account or rendering service. The site runs in a subdirectory or at the root of a domain. The existing `fractalgen gui`, CLI and Python API are separate and still use native Numba kernels.

[Open the live editor](https://quantumbagel.net/fractalgen/). The browser edition starts with Mandelbrot Spiral. On a deployment with thumbnails, you can pick a different featured look while the renderer loads. Shared links open their saved settings instead. Use **Browse looks → All** or search to reach the full collection.

### Phones and tablets

- Drag to pan and pinch to zoom. Swipe the look name to step through presets. Tap a bottom tab to open its controls and tap again to close. **Frame** includes the screen selector and a press-and-hold comparison.
- On small touch screens, **Save** starts a PNG download for **This screen** below 4 megapixels. Otherwise it opens the export dialog. Use **More (⋯) → Export options** on touch devices to choose a different size or JPEG before rendering.
- Use **More (⋯) → Share link** (or **Copy link**) to send editable settings. For an exact image, choose **Share image** after rendering if your browser supports file sharing. If a download doesn't start in an in-app browser, open the finished image or touch and hold it to save.

## Build and preview

From the repository root using Python 3.11 or later:

```sh
python -m pip install -r requirements.txt
python tools/build_site.py --thumbnails
python -m http.server 8000 --bind 127.0.0.1 --directory build/site
```

Open [localhost:8000](http://localhost:8000/). This server only serves files. Opening `index.html` via `file://` will not work: browsers restrict modules and workers on file URLs.

For a quick development build, `python tools/build_site.py` needs only the Python standard library. This version calculates thumbnails on demand, so an expensive simulation can delay subsequent requests. **Use `--thumbnails` for deployment** to render the built-in gallery ahead of time in both orientations. It uses native dependencies at build time, not on the host. It skips project `custom/`, entry-point plugins and `FRACTALGEN_PATH`.

The first build downloads Pyodide 0.29.3, its Python standard library, NumPy, Pillow, SciPy and OpenBLAS from jsDelivr, and Pyodide's license from GitHub. The builder pins runtime and lockfile SHA-256 digests, verifies dependencies against the lockfile, and reuses verified files in `build/site/runtime/`. The measured build was about 31 MiB without the gallery, 38 MiB with it. Gallery images load as needed. The runtime is served from the same site; there are no browser requests to a third-party CDN. Use normal HTTP caching and compression on the host. A cold load is substantial; keep the tab open for subsequent renders.

## Publish

The build includes an X / Open Graph image and defaults to `https://quantumbagel.net/fractalgen/` for crawler URLs. For another host, pass `--public-url https://your-domain.example/path/` to the build. This affects social cards only; the editor still loads its assets relative to the page.

- **Static hosting:** upload the _contents_ of `build/site/` including `runtime/`, `gallery/` and `engine.zip`. Keep the directory structure. Serve JavaScript as JavaScript and `.wasm` as `application/wasm`. Do not rewrite missing asset requests to `index.html`. Use HTTPS outside localhost. No API routes, database, CORS proxy, cross-origin isolation headers or server process are needed.
- **GitHub Pages:** after the website sources and workflow are on your default branch, choose **Settings → Pages → Source → GitHub Actions**, then **Actions → Publish browser site → Run workflow**. The workflow builds the gallery, runs the Chromium smoke test, and deploys only `build/site/`. It does not run on push. For releases that leave built-in looks unchanged, enable **Reuse the live gallery** (or use `--reuse-gallery` locally) to copy the existing published PNGs instead of rendering them again. Enabling and running it publishes the site according to the repository's Pages visibility settings.

Do not host a checkout as the web root. The generated artifact is ignored by Git; only the source and build instructions belong in version control. Use a clean build directory when publishing.

## What runs where

`web/start.js` installs a local request transport before starting the same Preact editor used by the desktop GUI. The main thread handles the interface, queues work, discards superseded preview requests and starts downloads from object URLs. `web/worker.js` runs `web/backend.py` with Pyodide, which reuses the package's registry, recipe resolution, tone mapping, layers, effects, image metadata and export code. No Python HTTP server is started.

Numba cannot compile machine code in the browser. The browser-only `web/numba.py` keeps the decorators importable; `web/orbits.*`, `web/fields.*` and `web/particles.*` install the hot loops using JavaScript typed views of WebAssembly memory and NumPy. Unmodified Python code remains available as a fallback. The worker releases borrowed buffers after each synchronous call, then transfers the encoded image to the editor. No GPU or shared-memory threads are required.

## Hardware acceleration

Open **More (⋯) → Renderer**. The choice is stored in this browser and applies to previews and downloads. It is not part of the recipe or shared link. Switching modes clears the worker's RGB, field, simulation and exposure caches.

- **Auto (WebGPU)** is the default. It accelerates all nine built-in polynomial/folded escape formulas, power Newton basins and scalar Gray–Scott simulations (including the three-phase blend). Small fields, high-precision zooms, sensitive Newton parameters, unsupported generators and oversized GPU buffers use the existing CPU kernels. The CPU recalculates individual ambiguous orbit results in double precision. This is a numerical safeguard, not a bitwise equivalence guarantee.
- **GPU + Physarum** also accelerates the slime-mold simulation. Rounding can change the decisions of individual agents and therefore the network grown from the same seed. This is intentionally opt-in.
- **CPU (float64)** keeps the original browser math. Choose this to reproduce a CPU-rendered look. The menu and export result report `WebGPU` when a GPU dispatch actually contributed to the frame; `CPU / cache` also covers reuse of previously computed fields without a new dispatch.

Use HTTPS or localhost. GPU rendering needs a hardware WebGPU adapter in a dedicated worker and WebAssembly JavaScript Promise Integration (JSPI) for asynchronous readback. The menu reports a reason if the browser lacks support or only exposes a software adapter. If a GPU operation fails, the worker discards the affected caches and retries the frame on the CPU. Reload to try the GPU again.

`web/gpu.js` manages the device. `web/gpu_orbits.js`, `web/gpu_reaction.js` and `web/gpu_physarum.js` contain the WGSL compute kernels. Only the numerical fields move to the GPU: the shared recipe, exposure, coloring, layer, post and export paths still run in the worker. GPU buffers use float32 and are released after readback. [Browser measurements](performance.md#browser-webgpu) compare latency and output differences.

[Formula Studio](../README.md#formula-studio) works in the static editor too. A restricted math parser turns each recurrence into instructions, not executable user code. WebGPU can accelerate arithmetic, powers, conjugation, folds, components, magnitude and previous-point terms. The worker caches up to 32 custom pipelines and passes coefficients and literal values as data. Equations using `sin`, `cos` or `exp`, small frames and high-precision views use the double-precision JavaScript renderer. For complex equations, start with fewer iterations while exploring.

### Storage and privacy

- Renders and uploaded image layers stay on the device. The browser fetches static application files and gallery thumbnails. Rendering and exporting an already loaded look do not require a network connection. This is not an offline installer: reloading the app may need the host.
- **Save as recipe** stores a TOML recipe locally in IndexedDB. Save a separate copy with **Download recipe**. Referenced images are separate assets; back them up too. Saved looks and uploaded layers are tied to the browser profile, origin and site path. Clearing site data, private browsing or storage eviction can remove them. URLs can carry edit settings, but not local image bytes or a private library.
- The website downloads PNG and JPEG files. It does not write to a project folder or open a file manager. Users can copy a CLI command to use with a separate native installation.

### Differences from native rendering

- Browser exports allow up to **33,554,432 working pixels** (`width × height × supersample²`) and the existing per-side limit. This admits standard 7680×4320, not 16K. On devices with a coarse primary pointer (typically phones and tablets), the editor limits exports to **8,388,608 working pixels** (standard 4K fits) to reduce the risk of exhausting memory. Available memory may be lower still. Reduce size or supersampling if needed. Large simulations and other expensive effects can queue subsequent previews because there is one worker per tab.
- JavaScript and native Numba fast-math can round differently, especially around chaotic boundaries. Native gallery thumbnails are previews, not bitwise references. Browser text uses fonts available in WebAssembly, not a scan of the visitor's system fonts. Arbitrary local Python plugins, native batch jobs and 16K renders remain desktop features.

## Verify

```sh
python -m unittest discover -s tests
python -m pip install playwright
python -m playwright install chromium-headless-shell
python tools/site_check.py
python tools/site_check.py --all
# Fresh temporary bundle, using the runtime downloaded by build_site.py
python tools/studio_check.py
# Optional: requires real WebGPU hardware and JSPI
python tools/gpu_check.py
python tools/gpu_check.py --benchmark
```

The unit suite includes native-versus-JavaScript kernel checks when Node is available. Node is not part of the website. `site_check.py` serves the built files under `/site/`, checks for backend or external requests, opens the gallery, exercises previews and the export limit, restores an image-layer recipe after reload and downloads supersampled PNG and JPEG images with networking disabled. It also checks the loading gallery, pinch zoom, shared-link restoration, phone download controls and simulated native sharing in Chromium touch emulation. This doesn't test the iOS share sheet or Photos. Set `CHROMIUM_PATH` to use an existing Chromium executable. `--all` additionally checks that all shipped recipes produce nonblank frames in the browser; simulations can take many minutes in total.
