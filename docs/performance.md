# Rendering performance

The fastest path depends on what changed. For palette, tone or post edits, keep the same process alive (GUI or Python) and the same recipe name, dimensions and framing. `Recipe.render()` still returns a writable float array. Repeated CLI invocations and isolated batch jobs do **not** share RAM caches. No iteration budget, simulation reference resolution, image format or quality setting was reduced.

## Branch engine

A recipe’s optional `pipeline` runs after base coloring and before the existing layer and final effect passes. `base` names the main image. A `source` owns a generator configuration, an `effect` reads one input and a `blend` reads two images and an optional luminance mask. The engine checks the entire graph for cycles but evaluates only the chosen output. Bypasses and zero-strength blends prune unused dependencies. A shared input is retained until its consumers finish, including when the frame is too large for the LRU. Cache keys include resolved connections and upstream settings, not the rest of the graph.

On this Mac (M3, 8 threads), [double_exposure](../examples/branches.toml) measured **84.5 ms fresh vs 2.0 ms for a mix edit** at 960×540 and **321.1 ms vs 6.5 ms** at 1920×1080. These are two workloads on the new engine, not an old/new comparison. After compilation, each of seven runs cleared the field and simulation caches, rendered a different mix, increased only the mix by 0.1 and rendered again. Each edited image matched a fresh render exactly. Times are median native render wall times, excluding PNG encoding.

Other changes and tradeoffs:

- Independent native strips share one cooperative thread pool. Domain coloring, blur and pointwise effects use more cores; parallel domain rendering can use more total CPU and peak memory. In a five-repeat `tools/benchmark.py` comparison with the pre-branch working tree, `domain_exp` at 1280×720 fell from 44.1 to 13.6 ms, while peak RSS rose from 313 to 362 MiB. Mandelbrot/Julia avoid per-step dispatch but pay about 0.2 s extra on first compilation here.
- The browser’s CPU path compiles eligible math operations to a bounded cache of WebAssembly loops. Constants and coefficients are runtime data. The existing interpreter handles unsupported formulas, and the common quadratic path keeps its own loop. Warm Studio Echo kernel time in Node 26 at 960×540 was 254 ms before vs 63 ms after, excluding UI, coloring and encoding. This is not a WebGPU benchmark.
- Browser previews use lossless stored PNG blocks for up to 16 MiB of pixel data. They cost more local transfer memory but avoid most compression work. Larger previews fall back to the normal encoder. Desktop, downloads and gallery images keep their encoding settings.

## Measurements

Baseline `7f0e4c8`, macOS arm64, Python 3.13, NumPy 2.4.4, Numba 0.68.1 (8 threads), Pillow 12.2.0. Cases reflect local output families and the shipped preview, phone and desktop sizes. Each row ran in its own process. Times in milliseconds are medians of three calls **after** first use. These are samples on one computer, not performance guarantees.

- **Render:** clear field and simulation caches before each call. Includes shading, layers and post. Excludes bootstrap, JIT warmup and image encoding.
- **Edit:** three different palettes, or tone curves when the generator has no palette. RGB cache misses, but the underlying field may be reused. Not a new view or orbit calculation.
- **Peak:** process high-water RSS in MiB including imports, first use, conversions and edits. Rows marked † also include PNG export. Each cell is before → after.

| Recipe                     | Size      |  Render ms | Process CPU ms (render) |     Edit ms |    Peak MiB |
| -------------------------- | --------- | ---------: | ----------------------: | ----------: | ----------: |
| `mandelbrot_cosmic`        | 1920×1080 |   187 → 38 |               561 → 133 |    94 → 5.2 |   614 → 474 |
| `mandelbrot_cosmic`        | 3840×2160 |  741 → 138 |              2260 → 546 |   356 → 6.4 |  1325 → 605 |
| `mandelbrot_cosmic` †      | 7680×4320 | 3555 → 571 |             9729 → 2214 | 3472 → 21.9 | 4421 → 1651 |
| `mandelbrot_seahorse`      | 1280×720  |    90 → 52 |               311 → 300 |    42 → 2.4 |   351 → 306 |
| `julia_dragon`             | 1290×2796 |  362 → 163 |               856 → 827 |   171 → 9.2 |   960 → 702 |
| `burning_ship_cathedral` † | 1280×720  |   160 → 90 |               426 → 451 |    43 → 2.9 |   363 → 290 |
| `newton_sextic`            | 1920×1080 |  232 → 134 |               899 → 772 |  247 → 18.4 |   736 → 452 |
| `newton_quartic` †         | 1920×1080 |   150 → 59 |               434 → 335 |   165 → 7.2 |   705 → 466 |
| `lyapunov_ab`              | 1280×720  |  271 → 253 |             1483 → 1506 |   270 → 2.6 |   375 → 292 |
| `lyapunov_logistic` †      | 1920×1080 |  665 → 666 |             4047 → 4126 |   681 → 5.5 |   638 → 445 |
| `domain_exp`               | 1920×1080 |  187 → 103 |               187 → 103 |   188 → 104 |   774 → 412 |
| `sandpile`                 | 640×360   | 6392 → 918 |              6392 → 917 |   8.1 → 3.5 |   185 → 164 |

**Limits and tradeoffs:** an 8K float64 RGB result alone is 759 MiB. 8K Mandelbrot PNG saving still took 628 ms (753 ms before), and file size was effectively unchanged at 4.34 MB. PNG saving includes conversion, compression, metadata and atomic replacement. Lyapunov orbit computation remains expensive; its **edit** CPU time fell from 4075 to 5.5 ms at 1080p, not its render CPU time. Burning Ship used slightly more process CPU despite lower latency. First calls include compiling or loading code: 8K Mandelbrot fell from 5.86 to 2.43 s, but first-use results varied. In three additional alternating fresh processes the median first Seahorse render went from 1.42 to 1.59 s. No consistent speedup is claimed for startup. New strict pixel and sandpile kernels can write small Numba cache files; fast-math orbit kernels still compile in each process to preserve chaotic boundaries.

### GUI

Local HTTP harness, 129 recipes, Node 26 for the simulated controls. HTTP figures count **response bodies**, not headers, images rendered after load or request bytes.

| Workload                                                  |             Before |             After |
| --------------------------------------------------------- | -----------------: | ----------------: |
| HTML, CSS, JS, catalog and one state, gzip-capable client |          300,207 B |          83,216 B |
| Same resources, conditional reload                        |          300,207 B |             427 B |
| Catalog generation median process CPU                     |            6.47 ms |           1.21 ms |
| Five filter edits and opening the gallery                 | 12 render requests |                 0 |
| One actual parameter edit                                 |  2 renders, 1 undo | 2 renders, 1 undo |
| 16 MiB download, peak traced Python allocations           |          16.15 MiB |          0.28 MiB |
| 1,024 synthetic thumbnail misses                          |          60.93 MiB |         30.46 MiB |

The disk stress test writes a deterministic, high-entropy 192×108 PNG under different cache keys. The limit is 512 thumbnails, not a fixed compression ratio. Evicted entries may need rendering again. User exports are never pruned by the thumbnail cache.

## Browser WebGPU

These numbers compare the **browser CPU and browser GPU**, not the native renderer above. Measured in headless Chromium with `--enable-gpu` on the `apple metal-3` hardware adapter. Each cell is a median of three preview requests alternating CPU and GPU modes to invalidate caches. Includes worker messaging, numerical work, color mapping, PNG encoding and transfer to the page; excludes startup, image decoding and painting. Simulation recipes use their full shipped budgets even at preview sizes.

| Recipe                     | Size    | Browser CPU |   WebGPU | Speedup | Mean absolute RGB difference (0–255) |
| -------------------------- | ------- | ----------: | -------: | ------: | -----------------------------------: |
| `gray_scott_coral`         | 640×360 |   24,667 ms | 1,330 ms |  18.55× |                                0.016 |
| `physarum_biolum` (opt-in) | 640×360 |   54,494 ms | 3,430 ms |  15.89× |                               29.705 |
| `newton_quartic`           | 960×540 |       92 ms |    58 ms |   1.60× |                                0.003 |
| `newton_sextic`            | 960×540 |      192 ms |   137 ms |   1.40× |                                0.014 |
| `mandelbrot_cosmic`        | 960×540 |       53 ms |    43 ms |   1.24× |                               <0.001 |
| `julia_dragon`             | 960×540 |      120 ms |   120 ms |   1.00× |                               <0.001 |

Julia's unstable boundaries required 193,498 CPU refinements out of 518,400 pixels, offsetting most of the GPU benefit. The Physarum case changed at least one channel by more than two levels on 72.2% of pixels, so Auto keeps it on CPU. These measurements are not predictions for other scenes or devices.

After [building the site](website.md#build-and-preview) and installing Playwright, run `python tools/gpu_check.py --benchmark`. The check requires a hardware adapter, verifies which backend ran, compares decoded frames, tests deep-zoom fallback, downloads a GPU export and injects a failed GPU operation. The regular browser checks and unit suite do not require a GPU.

## How it works

- Escape and Lyapunov histogram colors already have finitely many bins. Retain the **exact** bin IDs as `uint16` and the CDF separately. Recompute tone, gamma and palette on the small table. An 8K index plane fits the existing per-entry budget; the full raw field did not. Recording or replaying anchor exposure and custom samplers retain their normal paths.
- Mandelbrot skips the strict interior of the main cardioid and period-two bulb. Interleaved rows balance boundary work. Coordinate strips slice global axes rather than constructing full grids first. Only known pointwise domain functions are tiled automatically.
- Newton caches basin IDs and counts, not adjusted colors. Cinematic light falloff is applied per pixel before brightness clipping. Root tie breaking remains in the original solver. Sandpile diagonal sweeps preserve row-major dependencies even for partially relaxed piles.
- `@generator(..., owns_rgb=True)` is only for generators that return a **new, independent, writable** RGB buffer on every call. Default plugin behavior still takes defensive copies. The field cache has the same 512 MiB total / 128 MiB per-entry limits. The simulation cache is separate.

## Reproduce and guard changes

Use one environment with dependencies from `requirements.txt`. Run from the repository root on macOS or Linux. Keep thread count, versions and power settings fixed. Avoid competing renders. `build/` is ignored. Use a new empty directory for the old checkout.

```sh
mkdir -p build/fractalgen-base
git archive 7f0e4c8 fractalgen | tar -x -C build/fractalgen-base
python tools/benchmark.py --root build/fractalgen-base --output build/before.json
python tools/benchmark.py --compare build/before.json --output build/after.json
python tools/benchmark.py --root build/fractalgen-base --png --output build/exports-before.json \
  mandelbrot_cosmic:7680x4320 newton_quartic:1920x1080 lyapunov_logistic:1920x1080 burning_ship_cathedral:1280x720
python tools/benchmark.py --png --compare build/exports-before.json --output build/exports-after.json
PYTHONPATH=build/fractalgen-base python -B tests/test_gui_performance.py --bench
PYTHONPATH=. python -B tests/test_gui_performance.py --bench
python tools/parity.py --exact-against build/fractalgen-base
python -m unittest discover -s tests
```

`--compare` checks SHA-256 of the original float frame, its uint8 pixels and the last edited float frame. Use the same `--repeat` on both runs. `--exact-against` compares raw floats and pixels across all built-ins in two orientations plus rotated, tone-adjusted strip renders (274 frames in this run). Only this smoke check uses the tests' smaller simulation reference. Pass recipe names after the checkout to narrow the check. Compare on the same hardware and software stack: changing floating-point libraries can move chaotic boundaries. Unit tests guard work counts, cache isolation, field equivalence and HTTP behavior instead of asserting noisy wall-clock limits. Browser-module checks require Node ≥22.7.
