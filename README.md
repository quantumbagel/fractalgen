<p align="center">
  <img src="docs/assets/header.jpg" alt="fractalgen" width="100%">
</p>

<h3 align="center">Math is beautiful.</h3>

<p align="center">
  fractalgen is a fractal and dynamical-systems wallpaper generator with an interactive GUI<br>
  and customizable recipes. It is designed to render to any screen resolution, up to 16K.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.11%2B-3776AB?style=flat-square" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/looks-129-e8944f?style=flat-square" alt="129 looks">
  <img src="https://img.shields.io/badge/renders-up_to_16K-555?style=flat-square" alt="Renders up to 16K">
  <img src="https://img.shields.io/badge/license-MIT-2ea44f?style=flat-square" alt="MIT">
</p>

<p align="center">
  <strong><a href="https://quantumbagel.net/fractalgen/">Try fractalgen in your browser</a></strong> ·
  <a href="#quick-start">get started</a> ·
  <a href="docs/website.md">website</a> ·
  <a href="#examples">examples</a> ·
  <a href="#the-gui-very-cool-i-promise">interface</a> ·
  <a href="#customizing-a-render">customization</a> ·
  <a href="#extending-fractalgen">adding more</a>
</p>

## Quick start

[Open the live editor](https://quantumbagel.net/fractalgen/) — no installation or account needed. Pick a look, zoom in, change its colors, then save a wallpaper or share the link from **More (⋯)**.

**Want a standalone website?** Build the [browser edition](docs/website.md). All 129 built-in looks run on the visitor’s device. The output is a static folder you can host on GitHub Pages or any static host, with no rendering server.

```sh
python -m pip install -r requirements.txt
python tools/build_site.py --thumbnails
python -m http.server 8000 --bind 127.0.0.1 --directory build/site
```

Open [localhost:8000](http://localhost:8000/). The website uses [WebGPU acceleration](docs/website.md#hardware-acceleration) where supported. Choose **More (⋯) → Renderer** to switch to double-precision CPU rendering or opt into GPU Physarum.

For the native desktop GUI, CLI, Python plugins and 16K rendering:

```sh
git clone https://github.com/quantumbagel/fractalgen && cd fractalgen
python -m venv .venv && source .venv/bin/activate
pip install -e .

fractalgen gui                                   # interactive browser UI
fractalgen render --random 3 --open              # surprise me: three random looks
fractalgen list -l                               # list available looks
fractalgen render julia_dragon --size 3840x2160  # render a wallpaper
fractalgen render --preset 8k iphone             # batch render presets
```

Renders save to `backgrounds/`. Every exported image also stores its full recipe information in the image metadata, so you can inspect or fork a look directly from the image file.

The first render in each session takes a little longer while Numba compiles the kernels.

<p align="center">
  <img src="docs/assets/gui.jpg" width="100%" alt="fractalgen GUI">
</p>

## Examples

<table>
<tr>
<td align="center" width="25%"><img src="docs/assets/looks/mandelbrot_spiral.jpg" alt="mandelbrot_spiral"><br><b>Escape-time</b><br><sub><code>mandelbrot_spiral</code></sub></td>
<td align="center" width="25%"><img src="docs/assets/looks/buddhabrot_nebula.jpg" alt="buddhabrot_nebula"><br><b>Buddhabrots</b><br><sub><code>buddhabrot_nebula</code></sub></td>
<td align="center" width="25%"><img src="docs/assets/looks/newton_star.jpg" alt="newton_star"><br><b>Newton basins</b><br><sub><code>newton_star</code></sub></td>
<td align="center" width="25%"><img src="docs/assets/looks/lyapunov_aurum.jpg" alt="lyapunov_aurum"><br><b>Lyapunov space</b><br><sub><code>lyapunov_aurum</code></sub></td>
</tr>
<tr>
<td align="center" width="25%"><img src="docs/assets/looks/domain_sin_inv.jpg" alt="domain_sin_inv"><br><b>Domain coloring</b><br><sub><code>domain_sin_inv</code></sub></td>
<td align="center" width="25%"><img src="docs/assets/looks/flame_bloom.jpg" alt="flame_bloom"><br><b>Fractal flames</b><br><sub><code>flame_bloom</code></sub></td>
<td align="center" width="25%"><img src="docs/assets/looks/lorenz_butterfly.jpg" alt="lorenz_butterfly"><br><b>Strange attractors</b><br><sub><code>lorenz_butterfly</code></sub></td>
<td align="center" width="25%"><img src="docs/assets/looks/hopalong.jpg" alt="hopalong"><br><b>Orbit maps</b><br><sub><code>hopalong</code></sub></td>
</tr>
<tr>
<td align="center" width="25%"><img src="docs/assets/looks/barnsley_fern.jpg" alt="barnsley_fern"><br><b>IFS fractals</b><br><sub><code>barnsley_fern</code></sub></td>
<td align="center" width="25%"><img src="docs/assets/looks/gray_scott_coral.jpg" alt="gray_scott_coral"><br><b>Reaction-diffusion</b><br><sub><code>gray_scott_coral</code></sub></td>
<td align="center" width="25%"><img src="docs/assets/looks/physarum_biolum.jpg" alt="physarum_biolum"><br><b>Slime mold</b><br><sub><code>physarum_biolum</code></sub></td>
<td align="center" width="25%"><img src="docs/assets/looks/sandpile_ice.jpg" alt="sandpile_ice"><br><b>Sandpiles</b><br><sub><code>sandpile_ice</code></sub></td>
</tr>
<tr>
<td align="center" width="25%"><img src="docs/assets/looks/poincare_ember.jpg" alt="poincare_ember"><br><b>Hyperbolic tilings</b><br><sub><code>poincare_ember</code></sub></td>
<td align="center" width="25%"><img src="docs/assets/looks/harmonograph_gold.jpg" alt="harmonograph_gold"><br><b>Harmonographs</b><br><sub><code>harmonograph_gold</code></sub></td>
<td align="center" width="25%"><img src="docs/assets/looks/caustics_pool.jpg" alt="caustics_pool"><br><b>Caustics</b><br><sub><code>caustics_pool</code></sub></td>
<td align="center" width="25%"><img src="docs/assets/looks/standard_map_golden.jpg" alt="standard_map_golden"><br><b>KAM islands</b><br><sub><code>standard_map_golden</code></sub></td>
</tr>
</table>

<details>
<summary>More gallery examples</summary>

<table>
<tr>
<td width="50%"><img src="docs/assets/julia_dragon.jpg" alt=""><br><sub><code>julia_dragon</code></sub></td>
<td width="50%"><img src="docs/assets/julia_zoom.jpg" alt=""><br><sub>Julia zoom</sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/assets/newton_sextic.jpg" alt=""><br><sub><code>newton_sextic</code></sub></td>
<td width="50%"><img src="docs/assets/julia_snowflake.jpg" alt=""><br><sub><code>julia_snowflake</code></sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/assets/clifford_gold.jpg" alt=""><br><sub><code>clifford_gold</code></sub></td>
<td width="50%"><img src="docs/assets/flow_ember.jpg" alt=""><br><sub>Flow attractor</sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/assets/lyapunov_baba.jpg" alt=""><br><sub><code>lyapunov_baba</code></sub></td>
<td width="50%"><img src="docs/assets/mandelbrot_seahorse.jpg" alt=""><br><sub><code>mandelbrot_seahorse</code></sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/assets/burning_ship_cathedral.jpg" alt=""><br><sub><code>burning_ship_cathedral</code></sub></td>
<td width="50%"><img src="docs/assets/attractor_burst.jpg" alt=""><br><sub>Attractor burst</sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/assets/magnetic_pendulum_tri.jpg" alt=""><br><sub><code>magnetic_pendulum_tri</code></sub></td>
<td width="50%"><img src="docs/assets/domain_exp.jpg" alt=""><br><sub><code>domain_exp</code></sub></td>
</tr>
</table>

</details>

## The GUI (very cool I promise)

Run `fractalgen gui` to launch the local web interface:

- Browse thumbnails, search, or use the **Variations** for random tweaks on existing presets.
- Pan, zoom, and rotate interactively. The app automatically shows the framing for your screen or chosen preset.
- There are many customization options:
  - math parameters in **Look**
  - palettes and exposure in **Color**
  - post-processing effects in **Effects** and **Layers**
- Holding `\` compares with the initial preset. Full undo and redo history tracks all changes.
- Click **Save wallpaper** to export at full resolution (with optional 2x/3x supersampling), or **Save as recipe** to create a custom TOML file with your configuration that can be reused later.

## Concepts

| Concept       | Description                                                               | Defined in                       |
| ------------- | ------------------------------------------------------------------------- | -------------------------------- |
| **generator** | Core algorithm function: `fn(ctx, *, **params) -> RGB`                    | `fractalgen/generators/*.py`     |
| **recipe**    | Named look: generator + params + palette + view + tone + effects + layers | `fractalgen/data/recipes/*.toml` |
| **palette**   | Gradient color stops                                                      | `fractalgen/data/palettes.toml`  |
| **view**      | Coordinate framing: center, zoom, rotation, and aspect fit                | `view = {...}` in recipe         |
| **tone**      | Histogram/contrast normalization before color mapping                     | `tone = {...}` in recipe         |
| **post**      | Ordered post-processing filters (bloom, blur, grain, vignette)            | `[[post]]` tables in recipe      |
| **layers**    | Overlay elements (text, geometric shapes, images)                         | `[[layers]]` tables in recipe    |
| **preset**    | Target resolution paired with recipe filter tags                          | `fractalgen/data/presets.toml`   |

## Customizing a render

### CLI options

```sh
# Override view, palette, parameters, tone, and effects
python -m fractalgen render julia_dragon --size 1920x1080 \
    --set max_iter=900 --palette aurora_r \
    --center -0.1+0.2j --zoom 2 --rotate 30 \
    --tone white=0.85 --post saturation=1.3 vignette=0.35

# Parameter sweeps
python -m fractalgen render julia_dragon --size 960x540 --sweep max_iter=200,400,800

# Fork an existing look into an editable recipe
python -m fractalgen fork physarum_dark_matter my_slime   # writes custom/my_slime.toml
python -m fractalgen render my_slime --size 3840x2160

# Fork a recipe directly from an exported image
python -m fractalgen fork backgrounds/gui/julia_dragon_3840x2160.png dragon_again
```

### Recipe syntax

Recipes live in TOML files under `custom/` and load automatically. You can extend existing looks:

```toml
[recipe.dragon_night]
extends = "julia_dragon"
palette = "abyss"
post = { exposure = -0.3, vignette = 0.4 }

[recipe.dragon_night.portrait]          # applied when height > width
view = { center = [-0.2, 0.25], half_width = 0.6, fit = "fill" }
```

### Layers and effects

Recipes can composite multiple text, shape, or image layers, followed by an ordered chain of post-processing filters:

```toml
[recipe.dragon_title]
extends = "julia_dragon"
background = { fill = "self", dim = 0.15, blur = 24 }

[[recipe.dragon_title.layers]]
type = "text"
text = "FRACTAL"          # fill defaults to "fractal", showing the render through letters
glow = 0.7
bevel = 0.5

[[recipe.dragon_title.post]]
op = "bloom"
amount = 0.6
radius = 80

[[recipe.dragon_title.post]]
op = "vignette"
value = 0.35
```

Run `python -m fractalgen mask` to list layer options, and `python -m fractalgen post` for available effects.

## Extending fractalgen

### Via TOML (`custom/*.toml`)

Define new formulas, palettes, maps, and flows without writing Python:

```toml
[palette.sunset]
stops = ["000000", "ff5500", "ffd27f", "ffffff"]
positions = [0, 0.3, 0.8, 1]

[formula.sine_julia]
z = "c * sin(z)"
julia = true
degree = 1.0
bailout = 50.0

[recipe.sine_glow]
generator = "escape_time"
palette = "sunset"
view = { center = [0, 0], half_width = 3.5, rotation = 30 }
params = { formula = "sine_julia", c = [1.0, 0.1], max_iter = 120 }
```

See `examples/extensions.toml` for more examples (including 2D maps and 3D differential equations).

### Via Python (`custom/*.py`)

Create custom generators or post-processing filters:

```python
import numpy as np
import fractalgen as fg

@fg.generator("ripples", category="fields", uses_view=True,
              param_docs={"waves": "number of wave sources"}, ranges={"waves": (1, 20, 1)})
def ripples(ctx, *, waves: int = 5, freq: float = 12.0, palette="abyss", seed: int = 1):
    """Interference patterns from circular wave sources."""
    re, im = ctx.plane()
    rng = np.random.default_rng(seed)
    amp = sum(np.sin(freq * np.hypot(re - x, im - y)) for x, y in rng.uniform(-1, 1, (waves, 2)))
    return fg.sample_palette(palette, fg.histogram_index(amp, np.ones_like(amp, bool)))

@fg.post_op("scanlines", "Darken alternating row bands", neutral=0.0, range=(0.0, 1.0))
def scanlines(rgb, amount, ctx):
    rows = (np.arange(rgb.shape[0]) // 3) % 2
    return rgb * (1.0 - amount * rows)[:, None, None]
```

You can also create templates with the CLI:

```sh
python -m fractalgen new generator my_waves --view
python -m fractalgen new post my_grade
python -m fractalgen new palette sunset --stops 000000,ff5500,ffd700,ffffff
```

## Batch rendering

```sh
python -m fractalgen presets                            # list size presets
python -m fractalgen render --preset 4k                 # render all 4K presets (3840x2160)
python -m fractalgen render --preset 8k iphone-8k       # render looks tagged "keep"
python -m fractalgen render --preset 16k                # render looks tagged "vip"
python -m fractalgen render --preset 8k --tag vip --jobs 4
```

| Preset      | Dimensions |     | Preset            | Dimensions |
| ----------- | ---------- | --- | ----------------- | ---------- |
| `4k`        | 3840x2160  |     | `iphone`          | 1290x2796  |
| `5k`        | 5120x2880  |     | `iphone-8k`       | 3840x8320  |
| `8k`        | 7680x4320  |     | `iphone-16k`      | 7680x16640 |
| `16k`       | 15360x8640 |     | `ipad`            | 2048x2732  |
| `macbook`   | 3456x2234  |     | `ultrawide`       | 3440x1440  |
| `dual-4k`   | 7680x2160  |     | `ultrawide-5k`    | 5120x2160  |
| `triple-4k` | 11520x2160 |     | `super-ultrawide` | 5120x1440  |

## Python API

This is pretty simple for now and doesn't provide much "useful" functionality for scripting.

```python
import fractalgen as fg

fg.bootstrap()
rgb = fg.render("julia_dragon", 1920, 1080)
fg.save_image("dragon.png", rgb)
```

## Development

```sh
python -m unittest discover tests   # unit tests and thumbnail smoke renders
python tools/parity.py BASELINE_DIR # verify output against reference baselines
python tools/benchmark.py           # render, recolor, CPU time, peak RSS and frame hashes
python tools/gui_check.py --all     # browser GUI test (requires playwright)
python -m fractalgen doctor         # verify dependencies and test render
```

See [rendering benchmarks](docs/performance.md) for measurements and how to compare two checkouts, [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidelines and [CHANGELOG.md](CHANGELOG.md) for release notes.

## License

[MIT](LICENSE)
