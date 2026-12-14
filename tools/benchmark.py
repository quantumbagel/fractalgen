"""Benchmark shipped recipes in fresh processes. See docs/performance.md."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = (
    "mandelbrot_cosmic:1920x1080",
    "mandelbrot_seahorse:1280x720",
    "julia_dragon:1290x2796",
    "newton_sextic:1920x1080",
    "lyapunov_ab:1280x720",
    "domain_exp:1920x1080",
    "sandpile:640x360",
    "mandelbrot_cosmic:3840x2160",
)


def run(case, repeat, encode):
    import resource

    import numba
    import numpy as np
    import PIL

    import fractalgen as fg
    from fractalgen import fieldcache, simcache
    from fractalgen.color import to_uint8
    from fractalgen.engine import default_n_strips
    from fractalgen.tomlout import image_meta

    fg.bootstrap()
    name, size = case.split(":")
    w, h = map(int, size.split("x"))
    recipe = fg.RECIPES.get(name)
    strips = default_n_strips(w, h)
    result = {
        "case": case,
        "threads": numba.get_num_threads(),
        "numpy": np.__version__,
        "numba": numba.__version__,
        "pillow": PIL.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "repeat": repeat,
    }

    def measure(label, fn, count):
        wall, cpu = [], []
        for i in range(count):
            t, c = time.perf_counter(), time.process_time()
            value = fn()
            wall.append(time.perf_counter() - t)
            cpu.append(time.process_time() - c)
            if i + 1 < count:
                del value
        result[label] = round(statistics.median(wall) * 1000, 3)
        result[label + "_cpu"] = round(statistics.median(cpu) * 1000, 3)
        return value

    def fresh():
        fieldcache.clear()
        simcache.clear()
        return recipe.render(w, h, n_strips=strips)

    def digest(array):
        return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()

    first = digest(measure("first", fresh, 1))
    rgb = measure("render", fresh, repeat)
    result["rgb"] = digest(rgb)
    if first != result["rgb"]:
        raise RuntimeError(f"{case}: first and warm renders differ")
    result["pixels"] = digest(measure("convert", lambda: to_uint8(rgb), repeat))
    if encode:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "render.png"
            meta = image_meta(recipe, w, h)
            measure("png", lambda: fg.save_image(path, rgb, meta=meta), repeat)
            result["bytes"] = path.stat().st_size
    rgb = None  # release the frame before timing edits
    # Different edits force RGB misses while leaving the geometry unchanged.
    edits = iter(range(repeat))

    def edit():
        i = next(edits)
        if "palette" in recipe.spec.params:
            change = {
                "palette": ["000000", f"{(i + 1) * 7919 % 0x1000000:06x}", "ffffff"]
            }
        else:
            change = {"tone": {"curve": 1.1 + i * 0.01}}
        return recipe.render(w, h, overrides=change, n_strips=strips)

    result["edited"] = digest(measure("edit", edit, repeat))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result["rss_mib"] = round(peak / (1024**2 if sys.platform == "darwin" else 1024), 1)
    return result


def main():
    p = argparse.ArgumentParser(
        description="Median wall and process CPU milliseconds; peak RSS in MiB (macOS/Linux)."
    )
    p.add_argument("cases", nargs="*", metavar="RECIPE:WxH")
    p.add_argument(
        "--root", type=Path, default=ROOT, help="checkout containing fractalgen/"
    )
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument(
        "--png", action="store_true", help="include PNG export and file size"
    )
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--compare", type=Path, help="report relative speed; fail on changed frames"
    )
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.repeat < 1 or not (args.root / "fractalgen/__init__.py").is_file():
        p.error("need a positive repeat count and a checkout containing fractalgen")
    if args.worker:
        sys.path.insert(0, str(args.root.resolve()))
        print(json.dumps(run(args.cases[0], args.repeat, args.png)))
        return
    before = json.loads(args.compare.read_text()) if args.compare else {}
    results = {}
    failures = []
    for case in args.cases or before.keys() or DEFAULTS:
        if args.compare and (
            case not in before or before[case]["repeat"] != args.repeat
        ):
            p.error(f"{case}: comparison requires a matching case and repeat count")
        cmd = [
            sys.executable,
            __file__,
            "--worker",
            "--root",
            str(args.root),
            "--repeat",
            str(args.repeat),
            case,
        ]
        row = json.loads(
            subprocess.check_output(cmd + (["--png"] if args.png else []), text=True)
        )
        results[case] = row
        print(
            case,
            " ".join(f"{k}={v}" for k, v in row.items() if isinstance(v, (int, float))),
            flush=True,
        )
        if args.compare:
            old = before[case]
            if any(row[k] != old[k] for k in ("rgb", "pixels", "edited")):
                failures.append(case)
            print(
                "  before/after:",
                " ".join(
                    f"{k}={old[k] / row[k]:.2f}x"
                    for k in (
                        "first",
                        "render",
                        "render_cpu",
                        "convert",
                        "edit",
                        "edit_cpu",
                        "rss_mib",
                        "png",
                        "bytes",
                    )
                    if k in old and row.get(k)
                ),
                flush=True,
            )
    if args.output:
        args.output.write_text(json.dumps(results, indent=2) + "\n")
    if failures:
        raise SystemExit("Frame hash mismatch: " + ", ".join(failures))


if __name__ == "__main__":
    main()
