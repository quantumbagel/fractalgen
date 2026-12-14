#!/usr/bin/env python3
"""Compare new recipe renders against baselines rendered by the old code.

    python tools/parity.py BASELINE_DIR [names...]
    python tools/parity.py --exact-against OLD_CHECKOUT [names...]

BASELINE_DIR holds ``<name>.land.npy`` (384x216) and ``<name>.port.npy``
(216x468) uint8 renders. Prints per-recipe max / mean abs difference and the
fraction of pixels that moved by more than 2/255.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def hashes(root: Path, names: list[str]) -> dict[str, list[str]]:
    """Strict smoke parity, not a timing benchmark. Run in a dedicated process."""
    if not (root / "fractalgen/__init__.py").is_file():
        raise ValueError(f"Not a fractalgen checkout: {root}")
    sys.path.insert(0, str(root.resolve()))
    import fractalgen as fg
    from fractalgen.color import to_uint8

    fg.bootstrap()
    fg.context.REFERENCE_PIXELS = 480 * 270  # match tests/test_recipes.py
    names = names or [
        n for n, r in fg.RECIPES.items() if r.source.startswith(str(fg.loader.DATA_DIR))
    ]
    result = {}

    def check(name, w, h, **kwargs):
        rgb = fg.RECIPES.get(name).render(w, h, **kwargs)
        result[f"{name}:{w}x{h}"] = [
            hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
            for a in (rgb, to_uint8(rgb))
        ]

    for name in names:
        check(name, 96, 54)
        check(name, 54, 117)
    # Odd sizes include the exact center, where Newton roots can tie. Also
    # exercise strip assembly, rotation, portrait overrides and tone replay.
    for name in (
        "newton_sextic",
        "newton_quartic",
        "newton_star",
        "julia_dragon",
        "mandelbrot_cosmic",
        "lyapunov_ab",
        "domain_poly",
        "popcorn",
    ):
        if name in names:
            for w, h in ((721, 406), (269, 601)):
                check(
                    name,
                    w,
                    h,
                    n_strips=4,
                    overrides={"view": {"rotation": 28.25}, "tone": {"curve": 1.13}},
                )
    return result


def exact(old: Path, names: list[str]) -> int:
    def frames(root):
        args = [sys.executable, __file__, "--hashes", str(root), *names]
        return json.loads(subprocess.check_output(args, text=True))

    before, after = frames(old), frames(ROOT)
    mismatches = sorted(
        k for k in before.keys() | after.keys() if before.get(k) != after.get(k)
    )
    for key in mismatches:
        print(
            key,
            "missing frame"
            if key not in before or key not in after
            else "pixel change"
            if before[key][1] != after[key][1]
            else "float-only change",
        )
    print(
        f"{len(mismatches)} mismatches across {len(before.keys() | after.keys())} frames"
    )
    return int(bool(mismatches))


SIZES = {"land": (384, 216), "port": (216, 468)}


def main() -> int:
    if sys.argv[1] == "--hashes":
        print(json.dumps(hashes(Path(sys.argv[2]), sys.argv[3:])))
        return 0
    if sys.argv[1] == "--exact-against":
        return exact(Path(sys.argv[2]), sys.argv[3:])
    sys.path.insert(0, str(ROOT))
    from fractalgen import RECIPES, bootstrap
    from fractalgen.color import to_uint8

    base = Path(sys.argv[1])
    bootstrap()
    names = sys.argv[2:] or RECIPES.names()
    bad = 0
    for name in names:
        for tag, (w, h) in SIZES.items():
            ref_path = base / f"{name}.{tag}.npy"
            if not ref_path.exists():
                print(f"{name:28s} {tag}  (no baseline)")
                continue
            ref = np.load(ref_path).astype(np.int16)
            t0 = time.perf_counter()
            try:
                new = to_uint8(RECIPES.get(name).render(w, h)).astype(np.int16)
            except Exception as exc:  # report and keep going
                print(f"{name:28s} {tag}  ERROR {type(exc).__name__}: {exc}")
                bad += 1
                continue
            d = np.abs(new - ref)
            frac = float((d > 2).mean())
            ok = frac < 0.001
            bad += not ok
            print(
                f"{name:28s} {tag}  max={int(d.max()):3d} mean={d.mean():7.4f} moved={frac:7.4%}  "
                f"{'ok' if ok else 'DIFF'}  ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )
    print(f"{bad} mismatching render(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
