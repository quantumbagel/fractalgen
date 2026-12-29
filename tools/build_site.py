"""Build a static site. Only --thumbnails requires the native render dependencies."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
SITE = ROOT / "build/site"
VERSION = "0.29.3"
CDN = f"https://cdn.jsdelivr.net/pyodide/v{VERSION}/full/"
RUNTIME = {
    "pyodide-lock.json": "3256ffc76388de0e37f4b34d42ab484268d1afc675179ff97b2a5bb14f84ccac",
    "pyodide.js": "718d40f1c015dd25ec724cc8fc4e2325d6a45a92ae225121ff6953f224a16f72",
    "pyodide.asm.js": "1263f02b5b26099b96112378156f242dd98b39a8201ba7765e5fe3d455c5ce91",
    "pyodide.asm.wasm": "e2f4ee75b325e35eb31bfb8c613d4dd5098f5502c156a97847686875b5025480",
    "python_stdlib.zip": "4298b6ee445cb724c3973437da47789752b9e6ff4e26619026b283ec801fc46b",
    "LICENSE": "1f256ecad192880510e84ad60474eab7589218784b9a50bc7ceee34c2b91f1d5",
}


def download(folder: Path, name: str, digest: str) -> Path:
    path = folder / name
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
        return path
    url = CDN + name
    if name == "LICENSE":
        url = f"https://raw.githubusercontent.com/pyodide/pyodide/{VERSION}/LICENSE"
    print(f"Downloading {name}", flush=True)
    with urllib.request.urlopen(url, timeout=90) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Wrong SHA-256 for {url}; refusing to bundle it")
    path.write_bytes(data)
    return path


def runtime(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    lock = download(folder, "pyodide-lock.json", RUNTIME["pyodide-lock.json"])
    packages = json.loads(lock.read_bytes())["packages"]
    assets = dict(RUNTIME)
    pending = ["numpy", "scipy", "pillow"]
    while pending:
        package = packages[pending.pop()]
        if package["file_name"] not in assets:
            assets[package["file_name"]] = package["sha256"]
            pending.extend(package["depends"])
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda name: download(folder, name, assets[name]), assets))


def reuse_gallery(site: Path) -> None:
    # Fetch data only: never copy JavaScript from the previous deployment.
    base = "https://quantumbagel.net/fractalgen/"
    with urllib.request.urlopen(base + "gallery.js", timeout=30) as response:
        raw = response.read(256 * 1024).decode().strip()
    files = json.loads(raw.removeprefix("export default ").removesuffix(";"))
    if not isinstance(files, dict) or not files or len(files) > 1024:
        raise ValueError("Invalid published gallery")
    paths = set()
    for pair in files.values():
        if not isinstance(pair, dict) or pair.keys() != {"land", "port"}:
            raise ValueError("Missing gallery orientation")
        for path in pair.values():
            if not re.fullmatch(r"\./gallery/[a-f0-9]{24}\.png", path):
                raise ValueError("Unexpected thumbnail path")
            paths.add(path[2:])
    (site / "gallery").mkdir(exist_ok=True)

    def fetch(path):
        with urllib.request.urlopen(base + path, timeout=45) as response:
            data = response.read(512 * 1024)
        if not data.startswith(b"\x89PNG\r\n\x1a\n") or not data.endswith(b"IEND\xaeB\x60\x82"):
            raise ValueError(f"Bad gallery image: {path}")
        (site / path).write_bytes(data)

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(fetch, sorted(paths)))
    (site / "gallery.js").write_text("export default " + json.dumps(files) + ";\n", encoding="utf-8")
    print(f"Reused {len(paths)} published images")


def gallery(site: Path) -> None:
    """Render once on the build machine, never in the interactive worker."""
    sys.path.insert(0, str(ROOT))
    import fractalgen as fg
    from fractalgen.color import to_image

    # Do not execute plugins or include any local looks, even if they shadow built-ins.
    fg.loader._load_builtins()
    fg.recipe.finalize_recipes()
    folder = site / "gallery"
    folder.mkdir(exist_ok=True)
    files = {}
    for name, recipe in fg.RECIPES.items():
        if not Path(recipe.source).is_relative_to(fg.loader.DATA_DIR):
            continue
        print(f"Gallery: {name}", flush=True)
        files[name] = {}
        for orient, w, h in [("land", 192, 108), ("port", 108, 192)]:
            rgb = recipe.render(w, h)
            path = folder / f"{hashlib.sha256(rgb.tobytes()).hexdigest()[:24]}.png"
            to_image(rgb).save(path)
            files[name][orient] = "./gallery/" + path.name
    (site / "gallery.js").write_text(
        "export default " + json.dumps(files) + ";\n", encoding="utf-8"
    )


def bundle(
    site: Path, public_url: str = "https://quantumbagel.net/fractalgen/"
) -> None:
    public_url = escape(public_url.rstrip("/") + "/")
    # Ship only package sources/data, never user plugins, uploads, caches or output.
    source = ROOT / "fractalgen"
    static = source / "gui/static"
    site.mkdir(parents=True, exist_ok=True)
    for name in ("js", "vendor"):
        shutil.copytree(static / name, site / "static" / name, dirs_exist_ok=True)
    for path in static.glob("*.css"):
        shutil.copyfile(path, site / "static" / path.name)
    for name in ("spiral.jpg", "spiral-phone.jpg"):
        shutil.copyfile(ROOT / "docs/assets" / name, site / name)
    html = (static / "index.html").read_text(encoding="utf-8")
    html = html.replace("/static/js/main.js", "./start.js").replace(
        'href="/static/', 'href="./static/'
    )
    # Crawlers don't run the editor; the card image needs an absolute public URL.
    html = html.replace(
        "</head>",
        f'''<meta name="description" content="Make a wallpaper from fractals and dynamical systems. Explore 129 looks, change the colors and render on your device.">
<meta property="og:type" content="website">
<meta property="og:title" content="fractalgen — Make a wallpaper with math">
<meta property="og:description" content="Explore 129 mathematical wallpapers. Zoom, recolor and save your own in the browser.">
<meta property="og:url" content="{public_url}">
<meta property="og:image" content="{public_url}spiral.jpg">
<meta property="og:image:alt" content="A spiraling green coastline of the Mandelbrot set">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:image" content="{public_url}spiral.jpg">
<meta name="twitter:title" content="fractalgen — Make a wallpaper with math">
<meta name="twitter:description" content="Explore 129 mathematical wallpapers, rendered on your device.">
</head>''',
    )
    (site / "index.html").write_text(html, encoding="utf-8")
    for path in WEB.glob("*.js"):
        shutil.copyfile(path, site / path.name)
    shutil.copyfile(ROOT / "LICENSE", site / "LICENSE")
    (site / ".nojekyll").touch()
    (site / "gallery.js").write_text("export default {};\n", encoding="utf-8")
    with zipfile.ZipFile(site / "engine.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(source.rglob("*")):
            if path.suffix in (".py", ".toml") and path.is_file():
                archive.write(path, path.relative_to(ROOT))
        for path in sorted(WEB.glob("*.py")):
            archive.write(path, path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    previews = parser.add_mutually_exclusive_group()
    previews.add_argument("--reuse-gallery", action="store_true", help="copy existing published thumbnails without rendering")
    previews.add_argument(
        "--thumbnails",
        action="store_true",
        help="pre-render the built-in gallery (recommended for hosting)",
    )
    parser.add_argument(
        "--public-url",
        default="https://quantumbagel.net/fractalgen/",
        help="Absolute site URL for Open Graph and X preview images",
    )
    args = parser.parse_args()
    runtime(SITE / "runtime")
    bundle(SITE, args.public_url)
    if args.thumbnails:
        gallery(SITE)
    elif args.reuse_gallery:
        reuse_gallery(SITE)
    size = sum(p.stat().st_size for p in SITE.rglob("*") if p.is_file())
    print(
        f"{SITE} ({size / 2**20:.1f} MiB)\nPreview: python -m http.server 8000 --bind 127.0.0.1 --directory build/site"
    )
