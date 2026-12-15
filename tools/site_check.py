"""Test the built website under a subpath using a static-only host and Chromium."""

import argparse
import os
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from playwright.sync_api import sync_playwright

SITE = Path(__file__).resolve().parents[1] / "build/site"


class Static(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def translate_path(self, path):
        return super().translate_path(path.removeprefix("/site"))


def ready(page):
    page.wait_for_function(
        """document.querySelector('[role=alert]') || window.fg?.S.ui.toasts.length ||
        window.fg?.S.view.error || (!window.fg?.S.view.busy && document.querySelector('.frame img')?.naturalWidth > 0)""",
        timeout=90000,
    )
    assert page.evaluate("!!window.fg?.S.view.img && !fg.S.view.error"), page.locator(
        "body"
    ).inner_text()


def check(page, url, all_recipes):
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on(
        "console",
        lambda msg: (
            print(msg.text[:1000]) if msg.type in ("error", "warning") else None
        ),
    )
    page.on(
        "request",
        lambda r: (
            errors.append(r.url)
            if not r.url.startswith((url, "blob:", "data:"))
            else None
        ),
    )
    page.on(
        "response",
        lambda r: errors.append(f"{r.status} {r.url}") if r.status >= 400 else None,
    )
    page.goto(url)
    ready(page)
    names = page.evaluate("fg.S.catalog.recipes.map(r => r.name)")
    print("Ready:", len(names), "looks", flush=True)
    assert len(names) >= 129 and page.evaluate("fg.S.catalog.platform") == "web"
    page.locator(".look-btn").click()
    page.wait_for_selector(".gallery .card img")
    page.keyboard.press("Escape")
    page.locator(".topbar .btn.primary").click()
    page.wait_for_selector(".size-grid")
    assert "Wallpapers folder" not in page.locator(".modal").inner_text()
    page.locator(".size-card").filter(has_text="15360×8640").first.click()
    assert page.locator(".modal-foot .btn.primary").is_disabled()
    page.keyboard.press("Escape")
    cases = (
        names
        if all_recipes
        else [
            "mandelbrot_cosmic",
            "sine_julia",
            "newton_sextic",
            "lyapunov_ab",
            "domain_exp",
            "dragon_lettering",
            "seahorse_porthole",
            "burning_ship_cathedral",
        ]
    )
    for name in cases:
        info = page.evaluate(
            """async name => {
          const {apiJson, apiRender} = await import('./static/js/util.js');
          const state = await apiJson(`/api/state?recipe=${encodeURIComponent(name)}&w=128&h=72`);
          const {blob, ms} = await apiRender({...state, client:'check', seq:1});
          const img = await createImageBitmap(blob);
          const canvas = new OffscreenCanvas(img.width, img.height);
          const ctx = canvas.getContext('2d'); ctx.drawImage(img,0,0);
          const data = ctx.getImageData(0,0,img.width,img.height).data;
          return [img.width, img.height, data.some((v,i) => v !== data[i%4]), ms];
        }""",
            name,
        )
        print(name, info, flush=True)
        assert info[:3] == [128, 72, True], name
    page.wait_for_selector(".look-btn img")
    page.evaluate("""async () => {
      const {apiUpload,apiRender} = await import('./static/js/util.js');
      const {blob} = await apiRender({...fg.stateForApi(),client:'file'});
      const {path} = await apiUpload(new File([blob], 'layer.png', {type: 'image/png'}));
      fg.S.state.layers.push({type:'image',image:path});
      await fg.saveRecipe('site_check', false);
    }""")
    page.goto(url + "?reopen")
    ready(page)
    assert page.evaluate(
        "fg.S.catalog.recipes.some(r => r.custom && r.name === 'site_check')"
    )
    page.evaluate("fg.loadRecipe('site_check')")
    page.wait_for_function(
        "fg.S.state.recipe === 'site_check' && fg.S.state.layers.length > 0"
    )
    # No network, even for a new export that needs an image from IndexedDB.
    page.context.set_offline(True)
    for fmt in ("png", "jpg"):
        with page.expect_download(timeout=90000) as event:
            page.evaluate(
                "fmt => fg.startExport({width:240, height:135, supersample:2, format:fmt})",
                fmt,
            )
        download = event.value
        data = download.path().read_bytes()
        assert data.startswith(b"\x89PNG" if fmt == "png" else b"\xff\xd8")
        assert download.suggested_filename.endswith(f"240x135.{fmt}")
        print("Downloaded", download.suggested_filename, len(data), "bytes")
    assert not errors, errors
    print("Static site passed; no backend or third-party requests.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all", action="store_true", help="also render every shipped look at 128x72"
    )
    args = parser.parse_args()
    if not (SITE / "index.html").is_file():
        parser.error("run python tools/build_site.py first")
    handler = partial(Static, directory=str(SITE))
    with (
        ThreadingHTTPServer(("127.0.0.1", 0), handler) as server,
        sync_playwright() as pw,
    ):
        threading.Thread(target=server.serve_forever, daemon=True).start()
        browser = pw.chromium.launch(executable_path=os.environ.get("CHROMIUM_PATH"))
        try:
            check(
                browser.new_page(),
                f"http://127.0.0.1:{server.server_port}/site/",
                args.all,
            )
        finally:
            browser.close()
            server.shutdown()


if __name__ == "__main__":
    main()
