"""Test the built website under a subpath using a static-only host and Chromium."""

import argparse
import os
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from playwright.sync_api import sync_playwright

SITE = Path(__file__).resolve().parents[1] / "build/site"


class StaticServer(ThreadingHTTPServer):
    request_queue_size = 64  # Chromium fetches ES modules and the runtime in parallel.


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


def check_phone(browser, url):
    page = browser.new_page(
        viewport={"width": 390, "height": 844},
        device_scale_factor=3,
        is_mobile=True,
        has_touch=True,
    )
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.add_init_script("""navigator.canShare = () => true;
        navigator.share = async data => {window.shared = data};""")
    pending = []
    page.route("**/engine.zip", lambda route: pending.append(route))
    with page.expect_request("**/engine.zip"):
        page.goto(url)
    page.wait_for_selector(".launch-art")
    gallery = page.locator(".launch-strip button")
    expected = "mandelbrot_spiral"
    if gallery.count():
        gallery.filter(has=page.locator('img[alt="julia dragon"]')).tap()
        expected = "julia_dragon"
    pending[0].continue_()
    page.unroute("**/engine.zip")
    ready(page)
    assert page.evaluate("fg.S.state.recipe") == expected
    # A symmetric pinch must zoom without changing the center.
    cdp = page.context.new_cdp_session(page)
    frame = page.locator(".frame").bounding_box()
    x, y = frame["x"] + frame["width"] / 2, frame["y"] + frame["height"] / 2
    old = page.evaluate("fg.S.state.view")
    for step, span in [
        ("touchStart", 40),
        ("touchMove", 60),
        ("touchMove", 80),
        ("touchEnd", 0),
    ]:
        points = [{"x": x + d, "y": y} for d in (-span, span)] if span else []
        cdp.send("Input.dispatchTouchEvent", {"type": step, "touchPoints": points})
    view = page.evaluate("fg.S.state.view")
    assert abs(view["half_width"] / old["half_width"] - 0.5) < 0.001, view
    assert all(abs(a - b) < 1e-6 for a, b in zip(view["center"], old["center"])), view
    page.locator('.topbar [title="More"]').tap()
    page.locator(".recipe-link").tap()
    link = page.evaluate("shared.url")
    assert link.startswith(url + "#")
    page.goto(link)
    page.reload()
    ready(page)
    assert page.evaluate("fg.S.state.view") == view
    page.locator(".look-btn").tap()
    assert page.locator(".gallery .card").count() == 12
    page.get_by_label("Search looks").fill("seahorse")
    assert page.locator(".gallery .card").count() > 0
    page.locator(".modal-head .close").tap()
    with page.expect_download(timeout=90000) as quick:
        page.locator(".topbar .primary").tap()
    assert quick.value.suggested_filename.endswith("1170x2532.png")
    page.locator(".modal-head .close").tap()
    page.locator('.topbar [title="More"]').tap()
    page.get_by_text("Export options…", exact=True).tap()
    submit = page.locator(".export-submit")
    assert "1170×2532" in submit.inner_text()
    for width in (320, 390):
        page.set_viewport_size({"width": width, "height": 844})
        box = submit.bounding_box()
        assert box["height"] >= 44 and 0 <= box["x"] <= width - box["width"], box
    page.locator(".size-card").filter(has_text="Custom").tap()
    page.get_by_label("Width (px)").fill("180")
    page.get_by_label("Height (px)").fill("390")
    with page.expect_download() as event:
        submit.tap()
    assert event.value.suggested_filename.endswith("180x390.png")
    page.get_by_text("Share image", exact=True).tap()
    assert page.evaluate(
        "shared.files[0].type === 'image/png' && shared.files[0].size > 0"
    )
    assert not errors, errors
    page.close()
    print("Phone startup, pinch, gallery, sharing and download passed.")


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
    assert not page.locator(".size-card").filter(has_text="15360×8640").count()
    page.locator(".size-card").filter(has_text="Custom").click()
    page.get_by_label("Width (px)").fill("15360")
    page.get_by_label("Height (px)").fill("8640")
    assert page.locator(".modal-foot .btn.primary").is_disabled()
    assert "Browser limit" in page.locator(".modal [role=alert]").inner_text()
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
        StaticServer(("127.0.0.1", 0), handler) as server,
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
            check_phone(browser, f"http://127.0.0.1:{server.server_port}/site/")
        finally:
            browser.close()
            server.shutdown()


if __name__ == "__main__":
    main()
