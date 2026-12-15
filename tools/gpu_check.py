"""Compare actual WebGPU and CPU renders in a built static site (requires hardware)."""

import argparse
import os
import statistics
import threading
from functools import partial
from http.server import ThreadingHTTPServer

from playwright.sync_api import sync_playwright
from site_check import SITE, Static, ready

PAIR = """async ({name, w, h, params, repeat}) => {
  const {apiJson, apiRender} = await import('./static/js/util.js');
  const state = await apiJson(`/api/state?recipe=${name}&w=${w}&h=${h}`);
  Object.assign(state.params, params);
  const canvas = new OffscreenCanvas(w, h), ctx = canvas.getContext('2d', {willReadFrequently:true});
  const runs = [];
  let reference;
  // Alternating backends invalidates field, simulation, RGB and tone caches.
  for (let i = 0; i < repeat * 2; i++) {
    const accelerate = !!(i % 2);
    const computeMode = !accelerate ? "cpu" : name.startsWith("physarum") ? "fast" : "auto";
    const start = performance.now();
    const {blob, compute, refined, gpuUnavailable} = await apiRender({...state, client:'gpu-test', seq:0, computeMode});
    const ms = performance.now() - start;
    if (gpuUnavailable) throw new Error('WebGPU failed; inspect browser console');
    const image = await createImageBitmap(blob);
    if (image.width !== w || image.height !== h) throw new Error('Wrong dimensions');
    ctx.drawImage(image, 0, 0); image.close();
    const pixels = ctx.getImageData(0, 0, w, h).data;
    let delta = 0, changed = 0;
    if (!accelerate) reference = pixels;
    for (let p=0; p<pixels.length; p+=4) {
      let peak = 0;
      for (let c=0; c<3; c++) {
        const d = Math.abs(pixels[p+c]-reference[p+c]);
        delta += d; peak = Math.max(d, peak);
      }
      if (peak > 2) changed++;
    }
    if (!pixels.some((v,j)=>v!==pixels[j%4])) throw new Error('Blank render');
    runs.push({compute, ms, refined, mae:delta/(3*w*h), changed:changed/(w*h)});
  }
  return runs;
}"""


def compare(page, name, size, repeat, *, params=None, cpu_only=False, max_error=2.0):
    w, h = size
    runs = page.evaluate(
        PAIR, {"name": name, "w": w, "h": h, "params": params or {}, "repeat": repeat}
    )
    cpu, gpu = runs[::2], runs[1::2]
    a, b = (statistics.median(r["ms"] for r in group) for group in (cpu, gpu))
    diff = max(r["mae"] for r in gpu)
    print(
        f"{name:25s} {w}x{h} CPU {a:.1f} ms, {gpu[-1]['compute']} {b:.1f} ms, {a / b:.2f}x, "
        f"mean RGB error {diff:.4f}/255, >2 levels {gpu[-1]['changed']:.2%}, refined {gpu[-1]['refined']}",
        flush=True,
    )
    assert all(r["compute"] != "WebGPU" for r in cpu)
    assert all((r["compute"] == "WebGPU") != cpu_only for r in gpu), runs
    if max_error is not None:
        assert diff <= max_error, runs


def check(page, url, benchmark):
    page.on(
        "console", lambda m: print(m.text) if m.type in ("warning", "error") else None
    )
    page.goto(url)
    ready(page)
    gpu = page.evaluate("fg.S.catalog.gpu")
    if not gpu or gpu.get("reason"):
        raise SystemExit(f"Hardware WebGPU required: {gpu}")
    print("Adapter:", gpu["name"])
    page.locator('button[title="More"]').click()
    renderer = page.get_by_label("Renderer", exact=True)
    for mode, expected in (("cpu", "CPU / cache"), ("auto", "WebGPU")):
        renderer.select_option(mode)
        page.wait_for_function(
            "v => !fg.S.view.busy && fg.S.view.compute === v", arg=expected
        )
    page.keyboard.press("Escape")
    for kind in (
        "mandelbrot",
        "julia",
        "burning_ship",
        "buffalo",
        "tricorn",
        "phoenix",
        "celtic",
        "multibrot3",
        "multibrot4",
    ):
        print(kind, end=": ")
        compare(page, "mandelbrot_cosmic", (391, 217), 1, params={"formula": kind})
    compare(page, "mandelbrot_seahorse", (640, 360), 1, cpu_only=True, max_error=0)
    compare(page, "newton_sextic", (303, 407), 1)
    compare(
        page,
        "gray_scott_coral",
        (321, 181),
        1,
        params={"steps": 301, "sim_scale": 0.09},
    )
    compare(
        page,
        "physarum_biolum",
        (320, 180),
        1,
        params={"chunks": 1, "inner_steps": 5, "agent_count": 60000, "sim_scale": 0.12},
        max_error=5,
    )
    if benchmark:
        for name in (
            "mandelbrot_cosmic",
            "julia_dragon",
            "newton_sextic",
            "newton_quartic",
        ):
            compare(page, name, (960, 540), 3)
        compare(page, "gray_scott_coral", (640, 360), 3, max_error=12)
        # Network growth is chaotic; compare timing, not per-pixel equality.
        compare(page, "physarum_biolum", (640, 360), 3, max_error=None)
    with page.expect_download(timeout=90000) as download:
        page.evaluate("fg.loadRecipe('julia_dragon')")
        page.evaluate('fg.startExport({width:800,height:450,format:"png"})')
    assert download.value.path().read_bytes().startswith(b"\x89PNG")
    assert page.evaluate("fg.S.exportJob.compute") == "WebGPU"
    print("GPU export passed")

    # The startup preview must still finish if the first GPU submission fails.
    # Replace only the test page's GPU module, never the production worker.
    page.route(
        "**/gpu.js",
        lambda route: route.fulfill(
            content_type="text/javascript",
            body="export async function createGPU(){return {name:'test',async compute(){throw Error('injected device loss')}}}",
        ),
    )
    page.goto(url + "?fallback")
    ready(page)
    assert page.evaluate(
        'fg.S.catalog.gpu.reason && fg.S.view.compute === "CPU / cache"'
    )
    assert page.evaluate("fg.S.view.img && !fg.S.view.error")
    print("Injected GPU failure recovered on CPU")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="include full simulation budgets and median timings",
    )
    options = parser.parse_args()
    with (
        ThreadingHTTPServer(
            ("127.0.0.1", 0), partial(Static, directory=SITE)
        ) as server,
        sync_playwright() as pw,
    ):
        threading.Thread(target=server.serve_forever, daemon=True).start()
        browser = pw.chromium.launch(
            executable_path=os.environ.get("CHROMIUM_PATH"), args=["--enable-gpu"]
        )
        try:
            check(
                browser.new_page(),
                f"http://127.0.0.1:{server.server_port}/site/",
                options.benchmark,
            )
        finally:
            browser.close()
            server.shutdown()
