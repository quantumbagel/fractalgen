"""Exercise Formula Studio in a freshly bundled site using Playwright and the local Pyodide runtime."""

import os
import tempfile
import threading
from functools import partial
from pathlib import Path

from build_site import SITE, bundle
from playwright.sync_api import sync_playwright
from site_check import Static, StaticServer, ready


def check(browser, url):
    page = browser.new_page(viewport={"width": 1280, "height": 800})
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(url)
    ready(page)
    page.evaluate("fg.loadRecipe('mandelbrot_cosmic')")
    page.wait_for_function("fg.S.state.recipe === 'mandelbrot_cosmic'")
    page.set_default_timeout(8000)
    page.locator('[data-node="generator"] .graph-title').click()
    editor = page.locator("#studio-inline-equation")
    assert editor.input_value() == "z^2 + c"
    editor.fill("z.foo()")
    editor.press("Enter")
    page.wait_for_selector('#studio-inline-equation[aria-invalid="true"]')
    assert not page.evaluate("fg.S.state.params.equation")

    source = "z^3 + a*c + 0.1*b*zp"
    editor.fill(source)
    editor.press("Enter")
    page.wait_for_selector('[aria-label="Slider a"]')
    assert page.evaluate("fg.S.state.params.coefficients") == {"a": 1, "b": 1}
    page.get_by_text("Explore and evolve", exact=True).click()
    page.get_by_text("Sketch nearby looks", exact=True).click()
    page.locator(".explore-tile:enabled").nth(8).wait_for()
    page.locator(".explore-tile").first.click()
    chosen = page.evaluate("fg.S.state.params")
    assert chosen["coefficients"] != {"a": 1, "b": 1}
    page.get_by_text("Pick a Julia constant", exact=True).click()
    page.get_by_text("Use this constant", exact=True).click()
    page.wait_for_function("fg.S.state.params.julia_mode")
    page.get_by_text("Try a mutation", exact=True).click()
    assert editor.input_value() != source
    page.get_by_text("Undo mutation", exact=True).click()
    assert editor.input_value() == source

    # Exercise both the GPU-eligible path and a CPU-only formula in the real worker.
    for equation in (source, "z^2 + a*c + 0.1*b*sin(z)"):
        info = page.evaluate(
            """async equation => {
            const {apiRender} = await import('./static/js/util.js');
            const state = fg.stateForApi();
            const params = {...state.params, equation, max_iter: 60};
            const {blob} = await apiRender({...state, params, width: 384, height: 216, client: 'studio'});
            const img = await createImageBitmap(blob);
            const ctx = new OffscreenCanvas(img.width, img.height).getContext('2d');
            ctx.drawImage(img, 0, 0);
            const data = ctx.getImageData(0, 0, img.width, img.height).data;
            return [img.width, img.height, data.some((v,i) => v !== data[i%4])];
        }""",
            equation,
        )
        assert info == [384, 216, True], (equation, info)

    params = page.evaluate("fg.S.state.params")
    page.evaluate("fg.saveRecipe('studio_check', false)")
    page.reload()
    ready(page)
    assert page.evaluate("fg.S.state.params") == params
    page.evaluate("fg.loadRecipe('studio_check')")
    page.wait_for_function("fg.S.state.recipe === 'studio_check'")
    assert page.evaluate("fg.S.state.params") == params
    check_workspaces(page)
    check_branches(page)
    assert not errors, errors
    print(
        "Formula Studio: validation, rendering, grid, Julia picker, mutation, link and saved recipe passed."
    )


def check_workspaces(page):
    graph = page.locator('[data-mode="graph"]')
    code = page.locator('[data-mode="code"]')
    text = page.locator(".source textarea")
    code.click()
    page.wait_for_function(
        "document.querySelector('.source textarea').value.includes('max_iter')"
    )
    original = text.input_value()
    initial = page.evaluate("fg.S.state.params.coefficients.a")
    sweep = page.locator(".sweep-row button")
    sweep.nth(1).click()
    assert page.evaluate("fg.S.state.params.coefficients.a") != initial
    page.wait_for_function(
        "s => document.querySelector('.source textarea').value !== s", arg=original
    )
    page.locator('.topbar [title^="Undo ("]').click()
    page.wait_for_function(
        "s => document.querySelector('.source textarea').value === s", arg=original
    )
    assert 'equation = "z^3 + a*c + 0.1*b*zp"' in original
    before = page.evaluate("fg.S.state.params.max_iter")
    await_apply = page.locator(".source-bar .primary")
    text.fill(original + "\nnot_valid = [")
    await_apply.click()
    page.wait_for_selector(".source-mark.bad")
    assert page.evaluate("fg.S.state.params.max_iter") == before
    draft = original.replace(f"max_iter = {before}", "max_iter = 123")
    text.fill(draft)
    graph.click()
    code.click()
    assert text.input_value() == draft
    await_apply.click()
    page.wait_for_function("fg.S.state.params.max_iter === 123 && !fg.S.ui.sourceDirty")
    graph.click()
    page.locator('.topbar [title^="Undo ("]').click()
    assert page.evaluate("fg.S.state.params.max_iter") == before
    page.locator(".topbar .redo-btn").click()
    assert page.evaluate("fg.S.state.params.max_iter") == 123

    for name in ("contrast", "vignette"):
        page.locator(".graph-bar button").click()
        search = page.locator(".graph-chooser input")
        search.fill(name)
        search.press("Enter")
    assert page.evaluate("fg.S.state.post.map(p=>p.op)") == ["contrast", "vignette"]
    page.get_by_text("Fit graph", exact=True).click()
    effects = page.locator('[data-node^="fx:"]')
    effects.first.locator('[data-port="out"]').drag_to(
        page.locator('[data-node="output"] [data-port="in"]')
    )
    page.wait_for_function('fg.S.state.post[0].op === "vignette"')
    code.click()
    page.wait_for_function(
        "document.querySelector('.source textarea').value.includes('vignette')"
    )
    updated = text.input_value()
    assert (
        updated.index("vignette") < updated.index("contrast")
        and "max_iter = 123" in updated
    )
    page.set_viewport_size({"width": 390, "height": 844})
    graph.click()
    page.locator('[data-mode="inspect"]').click()
    page.get_by_label("Inspect block").select_option("generator")
    assert page.locator("#studio-inline-equation").is_visible()
    code.click()
    assert text.is_visible()
    print(
        "Graph and Code: draft, validation, undo/redo, adding blocks, rewiring and mobile passed."
    )


def check_branches(page):
    page.set_viewport_size({"width": 1500, "height": 920})
    page.locator('[data-mode="graph"]').click()
    page.evaluate("fg.loadRecipe('mandelbrot_cosmic')")
    page.locator(".graph-bar button").click()
    search = page.locator(".graph-chooser input")
    search.fill("Blend another look")
    search.press("Enter")
    gallery = page.get_by_label("Search looks")
    gallery.fill("julia_dragon")
    gallery.press("Enter")
    page.wait_for_function("fg.S.state.pipeline.output === 'blend'")
    inspector = page.locator(".inspector")
    inspector.locator('select[title="Mode"]').select_option("difference")
    inspector.locator('select[title="Mask"]').select_option("julia_dragon")
    inspector.locator('[aria-label="Inspect block"]').select_option("pipe:julia_dragon")
    inspector.locator('[title="Add an effect after this block"]').select_option(
        "invert"
    )
    page.wait_for_function("fg.S.state.pipeline.nodes.length === 3")
    state = page.evaluate("fg.S.state.pipeline")
    assert state["nodes"][-1]["mode"] == "difference"
    page.reload()
    ready(page)
    assert page.evaluate("fg.S.state.pipeline") == state
    page.locator('[data-mode="code"]').click()
    page.wait_for_function(
        "document.querySelector('.source textarea').value.includes('pipeline.nodes')"
    )
    text = page.locator(".source textarea")
    text.fill(
        (Path(__file__).resolve().parents[1] / "examples/branches.toml").read_text()
    )
    page.locator(".source-bar .primary").click()
    page.wait_for_function("fg.S.state.pipeline.output === 'exposure'")
    page.wait_for_function("!fg.S.view.busy && !fg.S.ui.sourceDirty")
    assert not page.evaluate("fg.S.view.error")
    page.evaluate("fg.saveRecipe('branch_check', false)")
    page.evaluate("fg.loadRecipe('branch_check')")
    assert page.evaluate("fg.S.state.pipeline.nodes[2].mask") == "echo"
    print("Branches: gallery, inspector, masks, effects, link, Code and save passed.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder, sync_playwright() as pw:
        site = Path(folder)
        bundle(site)
        (site / "runtime").symlink_to(SITE / "runtime", target_is_directory=True)
        with StaticServer(
            ("127.0.0.1", 0), partial(Static, directory=folder)
        ) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            browser = pw.chromium.launch(
                executable_path=os.environ.get("CHROMIUM_PATH")
            )
            try:
                check(browser, f"http://127.0.0.1:{server.server_port}/site/")
            finally:
                browser.close()
                server.shutdown()
