// Static entry point. The desktop page loads main.js directly instead.
import { b64UrlDecode, setTransport } from "./static/js/util.js";
import { FEATURED } from "./static/js/featured.js";
import gallery from "./gallery.js";

const root = document.getElementById("app");
root.innerHTML = `<section class="launch">
  <header><b>fractalgen</b><span role="status"></span></header>
  <img class="launch-art" alt="" fetchpriority="high">
  <footer><div class="launch-name"></div><div class="launch-strip" role="group" aria-label="Choose a starting look"></div></footer>
</section>`;
const label = root.querySelector("[role=status]");
const strip = root.querySelector(".launch-strip");
const orientation = matchMedia("(orientation: portrait)").matches
  ? "port"
  : "land";
function choose(name) {
  root.dataset.recipe = name;
  root.querySelector(".launch-art").src =
    name === FEATURED[0]
      ? orientation === "port"
        ? "./spiral-phone.jpg"
        : "./spiral.jpg"
      : gallery[name][orientation];
  root.querySelector(".launch-name").textContent = name.replaceAll("_", " ");
  for (const button of strip.children)
    button.setAttribute("aria-pressed", button.value === name);
}
// A shared edit takes precedence over the starter gallery. The editor restores its full settings.
let initial = FEATURED[0];
if (location.hash.length > 1) {
  try {
    const { recipe } = b64UrlDecode(location.hash.slice(1));
    if (gallery[recipe]?.[orientation]) initial = recipe;
  } catch (_) {
    /* boot reports invalid links */
  }
} else {
  for (const name of FEATURED) {
    if (!gallery[name]?.[orientation]) continue;
    const button = document.createElement("button");
    const image = new Image();
    image.alt = name.replaceAll("_", " ");
    image.src = gallery[name][orientation];
    button.value = name;
    button.onclick = () => choose(name);
    button.append(image);
    strip.append(button);
  }
}
choose(initial);
const queue = [];
const jobs = new Map();
let custom = new Set();
let active,
  worker,
  failed,
  nextJob = 0;
const json = (value, status = 200) =>
  new Response(JSON.stringify(value), {
    status,
    headers: { "Content-Type": "application/json" },
  });
const stale = () => new Response(null, { status: 204 });

function pump() {
  if (active || failed) return;
  while (queue.length) {
    // Thumbnails only get spare time. Closing the gallery discards its queue.
    const index = queue.findIndex((q) => q.path !== "/api/thumb");
    const [next] = queue.splice(Math.max(index, 0), 1);
    if (next.signal?.aborted) {
      next.resolve(stale());
      continue;
    }
    active = next;
    if (next.job) next.job.stage = "rendering";
    const { path, payload, upload } = next;
    worker.postMessage(
      { path, payload, upload },
      upload ? [upload.buffer] : [],
    );
    break;
  }
}

function finish({ result, image, error }) {
  const { path, resolve, job, superseded } = active;
  if (path === "/api/catalog" && result)
    custom = new Set(result.recipes.filter((r) => r.custom).map((r) => r.name));
  active = null;
  if (job) {
    job.seconds = (performance.now() - job.start) / 1000;
    if (error) Object.assign(job, { status: "error", error });
    else
      Object.assign(job, {
        status: "done",
        path: result.path,
        compute: result["X-Compute"],
        progress: 1,
        url: URL.createObjectURL(new Blob([image], { type: result.mime })),
      });
  } else if (superseded || result?.stale) resolve(stale());
  else if (error)
    resolve(json({ error: error.trim().split("\n").pop(), trace: error }, 400));
  else if (image)
    resolve(
      new Response(image, {
        headers: { "Content-Type": "image/png", ...result },
      }),
    );
  else resolve(json(result));
  pump();
}

async function localRequest(pathAndQuery, options = {}) {
  const url = new URL(pathAndQuery, location.href);
  const path = url.pathname;
  if (path.startsWith("/api/export/")) {
    const job = jobs.get(path.split("/").pop());
    if (!job) return json({ status: "error", error: "Export expired" });
    if (job.status === "running")
      job.seconds = (performance.now() - job.start) / 1000;
    return json(job);
  }
  if (failed) return json({ error: failed }, 500);
  if (path === "/api/progress")
    return json({
      progress: active?.progress ?? null,
      waiting: active?.path !== "/api/render",
    });
  const upload =
    path === "/api/upload"
      ? new Uint8Array(await options.body.arrayBuffer())
      : null;
  const payload = upload
    ? { name: options.body.name }
    : options.body
      ? JSON.parse(options.body)
      : Object.fromEntries(url.searchParams);
  if (path === "/api/thumb" && !custom.has(payload.recipe)) {
    const src = gallery[payload.recipe]?.[payload.orient];
    if (src)
      return fetch(new URL(src, import.meta.url), { signal: options.signal });
  }
  if (path === "/api/export") {
    const id = String(++nextJob);
    const job = {
      status: "running",
      start: performance.now(),
      progress: 0,
      stage: "queued",
      download: true,
    };
    jobs.set(id, job);
    for (const [key, old] of jobs) {
      if (jobs.size <= 4) break;
      if (old.status === "running") continue;
      if (old.url) URL.revokeObjectURL(old.url);
      jobs.delete(key);
    }
    queue.push({ path, payload, job });
    pump();
    return json({ job: id });
  }
  if (path === "/api/render") {
    const older = (q) =>
      q?.path === path &&
      q.payload.client === payload.client &&
      q.payload.seq < payload.seq;
    if (older(active)) active.superseded = true;
    for (let i = queue.length - 1; i >= 0; --i) {
      if (older(queue[i])) queue.splice(i, 1)[0].resolve(stale());
    }
  }
  return new Promise((resolve) => {
    queue.push({ path, payload, upload, resolve, signal: options.signal });
    pump();
  });
}

function fail(reason) {
  failed = reason || "Cannot load the browser renderer.";
  worker?.terminate();
  if (active) finish({ error: failed });
  while (queue.length) {
    active = queue.shift();
    finish({ error: failed });
  }
  root.innerHTML =
    '<div class="splash"><div class="brand big">fractalgen</div><p role="alert"></p><button class="btn">Reload</button></div>';
  root.querySelector("p").textContent = failed;
  root.querySelector("button").onclick = () => location.reload();
}

try {
  label.textContent = "Starting the renderer on this device…";
  worker = new Worker(new URL("./worker.js", import.meta.url));
  worker.onerror = (event) => fail(event.message);
  worker.onmessage = ({ data }) => {
    if (data.fatal) fail(data.fatal);
    else if (data.status) label.textContent = data.status;
    else if (data.ready) {
      setTransport(localRequest);
      import("./static/js/main.js").catch((e) => fail(e.message));
    } else if (data.progress != null) {
      if (active) active.progress = data.progress;
      if (active?.job)
        Object.assign(active.job, {
          progress: data.progress,
          stage: data.stage,
        });
    } else finish(data);
  };
} catch (e) {
  fail(e.message);
}
