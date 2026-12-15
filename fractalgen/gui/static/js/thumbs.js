// Recipe thumbnails rendered lazily by the server.

import { html, useEffect, useRef, useState } from "../vendor/preact-htm.js";
import { S } from "./store.js";
import { request } from "./util.js";

// The top bar, Look panel and gallery can all show the same thumbnail.
// Share one poll and URL only while mounted; let HTTP revalidate on remount.
const active = new Map();

async function load(entry, path) {
  let delay = 400;
  for (let i = 0; i < 40 && entry.users; i++) {
    try {
      const r = await request(path, { signal: entry.controller.signal });
      if (r.status === 200) {
        const blob = await r.blob();
        if (entry.users) entry.url = URL.createObjectURL(blob);
        return;
      }
      if (r.status !== 202) return;
    } catch (_) {
      return;
    }
    await new Promise((res) => setTimeout(res, delay));
    delay = Math.min(delay * 1.4, 5000);
  }
}

/** A recipe thumbnail that waits for the server to render it (202 = not ready yet). */
export function Thumb({ recipe, orient: o }) {
  const ref = useRef(null);
  const path = `/api/thumb?recipe=${encodeURIComponent(recipe)}&orient=${o}`;
  const catalog = S.catalog; // replaced after a save, including overwrites under the same name
  const [image, setImage] = useState(null);
  const url =
    image?.path === path && image.catalog === catalog ? image.url : null;
  useEffect(() => {
    let entry,
      alive = true;
    const io = new IntersectionObserver(
      (es) => {
        if (!alive || entry || !es.some((e) => e.isIntersecting)) return;
        io.disconnect();
        entry = active.get(path);
        if (!entry || entry.catalog !== catalog) {
          entry = { catalog, users: 1, url: null, controller: new AbortController() };
          active.set(path, entry);
          entry.ready = load(entry, path).then(() => {
            // Don't let a failed request block retries from later mounts.
            if (!entry.url && active.get(path) === entry) active.delete(path);
          });
        } else entry.users++;
        entry.ready.then(() => {
          if (alive && entry.url) setImage({ path, catalog, url: entry.url });
        });
      },
      { rootMargin: "200px" },
    );
    if (ref.current) io.observe(ref.current);
    return () => {
      alive = false;
      io.disconnect();
      if (entry && --entry.users === 0) {
        entry.controller.abort();
        if (active.get(path) === entry) active.delete(path);
        if (entry.url) URL.revokeObjectURL(entry.url);
      }
    };
  }, [path, catalog]);
  return html`<div class=${`thumb ${o}`} ref=${ref}>
    ${url ? html`<img src=${url} alt="" />` : html`<span class="spinner"></span>`}
  </div>`;
}
