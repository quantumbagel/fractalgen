"""Color-space helpers, tone mapping, and image output."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from . import tone


def hsv_to_rgb(h: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
    if (
        isinstance(h, np.ndarray)
        and h.ndim == 2
        and h.size >= 65536
        and all(
            isinstance(a, np.ndarray)
            and a.dtype == np.float64
            and a.shape == h.shape
            and a.flags.c_contiguous
            for a in (h, s, v)
        )
    ):
        from ._pixels import hsv

        return hsv(h, s, v)
    h = np.mod(h, 1.0)
    s = np.clip(s, 0.0, 1.0)
    v = np.clip(v, 0.0, 1.0)
    i = np.floor(h * 6.0).astype(np.int32)
    f = h * 6.0 - i
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    i6 = i % 6
    r = np.choose(i6, [v, q, p, p, t, v])
    g = np.choose(i6, [t, v, v, q, p, p])
    b = np.choose(i6, [p, p, t, v, v, q])
    return np.stack([r, g, b], axis=-1)


def histogram_bins(v: np.ndarray, bins: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """Exact indices and CDF for a private, selected float64 vector, consumed in place.

    Without anchor replay the same indices used to count the histogram can
    address the final colors. Keep the CDF separate so tone edits stay cheap.
    """
    if not v.size:
        return np.empty(0, dtype=np.uint16), np.empty(0, dtype=np.float64)
    lo, hi = np.percentile(v, (0.5, 99.5))
    if hi <= lo:
        return np.zeros(v.shape, dtype=np.uint16), np.ones(1)
    v -= lo
    v /= hi - lo
    np.clip(v, 0.0, 1.0, out=v)
    v *= bins - 1
    ix = v.astype(np.uint16 if bins <= 65536 else np.intp)
    cdf = np.cumsum(np.bincount(ix, minlength=bins), dtype=np.float64)
    cdf /= cdf[-1]
    return ix, cdf


def histogram_index(
    values: np.ndarray, mask: np.ndarray, bins: int = 4096, key: str = "histogram"
) -> np.ndarray:
    """Histogram-equalize ``values[mask]`` into [0, 1]; unmasked pixels are 0.

    The equalization curve is a tone statistic (see tone.py): off the anchor
    view it comes from the anchor, so panning and zooming don't re-expose.
    """
    out = np.zeros(values.shape, dtype=np.float64)
    if not np.any(mask):
        return out
    v = values[mask]
    if (
        v.dtype == np.float64
        and v.ndim == 1
        and not tone.in_session()
        and 0 < bins <= 65536
    ):
        ix, cdf = histogram_bins(v, bins)
        out[mask] = tone.levels(cdf)[ix]
        return out
    curve = tone.stat(key, lambda: _equalize_curve(v, bins))
    if curve is None:
        out[mask] = tone.levels(np.ones(v.shape))
        return out
    vmin, vmax, cdf = curve
    tone.clipped(float(np.mean((v < vmin) | (v > vmax))))
    scaled = np.clip((v - vmin) / (vmax - vmin), 0.0, 1.0)
    ix = np.clip((scaled * (len(cdf) - 1)).astype(np.int32), 0, len(cdf) - 1)
    out[mask] = tone.levels(cdf[ix])
    return out


def _equalize_curve(v: np.ndarray, bins: int) -> tuple[float, float, np.ndarray] | None:
    vmin, vmax = np.percentile(v, (0.5, 99.5))
    if vmax <= vmin:
        return None
    scaled = np.clip((v - vmin) / (vmax - vmin), 0.0, 1.0)
    ix = np.clip((scaled * (bins - 1)).astype(np.int32), 0, bins - 1)
    cdf = np.cumsum(np.bincount(ix, minlength=bins).astype(np.float64))
    return float(vmin), float(vmax), cdf / cdf[-1]


def log_tone(density: np.ndarray, lo: float = 1.0, hi: float = 99.5, key: str = "log_tone") -> np.ndarray:
    """log1p + percentile stretch for accumulation buffers (range is a tone statistic)."""
    d = np.log1p(np.maximum(density, 0.0))

    def stretch() -> tuple[float, float] | None:
        finite = np.isfinite(d) & (d > 0)
        if not np.any(finite):
            return None
        a, b = np.percentile(d[finite], [lo, hi])
        return (float(a), float(b)) if b > a else (0.0, float(d.max()) + 1e-12)

    ab = tone.stat(key, stretch)
    if ab is None:
        return np.zeros_like(d)
    a, b = ab
    hit = d > 0
    if np.any(hit):
        tone.clipped(float(np.mean((d[hit] < a) | (d[hit] > b))))
    return tone.levels(np.clip((d - a) / (b - a), 0.0, 1.0))


def to_uint8(rgb: np.ndarray) -> np.ndarray:
    """Round to nearest even as before, with a bounded floating-point scratch buffer."""
    if not rgb.ndim or rgb.dtype not in (np.float32, np.float64):
        return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
    if rgb.dtype == np.float64 and rgb.flags.c_contiguous and rgb.size >= 262144:
        from ._pixels import quantize

        return quantize(rgb.reshape(-1)).reshape(rgb.shape)
    out = np.empty(rgb.shape, dtype=np.uint8)
    rows = max(1, (1024 * 1024) // max(1, rgb[0:1].nbytes))
    for y in range(0, len(rgb), rows):
        block = rgb[y : y + rows] * 255.0
        np.rint(block, out=block)
        np.clip(block, 0, 255, out=out[y : y + rows], casting="unsafe")
    return out


def downsample(rgb: np.ndarray, factor: int) -> np.ndarray:
    """Average ``factor`` x ``factor`` blocks (supersampling antialias). RGBA averages
    premultiplied color, so transparent edges don't darken."""
    if factor <= 1:
        return rgb
    h, w, c = rgb.shape
    h2, w2 = h // factor, w // factor
    a = np.asarray(rgb[: h2 * factor, : w2 * factor], dtype=np.float64)
    if c == 4:
        a = np.concatenate([a[..., :3] * a[..., 3:], a[..., 3:]], axis=-1)
    out = a.reshape(h2, factor, w2, factor, c).mean(axis=(1, 3))
    if c == 4:
        alpha = out[..., 3:]
        out[..., :3] = np.where(alpha > 1e-9, out[..., :3] / np.maximum(alpha, 1e-9), 0.0)
    return out


def to_image(rgb: np.ndarray) -> Image.Image:
    """RGB, or RGBA when the array has an alpha channel (a transparent mask background)."""
    return Image.fromarray(to_uint8(rgb), mode="RGBA" if rgb.shape[-1] == 4 else "RGB")


def save_image(
    path: str | Path, rgb: np.ndarray, fmt: str | None = None, jpeg_quality: int = 95,
    meta: dict[str, str] | None = None,
) -> Path:
    """Save float RGB in [0, 1]. ``fmt`` defaults to the file extension.

    ``meta`` (text keys -> text) is embedded in the file: PNG text chunks, or a
    JSON comment in a JPEG. :func:`read_meta` reads it back.
    """
    Image.MAX_IMAGE_PIXELS = None
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fmt = (fmt or dest.suffix.lstrip(".") or "png").lower()
    if fmt in ("jpg", "jpeg") and rgb.shape[-1] == 4:  # no alpha in JPEG: flatten onto black
        rgb = rgb[..., :3] * rgb[..., 3:]
    img = to_image(rgb)
    # Write beside the target and rename, so a killed render never leaves a
    # truncated file that --skip-existing would then accept.
    tmp = dest.with_name(f".{dest.name}.partial")
    try:
        if fmt in ("jpg", "jpeg"):
            extra = {"comment": json.dumps(meta).encode()} if meta else {}
            img.save(tmp, format="JPEG", quality=jpeg_quality, optimize=False, **extra)
        else:
            # optimize=True is RAM-heavy on 8K/16K; keep it for smaller frames only.
            optimize = img.size[0] * img.size[1] < 8_000_000
            info = None
            if meta:
                from PIL.PngImagePlugin import PngInfo

                info = PngInfo()
                for k, v in meta.items():
                    info.add_itxt(k, str(v), zip=True)
            img.save(tmp, format="PNG", optimize=optimize, compress_level=6, pnginfo=info)
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest


def read_meta(path: str | Path) -> dict[str, str]:
    """Text metadata :func:`save_image` embedded (empty when there is none)."""
    with Image.open(path) as im:
        if im.format == "JPEG":
            raw = im.info.get("comment")
            try:
                data = json.loads(raw) if raw else {}
            except ValueError:
                return {}
            return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}
        return {str(k): str(v) for k, v in getattr(im, "text", {}).items()}
