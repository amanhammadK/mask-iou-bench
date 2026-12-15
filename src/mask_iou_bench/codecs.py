"""Pure-Python codecs for COCO RLE, JSON grids, polygons, and Netpbm PGM/PBM masks."""

from __future__ import annotations

import json
import math
from array import array
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .mask import Mask, MaskFormatError, MaskShapeError

SUPPORTED_EXTENSIONS = (".pgm", ".pbm", ".json")


# ---------------------------------------------------------------------------
# COCO RLE (uncompressed & compact LEB128 string)
# ---------------------------------------------------------------------------


def encode_coco_rle_string(counts: Sequence[int]) -> str:
    """Encode uncompressed COCO RLE counts into the canonical LEB128 ASCII string."""
    out: list[str] = []
    for i, val in enumerate(counts):
        if val < 0:
            raise MaskFormatError(f"RLE count at index {i} cannot be negative: {val}")
        x = val - counts[i - 2] if i > 2 else val
        more = True
        while more:
            chunk = x & 0x1F
            x >>= 5
            more = (x != -1) if (chunk & 0x10) else (x != 0)
            if more:
                chunk |= 0x20
            out.append(chr(chunk + 48))
    return "".join(out)


def decode_coco_rle_string(encoded: str) -> list[int]:
    """Decode a compact COCO LEB128 RLE string into uncompressed run counts."""
    counts: list[int] = []
    p = 0
    n = len(encoded)
    while p < n:
        x = 0
        k = 0
        more = True
        while more:
            if p >= n:
                raise MaskFormatError("Truncated COCO RLE string")
            c = ord(encoded[p]) - 48
            if c < 0 or c > 63:
                raise MaskFormatError(f"Invalid COCO RLE character {encoded[p]!r} at position {p}")
            x |= (c & 0x1F) << (5 * k)
            more = bool(c & 0x20)
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(counts) > 2:
            x += counts[-2]
        if x < 0:
            raise MaskFormatError(f"Decoded negative RLE run length {x} at run {len(counts)}")
        counts.append(x)
    return counts


def decode_rle_counts(
    height: int,
    width: int,
    counts: Sequence[int] | str,
    *,
    class_id: int = 1,
    order: str = "F",
) -> Mask:
    """Decode binary COCO-style RLE counts into a Mask.

    By default ``order="F"`` uses COCO's column-major (Fortran) pixel order.
    ``order="C"`` is also supported for row-major RLE payloads.
    """
    if height <= 0 or width <= 0:
        raise MaskShapeError(f"RLE size must be positive, got ({height}, {width})")
    if class_id < 0:
        raise MaskFormatError(f"class_id must be non-negative, got {class_id}")
    if order not in ("F", "C"):
        raise MaskFormatError(f"RLE order must be 'F' or 'C', got {order!r}")

    run_list = decode_coco_rle_string(counts) if isinstance(counts, str) else list(counts)
    total = height * width
    if any(not isinstance(r, int) or isinstance(r, bool) or r < 0 for r in run_list):
        raise MaskFormatError("RLE counts must be non-negative integers")
    if sum(run_list) != total:
        raise MaskShapeError(
            f"RLE counts sum to {sum(run_list)}, expected {total} for size ({height}, {width})"
        )

    buf = array("I", [0]) * total
    if order == "C":
        pos = 0
        for idx, run in enumerate(run_list):
            if idx % 2 == 1 and run > 0:
                buf[pos : pos + run] = array("I", [class_id]) * run
            pos += run
    else:
        col_pos = 0
        for idx, run in enumerate(run_list):
            if idx % 2 == 1 and run > 0:
                end = col_pos + run
                for flat_f in range(col_pos, end):
                    col, row = divmod(flat_f, height)
                    buf[row * width + col] = class_id
            col_pos += run

    fmt = "rle-compact" if isinstance(counts, str) else "rle"
    return Mask(height, width, buf, source_format=fmt)


def encode_rle_counts(
    mask: Mask,
    *,
    class_id: int = 1,
    compact: bool = False,
    order: str = "F",
) -> dict[str, Any]:
    """Encode a binary class selection of ``mask`` as a COCO-style RLE dict."""
    if order not in ("F", "C"):
        raise MaskFormatError(f"RLE order must be 'F' or 'C', got {order!r}")

    h, w = mask.height, mask.width
    d = mask.data
    counts: list[int] = []
    current_val = 0
    run = 0

    if order == "C":
        for val in d:
            bit = 1 if val == class_id else 0
            if bit == current_val:
                run += 1
            else:
                counts.append(run)
                current_val = bit
                run = 1
        counts.append(run)
    else:
        for col in range(w):
            for row in range(h):
                bit = 1 if d[row * w + col] == class_id else 0
                if bit == current_val:
                    run += 1
                else:
                    counts.append(run)
                    current_val = bit
                    run = 1
        counts.append(run)

    payload_counts: str | list[int] = encode_coco_rle_string(counts) if compact else counts
    result: dict[str, Any] = {"size": [h, w], "counts": payload_counts}
    if order != "F":
        result["order"] = order
    return result


def encode_multiclass_rle(mask: Mask, *, compact: bool = False) -> dict[str, Any]:
    """Encode a mask to COCO RLE (single-class binary or multi-class object)."""
    fg_classes = [c for c in mask.classes() if c != 0]
    if not fg_classes or fg_classes == [1]:
        return encode_rle_counts(mask, class_id=1, compact=compact)
    return {
        "size": [mask.height, mask.width],
        "classes": {
            str(cls_id): encode_rle_counts(mask, class_id=cls_id, compact=compact)["counts"]
            for cls_id in fg_classes
        },
    }


# ---------------------------------------------------------------------------
# Polygon rasterization (even-odd scanline fill at pixel centers)
# ---------------------------------------------------------------------------


def _normalize_ring(points: Sequence[Any]) -> list[tuple[float, float]]:
    """Normalize either [[x, y], ...] or flat COCO [x0, y0, x1, y1, ...] into vertices."""
    if not isinstance(points, Sequence) or isinstance(points, (str, bytes)):
        raise MaskFormatError("Polygon points must be a sequence")
    if len(points) == 0:
        return []

    first = points[0]
    if isinstance(first, (int, float)) and not isinstance(first, bool):
        if len(points) % 2 != 0:
            raise MaskFormatError(
                f"Flat polygon coordinate list must have even length, got {len(points)}"
            )
        ring: list[tuple[float, float]] = []
        for i in range(0, len(points), 2):
            x, y = points[i], points[i + 1]
            if isinstance(x, bool) or isinstance(y, bool):
                raise MaskFormatError("Polygon coordinates must be numeric")
            ring.append((float(x), float(y)))
        return ring

    ring = []
    for idx, pt in enumerate(points):
        if (
            not isinstance(pt, Sequence)
            or isinstance(pt, (str, bytes))
            or len(pt) != 2
            or isinstance(pt[0], bool)
            or isinstance(pt[1], bool)
        ):
            raise MaskFormatError(f"Invalid polygon vertex at index {idx}: {pt!r}")
        ring.append((float(pt[0]), float(pt[1])))
    return ring


def _rasterize_rings_into(
    buf: array[int],
    height: int,
    width: int,
    rings: Sequence[Sequence[tuple[float, float]]],
    class_id: int,
) -> None:
    """Fill one or more polygon rings using the even-odd rule at pixel centers (x+0.5, y+0.5)."""
    edges: list[tuple[float, float, float, float]] = []
    y_min_f = float(height)
    y_max_f = 0.0

    for ring in rings:
        if len(ring) < 3:
            continue
        n = len(ring)
        for i in range(n):
            x1, y1 = ring[i]
            x2, y2 = ring[(i + 1) % n]
            if y1 == y2:
                continue
            edges.append((x1, y1, x2, y2))
            lo_y = y1 if y1 < y2 else y2
            hi_y = y2 if y2 > y1 else y1
            if lo_y < y_min_f:
                y_min_f = lo_y
            if hi_y > y_max_f:
                y_max_f = hi_y

    if not edges:
        return

    row_start = max(0, int(math.floor(y_min_f)))
    row_end = min(height, int(math.ceil(y_max_f)) + 1)

    for row in range(row_start, row_end):
        py = row + 0.5
        intersections: list[float] = []
        for x1, y1, x2, y2 in edges:
            if (y1 <= py < y2) or (y2 <= py < y1):
                x_cross = x1 + (py - y1) * (x2 - x1) / (y2 - y1)
                intersections.append(x_cross)
        if not intersections:
            continue
        intersections.sort()
        row_offset = row * width
        for i in range(0, len(intersections) - 1, 2):
            x_left = intersections[i]
            x_right = intersections[i + 1]
            # Pixel center is x + 0.5; x + 0.5 >= x_left => x >= ceil(x_left - 0.5)
            col_start = max(0, int(math.ceil(x_left - 0.5)))
            col_end = min(width, int(math.floor(x_right - 0.5)) + 1)
            for col in range(col_start, col_end):
                buf[row_offset + col] = class_id


def rasterize_polygons(
    height: int,
    width: int,
    polygons: Sequence[dict[str, Any] | Sequence[Any]],
    *,
    default_class_id: int = 1,
) -> Mask:
    """Rasterize polygon annotations onto a 2D Mask.

    Each item in ``polygons`` may be:
    - A dict ``{"class_id": int, "points": [[x, y], ...]}`` (or ``"rings"`` / ``"segmentation"``)
    - A single ring ``[[x, y], ...]`` or flat ``[x0, y0, x1, y1, ...]``
    """
    if height <= 0 or width <= 0:
        raise MaskShapeError(f"Polygon canvas size must be positive, got ({height}, {width})")
    buf = array("I", [0]) * (height * width)

    for idx, item in enumerate(polygons):
        if isinstance(item, dict):
            cls_id = int(item.get("class_id", item.get("category_id", default_class_id)))
            if cls_id < 0:
                raise MaskFormatError(f"Negative class_id {cls_id} in polygon {idx}")
            if "rings" in item:
                rings = [_normalize_ring(r) for r in item["rings"]]
            elif "segmentation" in item:
                seg = item["segmentation"]
                if not isinstance(seg, Sequence) or isinstance(seg, (str, bytes)):
                    raise MaskFormatError(f"Invalid segmentation field in polygon {idx}")
                if seg and isinstance(seg[0], (int, float)):
                    rings = [_normalize_ring(seg)]
                else:
                    rings = [_normalize_ring(r) for r in seg]
            elif "points" in item:
                pts = item["points"]
                # Support either a single ring [[x,y], ...] or multi-ring [[[x,y], ...], ...]
                if (
                    isinstance(pts, Sequence)
                    and len(pts) > 0
                    and isinstance(pts[0], Sequence)
                    and not isinstance(pts[0], (str, bytes))
                    and len(pts[0]) > 0
                    and isinstance(pts[0][0], Sequence)
                ):
                    rings = [_normalize_ring(r) for r in pts]
                else:
                    rings = [_normalize_ring(pts)]
            else:
                raise MaskFormatError(
                    f"Polygon entry {idx} must contain 'points', 'rings', or 'segmentation'"
                )
            _rasterize_rings_into(buf, height, width, rings, cls_id)
        else:
            ring = _normalize_ring(item)
            _rasterize_rings_into(buf, height, width, [ring], default_class_id)

    return Mask(height, width, buf, source_format="polygon")


# ---------------------------------------------------------------------------
# Netpbm PGM (P2 ASCII, P5 binary) and PBM (P1 ASCII, P4 binary)
# ---------------------------------------------------------------------------


def _next_netpbm_token(raw: bytes, pos: int) -> tuple[bytes, int]:
    """Read the next whitespace-delimited token from a Netpbm stream, skipping # comments."""
    n = len(raw)
    while pos < n:
        b = raw[pos]
        if b in (9, 10, 11, 12, 13, 32):
            pos += 1
        elif b == 35:  # '#'
            nl = raw.find(b"\n", pos)
            if nl == -1:
                return b"", n
            pos = nl + 1
        else:
            break
    if pos >= n:
        return b"", n
    start = pos
    while pos < n and raw[pos] not in (9, 10, 11, 12, 13, 32, 35):
        pos += 1
    return raw[start:pos], pos


def parse_netpbm_bytes(raw: bytes) -> Mask:
    """Parse a Netpbm PGM (P2/P5) or PBM (P1/P4) byte payload into a Mask."""
    magic_tok, pos = _next_netpbm_token(raw, 0)
    if magic_tok not in (b"P1", b"P2", b"P4", b"P5"):
        raise MaskFormatError(
            f"Unsupported or invalid Netpbm magic header: {magic_tok!r} "
            "(expected P1, P2, P4, or P5)"
        )

    w_tok, pos = _next_netpbm_token(raw, pos)
    h_tok, pos = _next_netpbm_token(raw, pos)
    try:
        width = int(w_tok)
        height = int(h_tok)
    except ValueError as exc:
        raise MaskFormatError("Invalid Netpbm width/height header") from exc
    if width <= 0 or height <= 0:
        raise MaskShapeError(f"Netpbm dimensions must be positive, got ({height}, {width})")

    total = width * height

    if magic_tok == b"P1":
        buf = array("I")
        n = len(raw)
        while pos < n and len(buf) < total:
            b = raw[pos]
            if b in (9, 10, 11, 12, 13, 32):
                pos += 1
            elif b == 35:
                nl = raw.find(b"\n", pos)
                pos = n if nl == -1 else nl + 1
            elif b == 48:  # '0'
                buf.append(0)
                pos += 1
            elif b == 49:  # '1'
                buf.append(1)
                pos += 1
            else:
                raise MaskFormatError(f"Invalid PBM P1 pixel byte {chr(b)!r}")
        if len(buf) != total:
            raise MaskFormatError(f"Truncated PBM P1 data: got {len(buf)} pixels, expected {total}")
        return Mask(height, width, buf, source_format="pbm-p1")

    if magic_tok == b"P4":
        if pos >= len(raw) or raw[pos] not in (9, 10, 11, 12, 13, 32):
            raise MaskFormatError("Missing whitespace delimiter before P4 binary raster")
        pos += 1
        row_bytes = (width + 7) // 8
        expected_bytes = row_bytes * height
        payload = raw[pos:]
        if len(payload) < expected_bytes:
            raise MaskFormatError(
                f"Truncated PBM P4 raster: got {len(payload)} bytes, expected {expected_bytes}"
            )
        buf = array("I")
        for row in range(height):
            row_start = row * row_bytes
            for col in range(width):
                byte_val = payload[row_start + (col >> 3)]
                bit = (byte_val >> (7 - (col & 7))) & 1
                buf.append(bit)
        return Mask(height, width, buf, source_format="pbm-p4")

    # P2 or P5 requires maxval
    max_tok, pos = _next_netpbm_token(raw, pos)
    try:
        maxval = int(max_tok)
    except ValueError as exc:
        raise MaskFormatError("Invalid PGM maxval header") from exc
    if not (1 <= maxval <= 65535):
        raise MaskFormatError(f"PGM maxval must be in [1, 65535], got {maxval}")

    if magic_tok == b"P2":
        buf = array("I")
        while len(buf) < total:
            tok, pos = _next_netpbm_token(raw, pos)
            if not tok:
                raise MaskFormatError(
                    f"Truncated PGM P2 data: got {len(buf)} pixels, expected {total}"
                )
            try:
                val = int(tok)
            except ValueError as exc:
                raise MaskFormatError(f"Invalid PGM P2 pixel token {tok!r}") from exc
            if val < 0 or val > maxval:
                raise MaskFormatError(f"PGM P2 pixel {val} out of range [0, {maxval}]")
            buf.append(val)
        return Mask(height, width, buf, source_format="pgm-p2")

    # P5 binary PGM
    if pos >= len(raw) or raw[pos] not in (9, 10, 11, 12, 13, 32):
        raise MaskFormatError("Missing whitespace delimiter before P5 binary raster")
    pos += 1
    payload = raw[pos:]
    bytes_per_sample = 1 if maxval < 256 else 2
    expected_bytes = total * bytes_per_sample
    if len(payload) < expected_bytes:
        raise MaskFormatError(
            f"Truncated PGM P5 raster: got {len(payload)} bytes, expected {expected_bytes}"
        )
    if bytes_per_sample == 1:
        buf = array("I")
        for val in payload[:expected_bytes]:
            if val > maxval:
                raise MaskFormatError(f"PGM P5 pixel {val} exceeds maxval {maxval}")
            buf.append(val)
    else:
        buf = array("I")
        for i in range(0, expected_bytes, 2):
            val = (payload[i] << 8) | payload[i + 1]
            if val > maxval:
                raise MaskFormatError(f"PGM P5 pixel {val} exceeds maxval {maxval}")
            buf.append(val)
    return Mask(height, width, buf, source_format="pgm-p5")


def encode_pgm_bytes(mask: Mask, *, ascii_mode: bool = False) -> bytes:
    """Encode a Mask to Netpbm PGM bytes (P5 binary or P2 ASCII)."""
    max_pixel = max(mask.data) if mask.data else 0
    maxval = max(1, min(65535, max_pixel))
    if max_pixel > 65535:
        raise MaskFormatError(f"PGM supports class IDs up to 65535, got {max_pixel}")

    if ascii_mode:
        lines = [f"P2\n{mask.width} {mask.height}\n{maxval}"]
        w = mask.width
        d = mask.data
        for row in range(mask.height):
            row_vals = " ".join(str(d[row * w + col]) for col in range(w))
            lines.append(row_vals)
        return ("\n".join(lines) + "\n").encode("ascii")

    header = f"P5\n{mask.width} {mask.height}\n{maxval}\n".encode("ascii")
    if maxval < 256:
        body = array("B", mask.data).tobytes()
    else:
        body_arr = bytearray()
        for val in mask.data:
            body_arr.append((val >> 8) & 0xFF)
            body_arr.append(val & 0xFF)
        body = bytes(body_arr)
    return header + body


def encode_pbm_bytes(mask: Mask, *, ascii_mode: bool = False) -> bytes:
    """Encode a binary (non-zero -> 1) Mask to Netpbm PBM bytes (P4 binary or P1 ASCII)."""
    if ascii_mode:
        lines = [f"P1\n{mask.width} {mask.height}"]
        w = mask.width
        d = mask.data
        for row in range(mask.height):
            row_vals = " ".join("1" if d[row * w + col] != 0 else "0" for col in range(w))
            lines.append(row_vals)
        return ("\n".join(lines) + "\n").encode("ascii")

    header = f"P4\n{mask.width} {mask.height}\n".encode("ascii")
    row_bytes = (mask.width + 7) // 8
    out = bytearray(row_bytes * mask.height)
    w = mask.width
    d = mask.data
    for row in range(mask.height):
        row_offset = row * row_bytes
        for col in range(w):
            if d[row * w + col] != 0:
                out[row_offset + (col >> 3)] |= 1 << (7 - (col & 7))
    return header + bytes(out)


# ---------------------------------------------------------------------------
# JSON dispatcher (grid, COCO RLE, multi-class RLE, polygons)
# ---------------------------------------------------------------------------


def _is_plain_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _extract_size(obj: dict[str, Any]) -> tuple[int, int]:
    if "size" in obj:
        size = obj["size"]
        if (
            isinstance(size, Sequence)
            and not isinstance(size, (str, bytes))
            and len(size) == 2
            and _is_plain_int(size[0])
            and _is_plain_int(size[1])
        ):
            return int(size[0]), int(size[1])
        raise MaskFormatError(f"Invalid 'size' field: {size!r}; expected [height, width]")
    if "height" in obj and "width" in obj:
        h, w = obj["height"], obj["width"]
        if _is_plain_int(h) and _is_plain_int(w):
            return int(h), int(w)
        raise MaskFormatError("Fields 'height' and 'width' must be integers")
    raise MaskFormatError(
        "Mask JSON object must define 'size': [height, width] or 'height'/'width'"
    )


def parse_json_payload(payload: Any, *, fmt: str = "auto") -> Mask:
    """Parse a decoded JSON object into a Mask.

    Supported JSON representations:
    - 2D list of integer labels: ``[[0, 1], [1, 0]]``
    - Grid wrapper object: ``{"grid": [[...]]}`` or ``{"mask": [[...]]}``
    - COCO RLE object: ``{"size": [H, W], "counts": [...] | "..."}``
    - Multi-class RLE object: ``{"size": [H, W], "classes": {"1": counts, "2": counts}}``
    - Polygon object: ``{"height": H, "width": W, "polygons": [...]}`` (or ``"size"``,
      ``"annotations"``, ``"segmentation"``)
    """
    if fmt == "grid" or isinstance(payload, list):
        if isinstance(payload, dict):
            grid = payload.get("grid", payload.get("mask"))
            if grid is None:
                raise MaskFormatError("Expected 'grid' or 'mask' key for grid JSON payload")
            return Mask.from_grid(grid, source_format="grid")
        return Mask.from_grid(payload, source_format="grid")

    if not isinstance(payload, dict):
        raise MaskFormatError(f"Unsupported JSON mask root type: {type(payload).__name__}")

    if fmt in ("auto", "grid") and ("grid" in payload or "mask" in payload):
        grid = payload["grid"] if "grid" in payload else payload["mask"]
        return Mask.from_grid(grid, source_format="grid")

    if fmt in ("auto", "rle", "rle-compact") and "counts" in payload:
        h, w = _extract_size(payload)
        class_id = int(payload.get("class_id", 1))
        order = str(payload.get("order", "F"))
        return decode_rle_counts(h, w, payload["counts"], class_id=class_id, order=order)

    if fmt in ("auto", "rle", "rle-compact") and "classes" in payload:
        h, w = _extract_size(payload)
        classes_obj = payload["classes"]
        if not isinstance(classes_obj, dict):
            raise MaskFormatError("Multi-class RLE 'classes' field must be an object")
        order = str(payload.get("order", "F"))
        merged = Mask.zeros(h, w, source_format="rle-multiclass")
        for cls_key, cls_rle in classes_obj.items():
            try:
                cls_id = int(cls_key)
            except ValueError as exc:
                raise MaskFormatError(f"Non-integer class key in RLE: {cls_key!r}") from exc
            counts = cls_rle["counts"] if isinstance(cls_rle, dict) else cls_rle
            layer = decode_rle_counts(h, w, counts, class_id=cls_id, order=order)
            for i, val in enumerate(layer.data):
                if val != 0:
                    merged.data[i] = val
        return merged

    if fmt in ("auto", "polygon") and any(
        k in payload for k in ("polygons", "annotations", "segmentation")
    ):
        h, w = _extract_size(payload)
        default_cls = int(payload.get("class_id", 1))
        if "polygons" in payload:
            polys = payload["polygons"]
        elif "annotations" in payload:
            polys = payload["annotations"]
        else:
            seg = payload["segmentation"]
            if (
                isinstance(seg, Sequence)
                and not isinstance(seg, (str, bytes))
                and seg
                and isinstance(seg[0], (int, float))
            ):
                polys = [seg]
            else:
                polys = seg
        if not isinstance(polys, Sequence) or isinstance(polys, (str, bytes)):
            raise MaskFormatError("Polygon collection must be a list")
        return rasterize_polygons(h, w, polys, default_class_id=default_cls)

    raise MaskFormatError(
        "Unrecognized JSON mask structure; expected 2D grid, COCO RLE ('size' + 'counts'), "
        "multi-class RLE ('size' + 'classes'), or polygon object ('polygons' / 'segmentation')"
    )


# ---------------------------------------------------------------------------
# High-level file I/O
# ---------------------------------------------------------------------------


def load_mask(path: str | Path, *, fmt: str = "auto") -> Mask:
    """Load a segmentation mask from disk (PGM, PBM, JSON grid, COCO RLE, or polygon JSON)."""
    file_path = Path(path)
    if not file_path.is_file():
        raise MaskFormatError(f"Mask file not found: {file_path}")

    raw = file_path.read_bytes()
    if not raw:
        raise MaskFormatError(f"Mask file is empty: {file_path}")

    suffix = file_path.suffix.lower()
    if fmt in ("pgm", "pbm", "netpbm") or (
        fmt == "auto" and (suffix in (".pgm", ".pbm") or raw[:2] in (b"P1", b"P2", b"P4", b"P5"))
    ):
        return parse_netpbm_bytes(raw)

    try:
        decoded = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MaskFormatError(f"Failed to parse {file_path} as JSON mask: {exc}") from exc

    return parse_json_payload(decoded, fmt=fmt)


def save_mask(mask: Mask, path: str | Path, *, fmt: str = "auto") -> str:
    """Save a Mask to disk in the requested format and return the format name used."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    target_fmt = fmt
    if target_fmt == "auto":
        suffix = out_path.suffix.lower()
        if suffix == ".pgm":
            target_fmt = "pgm"
        elif suffix == ".pbm":
            target_fmt = "pbm"
        else:
            target_fmt = "grid"

    if target_fmt == "pgm":
        out_path.write_bytes(encode_pgm_bytes(mask, ascii_mode=False))
    elif target_fmt == "pgm-ascii":
        out_path.write_bytes(encode_pgm_bytes(mask, ascii_mode=True))
    elif target_fmt == "pbm":
        out_path.write_bytes(encode_pbm_bytes(mask, ascii_mode=False))
    elif target_fmt == "pbm-ascii":
        out_path.write_bytes(encode_pbm_bytes(mask, ascii_mode=True))
    elif target_fmt == "grid":
        out_path.write_text(json.dumps(mask.to_grid()), encoding="utf-8")
    elif target_fmt == "rle":
        payload = encode_multiclass_rle(mask, compact=False)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    elif target_fmt == "rle-compact":
        payload = encode_multiclass_rle(mask, compact=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    else:
        raise MaskFormatError(
            f"Unsupported output format {target_fmt!r}; expected one of "
            "grid, rle, rle-compact, pgm, pgm-ascii, pbm, pbm-ascii"
        )
    return target_fmt
