"""Core segmentation mask data structure and summary utilities."""

from __future__ import annotations

from array import array
from collections.abc import Iterable, Sequence
from dataclasses import dataclass


class MaskError(Exception):
    """Base error for mask loading, encoding, and evaluation."""


class MaskFormatError(MaskError):
    """Raised when a mask payload or file violates its expected format."""


class MaskShapeError(MaskError):
    """Raised when masks have incompatible or invalid dimensions."""


@dataclass(frozen=True)
class BoundingBox:
    """Tight pixel bounding box [x_min, y_min, x_max, y_max] (inclusive)."""

    x_min: int
    y_min: int
    x_max: int
    y_max: int

    @property
    def width(self) -> int:
        return self.x_max - self.x_min + 1

    @property
    def height(self) -> int:
        return self.y_max - self.y_min + 1

    @property
    def area(self) -> int:
        return self.width * self.height

    def to_dict(self) -> dict[str, int]:
        return {
            "x_min": self.x_min,
            "y_min": self.y_min,
            "x_max": self.x_max,
            "y_max": self.y_max,
            "width": self.width,
            "height": self.height,
        }


@dataclass(frozen=True)
class ClassSummary:
    """Summary statistics for a single class inside a mask."""

    class_id: int
    pixel_count: int
    fraction: float
    bbox: BoundingBox
    boundary_pixels: int

    def to_dict(self) -> dict[str, object]:
        return {
            "class_id": self.class_id,
            "pixel_count": self.pixel_count,
            "fraction": round(self.fraction, 6),
            "bbox": self.bbox.to_dict(),
            "boundary_pixels": self.boundary_pixels,
        }


@dataclass(frozen=True)
class MaskSummary:
    """Inspection summary for a mask file or in-memory mask."""

    source: str
    detected_format: str
    height: int
    width: int
    total_pixels: int
    classes: tuple[ClassSummary, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "source": self.source,
            "format": self.detected_format,
            "height": self.height,
            "width": self.width,
            "total_pixels": self.total_pixels,
            "num_classes": len(self.classes),
            "classes": [c.to_dict() for c in self.classes],
        }


class Mask:
    """Compact row-major 2D integer label mask backed by ``array('I')``."""

    __slots__ = ("height", "width", "data", "source_format")

    def __init__(
        self,
        height: int,
        width: int,
        data: array[int] | Sequence[int] | Iterable[int],
        *,
        source_format: str = "memory",
    ) -> None:
        if height <= 0 or width <= 0:
            raise MaskShapeError(f"Mask dimensions must be positive, got ({height}, {width})")
        if isinstance(data, array) and data.typecode == "I":
            buf = data
        else:
            try:
                buf = array("I", data)
            except (TypeError, ValueError, OverflowError) as exc:
                raise MaskFormatError(
                    f"Mask pixels must be non-negative 32-bit integers: {exc}"
                ) from exc
        expected = height * width
        if len(buf) != expected:
            raise MaskShapeError(
                f"Expected {expected} pixels for shape ({height}, {width}), got {len(buf)}"
            )
        self.height = height
        self.width = width
        self.data = buf
        self.source_format = source_format

    @classmethod
    def zeros(cls, height: int, width: int, *, source_format: str = "memory") -> Mask:
        if height <= 0 or width <= 0:
            raise MaskShapeError(f"Mask dimensions must be positive, got ({height}, {width})")
        return cls(height, width, array("I", [0]) * (height * width), source_format=source_format)

    @classmethod
    def from_grid(cls, grid: Sequence[Sequence[int]], *, source_format: str = "grid") -> Mask:
        if not isinstance(grid, Sequence) or isinstance(grid, (str, bytes)) or len(grid) == 0:
            raise MaskFormatError("2D grid mask must be a non-empty list of rows")
        first_row = grid[0]
        if (
            not isinstance(first_row, Sequence)
            or isinstance(first_row, (str, bytes))
            or len(first_row) == 0
        ):
            raise MaskFormatError("2D grid rows must be non-empty sequences of integers")
        width = len(first_row)
        height = len(grid)
        flat = array("I")
        for row_idx, row in enumerate(grid):
            if not isinstance(row, Sequence) or isinstance(row, (str, bytes)):
                raise MaskFormatError(f"Row {row_idx} is not a sequence")
            if len(row) != width:
                raise MaskShapeError(
                    f"Ragged 2D grid: row {row_idx} has length {len(row)}, expected {width}"
                )
            for col_idx, val in enumerate(row):
                if isinstance(val, bool):
                    flat.append(1 if val else 0)
                elif isinstance(val, int) and val >= 0:
                    flat.append(val)
                else:
                    raise MaskFormatError(
                        f"Invalid pixel value {val!r} at ({row_idx}, {col_idx}); "
                        "expected non-negative integer"
                    )
        return cls(height, width, flat, source_format=source_format)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.height, self.width)

    @property
    def total_pixels(self) -> int:
        return self.height * self.width

    def get(self, y: int, x: int) -> int:
        return self.data[y * self.width + x]

    def set(self, y: int, x: int, value: int) -> None:
        self.data[y * self.width + x] = value

    def to_grid(self) -> list[list[int]]:
        w = self.width
        d = self.data
        return [list(d[row * w : (row + 1) * w]) for row in range(self.height)]

    def pixel_counts(self) -> dict[int, int]:
        counts: dict[int, int] = {}
        for val in self.data:
            counts[val] = counts.get(val, 0) + 1
        return dict(sorted(counts.items()))

    def classes(self) -> list[int]:
        return sorted(set(self.data))

    def bounding_boxes(self) -> dict[int, BoundingBox]:
        bounds: dict[int, list[int]] = {}
        w = self.width
        d = self.data
        for y in range(self.height):
            row_offset = y * w
            for x in range(w):
                cls_id = d[row_offset + x]
                box = bounds.get(cls_id)
                if box is None:
                    bounds[cls_id] = [x, y, x, y]
                else:
                    if x < box[0]:
                        box[0] = x
                    if x > box[2]:
                        box[2] = x
                    if y > box[3]:
                        box[3] = y
        return {
            cls_id: BoundingBox(box[0], box[1], box[2], box[3])
            for cls_id, box in sorted(bounds.items())
        }

    def binary_for_class(self, class_id: int) -> bytearray:
        return bytearray(1 if val == class_id else 0 for val in self.data)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Mask):
            return NotImplemented
        return self.height == other.height and self.width == other.width and self.data == other.data

    def __repr__(self) -> str:
        return (
            f"Mask(height={self.height}, width={self.width}, "
            f"classes={self.classes()}, source_format={self.source_format!r})"
        )
