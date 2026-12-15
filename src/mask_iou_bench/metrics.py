"""Segmentation evaluation metrics: confusion matrix, IoU, Dice, precision/recall, Boundary F1."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from .codecs import SUPPORTED_EXTENSIONS, load_mask
from .mask import ClassSummary, Mask, MaskError, MaskFormatError, MaskShapeError, MaskSummary

RANKABLE_METRICS = ("macro_iou", "macro_dice", "macro_boundary_f1", "pixel_accuracy")


@dataclass(frozen=True)
class BoundaryStats:
    """Raw matched boundary pixel counts for exact single-sample and dataset aggregation."""

    gt_boundary_pixels: int
    pred_boundary_pixels: int
    gt_matched: int
    pred_matched: int

    @property
    def precision(self) -> float:
        if self.pred_boundary_pixels == 0:
            return 1.0 if self.gt_boundary_pixels == 0 else 0.0
        return self.pred_matched / self.pred_boundary_pixels

    @property
    def recall(self) -> float:
        if self.gt_boundary_pixels == 0:
            return 1.0 if self.pred_boundary_pixels == 0 else 0.0
        return self.gt_matched / self.gt_boundary_pixels

    @property
    def f1(self) -> float:
        if self.gt_boundary_pixels == 0 and self.pred_boundary_pixels == 0:
            return 1.0
        p = self.precision
        r = self.recall
        if p + r == 0.0:
            return 0.0
        return 2.0 * p * r / (p + r)

    def add(self, other: BoundaryStats) -> BoundaryStats:
        return BoundaryStats(
            gt_boundary_pixels=self.gt_boundary_pixels + other.gt_boundary_pixels,
            pred_boundary_pixels=self.pred_boundary_pixels + other.pred_boundary_pixels,
            gt_matched=self.gt_matched + other.gt_matched,
            pred_matched=self.pred_matched + other.pred_matched,
        )


class ConfusionMatrix:
    """Sparse multi-class pixel confusion matrix keyed by (gt_class, pred_class)."""

    def __init__(self) -> None:
        self._counts: dict[tuple[int, int], int] = {}
        self._row_totals: dict[int, int] = {}
        self._col_totals: dict[int, int] = {}
        self._total: int = 0

    def update(
        self,
        gt: Mask,
        pred: Mask,
        *,
        ignore_classes: set[int] | None = None,
    ) -> None:
        if gt.shape != pred.shape:
            raise MaskShapeError(
                f"Shape mismatch: ground truth is {gt.shape}, prediction is {pred.shape}"
            )
        counts = self._counts
        row_totals = self._row_totals
        col_totals = self._col_totals
        ignore = ignore_classes or set()
        added = 0

        if not ignore:
            for g, p in zip(gt.data, pred.data, strict=True):
                key = (g, p)
                counts[key] = counts.get(key, 0) + 1
                row_totals[g] = row_totals.get(g, 0) + 1
                col_totals[p] = col_totals.get(p, 0) + 1
            added = gt.total_pixels
        else:
            for g, p in zip(gt.data, pred.data, strict=True):
                if g in ignore:
                    continue
                key = (g, p)
                counts[key] = counts.get(key, 0) + 1
                row_totals[g] = row_totals.get(g, 0) + 1
                col_totals[p] = col_totals.get(p, 0) + 1
                added += 1

        self._total += added

    def merge(self, other: ConfusionMatrix) -> None:
        for key, val in other._counts.items():
            self._counts[key] = self._counts.get(key, 0) + val
        for cls_id, val in other._row_totals.items():
            self._row_totals[cls_id] = self._row_totals.get(cls_id, 0) + val
        for cls_id, val in other._col_totals.items():
            self._col_totals[cls_id] = self._col_totals.get(cls_id, 0) + val
        self._total += other._total

    @property
    def total_pixels(self) -> int:
        return self._total

    def classes(self) -> list[int]:
        return sorted(set(self._row_totals) | set(self._col_totals))

    def cell(self, gt_class: int, pred_class: int) -> int:
        return self._counts.get((gt_class, pred_class), 0)

    def support(self, class_id: int) -> int:
        return self._row_totals.get(class_id, 0)

    def predicted(self, class_id: int) -> int:
        return self._col_totals.get(class_id, 0)

    def tp(self, class_id: int) -> int:
        return self._counts.get((class_id, class_id), 0)

    def fn(self, class_id: int) -> int:
        return self.support(class_id) - self.tp(class_id)

    def fp(self, class_id: int) -> int:
        return self.predicted(class_id) - self.tp(class_id)

    def tn(self, class_id: int) -> int:
        return self._total - self.tp(class_id) - self.fp(class_id) - self.fn(class_id)

    def correct_pixels(self) -> int:
        return sum(self.tp(c) for c in self._row_totals)

    def pixel_accuracy(self) -> float:
        if self._total == 0:
            return 0.0
        return self.correct_pixels() / self._total

    def to_dense(self, classes: Sequence[int] | None = None) -> tuple[list[int], list[list[int]]]:
        cls_list = list(classes) if classes is not None else self.classes()
        matrix = [[self.cell(g, p) for p in cls_list] for g in cls_list]
        return cls_list, matrix

    def to_dict(self, classes: Sequence[int] | None = None) -> dict[str, object]:
        cls_list, matrix = self.to_dense(classes)
        return {
            "classes": cls_list,
            "matrix": matrix,
            "total_pixels": self._total,
        }


def _disk_offsets(tolerance: int) -> list[tuple[int, int]]:
    if tolerance < 0:
        raise MaskError(f"Boundary tolerance must be non-negative, got {tolerance}")
    r2 = tolerance * tolerance
    return [
        (dy, dx)
        for dy in range(-tolerance, tolerance + 1)
        for dx in range(-tolerance, tolerance + 1)
        if dy * dy + dx * dx <= r2
    ]


def extract_boundary(
    mask: Mask,
    class_id: int,
    *,
    connectivity: int = 4,
) -> tuple[list[tuple[int, int]], bytearray]:
    """Extract internal morphological contour pixels for ``class_id``.

    Uses zero-padded erosion semantics: a pixel equal to ``class_id`` belongs to
    the boundary if it lies on the image border or has at least one neighbor
    (4-connected or 8-connected) with a different class label.
    """
    if connectivity not in (4, 8):
        raise MaskError(f"Boundary connectivity must be 4 or 8, got {connectivity}")

    h = mask.height
    w = mask.width
    d = mask.data
    grid = bytearray(h * w)
    coords: list[tuple[int, int]] = []

    if connectivity == 4:
        for y in range(h):
            row_off = y * w
            is_y_border = y == 0 or y == h - 1
            for x in range(w):
                idx = row_off + x
                if d[idx] != class_id:
                    continue
                if (
                    is_y_border
                    or x == 0
                    or x == w - 1
                    or d[idx - w] != class_id
                    or d[idx + w] != class_id
                    or d[idx - 1] != class_id
                    or d[idx + 1] != class_id
                ):
                    grid[idx] = 1
                    coords.append((y, x))
    else:
        for y in range(h):
            row_off = y * w
            is_y_border = y == 0 or y == h - 1
            for x in range(w):
                idx = row_off + x
                if d[idx] != class_id:
                    continue
                if (
                    is_y_border
                    or x == 0
                    or x == w - 1
                    or d[idx - w - 1] != class_id
                    or d[idx - w] != class_id
                    or d[idx - w + 1] != class_id
                    or d[idx - 1] != class_id
                    or d[idx + 1] != class_id
                    or d[idx + w - 1] != class_id
                    or d[idx + w] != class_id
                    or d[idx + w + 1] != class_id
                ):
                    grid[idx] = 1
                    coords.append((y, x))

    return coords, grid


def compute_boundary_stats(
    gt: Mask,
    pred: Mask,
    class_id: int,
    *,
    tolerance: int = 1,
    connectivity: int = 4,
    ignore_classes: set[int] | None = None,
) -> BoundaryStats:
    """Compute matched boundary pixel counts within Euclidean radius ``tolerance``."""
    if gt.shape != pred.shape:
        raise MaskShapeError(
            f"Shape mismatch: ground truth is {gt.shape}, prediction is {pred.shape}"
        )
    offsets = _disk_offsets(tolerance)
    h, w = gt.height, gt.width

    gt_coords, gt_grid = extract_boundary(gt, class_id, connectivity=connectivity)
    pred_coords, pred_grid = extract_boundary(pred, class_id, connectivity=connectivity)

    if ignore_classes:
        gt_data = gt.data
        filtered_gt: list[tuple[int, int]] = []
        for y, x in gt_coords:
            if gt_data[y * w + x] in ignore_classes:
                gt_grid[y * w + x] = 0
            else:
                filtered_gt.append((y, x))
        gt_coords = filtered_gt

        filtered_pred: list[tuple[int, int]] = []
        for y, x in pred_coords:
            if gt_data[y * w + x] in ignore_classes:
                pred_grid[y * w + x] = 0
            else:
                filtered_pred.append((y, x))
        pred_coords = filtered_pred

    if not gt_coords or not pred_coords:
        return BoundaryStats(
            gt_boundary_pixels=len(gt_coords),
            pred_boundary_pixels=len(pred_coords),
            gt_matched=0,
            pred_matched=0,
        )

    pred_matched = 0
    for y, x in pred_coords:
        for dy, dx in offsets:
            ny = y + dy
            nx = x + dx
            if 0 <= ny < h and 0 <= nx < w and gt_grid[ny * w + nx]:
                pred_matched += 1
                break

    gt_matched = 0
    for y, x in gt_coords:
        for dy, dx in offsets:
            ny = y + dy
            nx = x + dx
            if 0 <= ny < h and 0 <= nx < w and pred_grid[ny * w + nx]:
                gt_matched += 1
                break

    return BoundaryStats(
        gt_boundary_pixels=len(gt_coords),
        pred_boundary_pixels=len(pred_coords),
        gt_matched=gt_matched,
        pred_matched=pred_matched,
    )


def boundary_f1(
    gt: Mask,
    pred: Mask,
    class_id: int,
    *,
    tolerance: int = 1,
    connectivity: int = 4,
    ignore_classes: set[int] | None = None,
) -> tuple[float, float, float]:
    """Return (boundary_precision, boundary_recall, boundary_f1) for ``class_id``."""
    stats = compute_boundary_stats(
        gt,
        pred,
        class_id,
        tolerance=tolerance,
        connectivity=connectivity,
        ignore_classes=ignore_classes,
    )
    return (stats.precision, stats.recall, stats.f1)


@dataclass(frozen=True)
class ClassMetrics:
    """Exact per-class segmentation metrics."""

    class_id: int
    class_name: str
    support: int
    predicted: int
    tp: int
    fp: int
    fn: int
    iou: float
    dice: float
    precision: float
    recall: float
    boundary_precision: float
    boundary_recall: float
    boundary_f1: float

    def to_dict(self) -> dict[str, object]:
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "support": self.support,
            "predicted": self.predicted,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "iou": round(self.iou, 6),
            "dice": round(self.dice, 6),
            "precision": round(self.precision, 6),
            "recall": round(self.recall, 6),
            "boundary_precision": round(self.boundary_precision, 6),
            "boundary_recall": round(self.boundary_recall, 6),
            "boundary_f1": round(self.boundary_f1, 6),
        }


def _build_class_metrics(
    cm: ConfusionMatrix,
    boundary_by_class: Mapping[int, BoundaryStats],
    classes: Sequence[int],
    class_names: Mapping[int, str] | None = None,
) -> dict[int, ClassMetrics]:
    names = class_names or {}
    out: dict[int, ClassMetrics] = {}
    for cls_id in classes:
        tp = cm.tp(cls_id)
        fp = cm.fp(cls_id)
        fn = cm.fn(cls_id)
        support = cm.support(cls_id)
        predicted = cm.predicted(cls_id)
        union = tp + fp + fn

        iou = (tp / union) if union > 0 else 1.0
        dice_denom = 2 * tp + fp + fn
        dice = (2.0 * tp / dice_denom) if dice_denom > 0 else 1.0
        precision = (tp / predicted) if predicted > 0 else (1.0 if support == 0 else 0.0)
        recall = (tp / support) if support > 0 else (1.0 if predicted == 0 else 0.0)

        bstats = boundary_by_class.get(cls_id, BoundaryStats(0, 0, 0, 0))
        out[cls_id] = ClassMetrics(
            class_id=cls_id,
            class_name=names.get(cls_id, f"class_{cls_id}"),
            support=support,
            predicted=predicted,
            tp=tp,
            fp=fp,
            fn=fn,
            iou=iou,
            dice=dice,
            precision=precision,
            recall=recall,
            boundary_precision=bstats.precision,
            boundary_recall=bstats.recall,
            boundary_f1=bstats.f1,
        )
    return out


def _aggregate_macros(
    per_class: Mapping[int, ClassMetrics],
    exclude_from_macro: set[int],
) -> tuple[float, float, float, float, float, float, float]:
    """Return (mean_pixel_acc, macro_iou, fw_iou, macro_dice, macro_prec, macro_rec, macro_bf1)."""
    included = [
        m
        for cid, m in per_class.items()
        if cid not in exclude_from_macro and (m.tp + m.fp + m.fn) > 0
    ]
    if not included:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    n = len(included)
    macro_iou = sum(m.iou for m in included) / n
    macro_dice = sum(m.dice for m in included) / n
    macro_prec = sum(m.precision for m in included) / n
    macro_rec = sum(m.recall for m in included) / n
    macro_bf1 = sum(m.boundary_f1 for m in included) / n

    with_support = [m for m in included if m.support > 0]
    mean_acc = sum(m.recall for m in with_support) / len(with_support) if with_support else 0.0
    total_support = sum(m.support for m in included)
    fw_iou = sum(m.support * m.iou for m in included) / total_support if total_support > 0 else 0.0
    return (mean_acc, macro_iou, fw_iou, macro_dice, macro_prec, macro_rec, macro_bf1)


@dataclass(frozen=True)
class SampleReport:
    """Complete evaluation report for one ground-truth / prediction mask pair."""

    sample_id: str
    height: int
    width: int
    evaluated_pixels: int
    pixel_accuracy: float
    mean_pixel_accuracy: float
    macro_iou: float
    frequency_weighted_iou: float
    macro_dice: float
    macro_precision: float
    macro_recall: float
    macro_boundary_f1: float
    per_class: dict[int, ClassMetrics]
    confusion_matrix: ConfusionMatrix
    boundary_stats: dict[int, BoundaryStats]
    excluded_from_macro: tuple[int, ...] = ()

    def metric_value(self, metric_name: str) -> float:
        if metric_name not in RANKABLE_METRICS:
            raise MaskError(
                f"Unknown metric {metric_name!r}; expected one of {', '.join(RANKABLE_METRICS)}"
            )
        return float(getattr(self, metric_name))

    def to_dict(self) -> dict[str, object]:
        return {
            "sample_id": self.sample_id,
            "height": self.height,
            "width": self.width,
            "evaluated_pixels": self.evaluated_pixels,
            "pixel_accuracy": round(self.pixel_accuracy, 6),
            "mean_pixel_accuracy": round(self.mean_pixel_accuracy, 6),
            "macro_iou": round(self.macro_iou, 6),
            "frequency_weighted_iou": round(self.frequency_weighted_iou, 6),
            "macro_dice": round(self.macro_dice, 6),
            "macro_precision": round(self.macro_precision, 6),
            "macro_recall": round(self.macro_recall, 6),
            "macro_boundary_f1": round(self.macro_boundary_f1, 6),
            "excluded_from_macro": list(self.excluded_from_macro),
            "per_class": [m.to_dict() for m in self.per_class.values()],
            "confusion_matrix": self.confusion_matrix.to_dict(),
        }


@dataclass(frozen=True)
class DatasetReport:
    """Aggregated evaluation report across a dataset of mask pairs."""

    num_samples: int
    evaluated_pixels: int
    pixel_accuracy: float
    mean_pixel_accuracy: float
    macro_iou: float
    frequency_weighted_iou: float
    macro_dice: float
    macro_precision: float
    macro_recall: float
    macro_boundary_f1: float
    sample_mean_iou: float
    sample_mean_dice: float
    sample_mean_boundary_f1: float
    per_class: dict[int, ClassMetrics]
    confusion_matrix: ConfusionMatrix
    samples: tuple[SampleReport, ...]
    excluded_from_macro: tuple[int, ...] = ()

    def worst_samples(
        self,
        *,
        metric: str = "macro_iou",
        top_k: int = 10,
    ) -> list[SampleReport]:
        if metric not in RANKABLE_METRICS:
            raise MaskError(
                f"Unknown rank metric {metric!r}; expected one of {', '.join(RANKABLE_METRICS)}"
            )
        ordered = sorted(
            self.samples,
            key=lambda s: (s.metric_value(metric), s.sample_id),
        )
        return ordered[: max(0, top_k)]

    def to_dict(
        self,
        *,
        rank_by: str = "macro_iou",
        worst_k: int = 10,
        include_samples: bool = False,
    ) -> dict[str, object]:
        worst = self.worst_samples(metric=rank_by, top_k=worst_k)
        result: dict[str, object] = {
            "num_samples": self.num_samples,
            "evaluated_pixels": self.evaluated_pixels,
            "pixel_accuracy": round(self.pixel_accuracy, 6),
            "mean_pixel_accuracy": round(self.mean_pixel_accuracy, 6),
            "macro_iou": round(self.macro_iou, 6),
            "frequency_weighted_iou": round(self.frequency_weighted_iou, 6),
            "macro_dice": round(self.macro_dice, 6),
            "macro_precision": round(self.macro_precision, 6),
            "macro_recall": round(self.macro_recall, 6),
            "macro_boundary_f1": round(self.macro_boundary_f1, 6),
            "sample_mean_iou": round(self.sample_mean_iou, 6),
            "sample_mean_dice": round(self.sample_mean_dice, 6),
            "sample_mean_boundary_f1": round(self.sample_mean_boundary_f1, 6),
            "excluded_from_macro": list(self.excluded_from_macro),
            "per_class": [m.to_dict() for m in self.per_class.values()],
            "confusion_matrix": self.confusion_matrix.to_dict(),
            "rank_by": rank_by,
            "worst_samples": [
                {
                    "sample_id": s.sample_id,
                    "height": s.height,
                    "width": s.width,
                    "macro_iou": round(s.macro_iou, 6),
                    "macro_dice": round(s.macro_dice, 6),
                    "macro_boundary_f1": round(s.macro_boundary_f1, 6),
                    "pixel_accuracy": round(s.pixel_accuracy, 6),
                }
                for s in worst
            ],
        }
        if include_samples:
            result["samples"] = [s.to_dict() for s in self.samples]
        return result


def evaluate_pair(
    gt: Mask,
    pred: Mask,
    *,
    sample_id: str = "sample",
    ignore_classes: Iterable[int] | None = None,
    exclude_from_macro: Iterable[int] | None = None,
    boundary_tolerance: int = 1,
    connectivity: int = 4,
    class_names: Mapping[int, str] | None = None,
) -> SampleReport:
    """Evaluate a single ground-truth and prediction mask pair."""
    if gt.shape != pred.shape:
        raise MaskShapeError(
            f"Sample {sample_id!r} shape mismatch: gt={gt.shape}, pred={pred.shape}"
        )

    ignore_set = set(ignore_classes) if ignore_classes is not None else set()
    exclude_set = set(exclude_from_macro) if exclude_from_macro is not None else set()

    cm = ConfusionMatrix()
    cm.update(gt, pred, ignore_classes=ignore_set)
    classes = cm.classes()

    boundary_by_class: dict[int, BoundaryStats] = {}
    for cls_id in classes:
        boundary_by_class[cls_id] = compute_boundary_stats(
            gt,
            pred,
            cls_id,
            tolerance=boundary_tolerance,
            connectivity=connectivity,
            ignore_classes=ignore_set,
        )

    per_class = _build_class_metrics(cm, boundary_by_class, classes, class_names=class_names)
    (
        mean_acc,
        macro_iou,
        fw_iou,
        macro_dice,
        macro_prec,
        macro_rec,
        macro_bf1,
    ) = _aggregate_macros(per_class, exclude_set)

    return SampleReport(
        sample_id=sample_id,
        height=gt.height,
        width=gt.width,
        evaluated_pixels=cm.total_pixels,
        pixel_accuracy=cm.pixel_accuracy(),
        mean_pixel_accuracy=mean_acc,
        macro_iou=macro_iou,
        frequency_weighted_iou=fw_iou,
        macro_dice=macro_dice,
        macro_precision=macro_prec,
        macro_recall=macro_rec,
        macro_boundary_f1=macro_bf1,
        per_class=per_class,
        confusion_matrix=cm,
        boundary_stats=boundary_by_class,
        excluded_from_macro=tuple(sorted(exclude_set)),
    )


def evaluate_dataset(
    pairs: Sequence[tuple[str, Mask, Mask]],
    *,
    ignore_classes: Iterable[int] | None = None,
    exclude_from_macro: Iterable[int] | None = None,
    boundary_tolerance: int = 1,
    connectivity: int = 4,
    class_names: Mapping[int, str] | None = None,
) -> DatasetReport:
    """Evaluate a sequence of ``(sample_id, gt_mask, pred_mask)`` triples."""
    if not pairs:
        raise MaskError("Cannot evaluate an empty dataset")

    ignore_set = set(ignore_classes) if ignore_classes is not None else set()
    exclude_set = set(exclude_from_macro) if exclude_from_macro is not None else set()

    global_cm = ConfusionMatrix()
    global_boundary: dict[int, BoundaryStats] = {}
    sample_reports: list[SampleReport] = []

    for sample_id, gt, pred in pairs:
        report = evaluate_pair(
            gt,
            pred,
            sample_id=sample_id,
            ignore_classes=ignore_set,
            exclude_from_macro=exclude_set,
            boundary_tolerance=boundary_tolerance,
            connectivity=connectivity,
            class_names=class_names,
        )
        sample_reports.append(report)
        global_cm.merge(report.confusion_matrix)
        for cls_id, bstats in report.boundary_stats.items():
            prev = global_boundary.get(cls_id)
            global_boundary[cls_id] = bstats if prev is None else prev.add(bstats)

    classes = global_cm.classes()
    per_class = _build_class_metrics(global_cm, global_boundary, classes, class_names=class_names)
    (
        mean_acc,
        macro_iou,
        fw_iou,
        macro_dice,
        macro_prec,
        macro_rec,
        macro_bf1,
    ) = _aggregate_macros(per_class, exclude_set)

    n = len(sample_reports)
    return DatasetReport(
        num_samples=n,
        evaluated_pixels=global_cm.total_pixels,
        pixel_accuracy=global_cm.pixel_accuracy(),
        mean_pixel_accuracy=mean_acc,
        macro_iou=macro_iou,
        frequency_weighted_iou=fw_iou,
        macro_dice=macro_dice,
        macro_precision=macro_prec,
        macro_recall=macro_rec,
        macro_boundary_f1=macro_bf1,
        sample_mean_iou=sum(s.macro_iou for s in sample_reports) / n,
        sample_mean_dice=sum(s.macro_dice for s in sample_reports) / n,
        sample_mean_boundary_f1=sum(s.macro_boundary_f1 for s in sample_reports) / n,
        per_class=per_class,
        confusion_matrix=global_cm,
        samples=tuple(sample_reports),
        excluded_from_macro=tuple(sorted(exclude_set)),
    )


def inspect_mask(mask: Mask, *, source: str = "<memory>", connectivity: int = 4) -> MaskSummary:
    """Build a detailed inspection summary for a mask."""
    counts = mask.pixel_counts()
    bboxes = mask.bounding_boxes()
    total = mask.total_pixels
    class_summaries: list[ClassSummary] = []
    for cls_id, px_count in counts.items():
        bcoords, _ = extract_boundary(mask, cls_id, connectivity=connectivity)
        class_summaries.append(
            ClassSummary(
                class_id=cls_id,
                pixel_count=px_count,
                fraction=px_count / total,
                bbox=bboxes[cls_id],
                boundary_pixels=len(bcoords),
            )
        )
    return MaskSummary(
        source=source,
        detected_format=mask.source_format,
        height=mask.height,
        width=mask.width,
        total_pixels=total,
        classes=tuple(class_summaries),
    )


# ---------------------------------------------------------------------------
# Dataset discovery & manifest helpers
# ---------------------------------------------------------------------------


def _index_mask_dir(directory: Path) -> dict[str, Path]:
    if not directory.is_dir():
        raise MaskFormatError(f"Mask directory not found: {directory}")
    indexed: dict[str, Path] = {}
    for entry in sorted(directory.iterdir()):
        if not entry.is_file():
            continue
        if entry.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        stem = entry.stem
        if stem in indexed:
            raise MaskFormatError(
                f"Duplicate sample stem {stem!r} in {directory}: "
                f"{indexed[stem].name} and {entry.name}"
            )
        indexed[stem] = entry
    return indexed


def discover_pairs(
    gt_dir: str | Path,
    pred_dir: str | Path,
    *,
    allow_missing: bool = False,
) -> list[tuple[str, Path, Path]]:
    """Match ground-truth and prediction mask files by filename stem across directories."""
    gt_map = _index_mask_dir(Path(gt_dir))
    pred_map = _index_mask_dir(Path(pred_dir))

    if not gt_map:
        raise MaskFormatError(f"No supported mask files found in {gt_dir}")

    missing_preds = sorted(set(gt_map) - set(pred_map))
    if missing_preds and not allow_missing:
        preview = ", ".join(missing_preds[:5])
        raise MaskFormatError(
            f"Missing prediction masks for {len(missing_preds)} ground-truth samples: {preview}"
        )

    matched = sorted(set(gt_map) & set(pred_map))
    if not matched:
        raise MaskFormatError(f"No matching mask stems found between {gt_dir} and {pred_dir}")

    return [(stem, gt_map[stem], pred_map[stem]) for stem in matched]


def load_manifest(manifest_path: str | Path) -> tuple[list[tuple[str, Path, Path]], dict[int, str]]:
    """Load a JSON dataset manifest containing (id, gt, pred) entries and optional class_names."""
    path = Path(manifest_path)
    if not path.is_file():
        raise MaskFormatError(f"Manifest file not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MaskFormatError(f"Failed to parse manifest {path}: {exc}") from exc

    class_names: dict[int, str] = {}
    if isinstance(raw, list):
        entries = raw
    elif isinstance(raw, dict):
        entries = raw.get("pairs", raw.get("samples"))
        if not isinstance(entries, list):
            raise MaskFormatError("Manifest object must contain a 'pairs' or 'samples' list")
        if "class_names" in raw:
            if not isinstance(raw["class_names"], dict):
                raise MaskFormatError("Manifest 'class_names' must be a JSON object")
            for k, v in raw["class_names"].items():
                try:
                    class_names[int(k)] = str(v)
                except ValueError as exc:
                    raise MaskFormatError(f"Invalid class ID key in manifest: {k!r}") from exc
    else:
        raise MaskFormatError("Manifest JSON must be a list or object")

    base_dir = path.parent
    pairs: list[tuple[str, Path, Path]] = []
    for idx, item in enumerate(entries):
        if not isinstance(item, dict) or "gt" not in item or "pred" not in item:
            raise MaskFormatError(
                f"Manifest entry {idx} must be an object with 'gt' and 'pred' paths"
            )
        gt_p = Path(item["gt"])
        pred_p = Path(item["pred"])
        if not gt_p.is_absolute():
            gt_p = base_dir / gt_p
        if not pred_p.is_absolute():
            pred_p = base_dir / pred_p
        sample_id = str(item.get("id", gt_p.stem))
        pairs.append((sample_id, gt_p, pred_p))

    if not pairs:
        raise MaskFormatError(f"Manifest {path} contains no evaluation pairs")
    return pairs, class_names


def load_pair_masks(
    file_pairs: Sequence[tuple[str, Path, Path]],
    *,
    gt_fmt: str = "auto",
    pred_fmt: str = "auto",
) -> list[tuple[str, Mask, Mask]]:
    """Load all (sample_id, gt_path, pred_path) pairs from disk into Mask objects."""
    loaded: list[tuple[str, Mask, Mask]] = []
    for sample_id, gt_path, pred_path in file_pairs:
        gt_mask = load_mask(gt_path, fmt=gt_fmt)
        pred_mask = load_mask(pred_path, fmt=pred_fmt)
        loaded.append((sample_id, gt_mask, pred_mask))
    return loaded
