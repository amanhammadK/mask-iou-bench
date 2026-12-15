"""Text, JSON, and CSV formatters for evaluation reports and mask summaries."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Sequence

from .mask import MaskSummary
from .metrics import ClassMetrics, ConfusionMatrix, DatasetReport, SampleReport


def _render_table(
    headers: Sequence[str], rows: Sequence[Sequence[str]], right_align: set[int]
) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            if len(cell) > widths[i]:
                widths[i] = len(cell)

    def fmt_row(cells: Sequence[str]) -> str:
        parts = []
        for i, cell in enumerate(cells):
            if i in right_align:
                parts.append(cell.rjust(widths[i]))
            else:
                parts.append(cell.ljust(widths[i]))
        return "  ".join(parts)

    sep = "  ".join("-" * w for w in widths)
    lines = [fmt_row(headers), sep]
    lines.extend(fmt_row(row) for row in rows)
    return "\n".join(lines)


def _format_per_class_table(per_class: dict[int, ClassMetrics]) -> str:
    headers = [
        "ID",
        "Class",
        "Support",
        "Pred",
        "IoU",
        "Dice",
        "Prec",
        "Recall",
        "BF1",
    ]
    rows: list[list[str]] = []
    for m in per_class.values():
        rows.append(
            [
                str(m.class_id),
                m.class_name,
                str(m.support),
                str(m.predicted),
                f"{m.iou:.4f}",
                f"{m.dice:.4f}",
                f"{m.precision:.4f}",
                f"{m.recall:.4f}",
                f"{m.boundary_f1:.4f}",
            ]
        )
    return _render_table(headers, rows, right_align={0, 2, 3, 4, 5, 6, 7, 8})


def _format_confusion_matrix(cm: ConfusionMatrix) -> str:
    cls_list, matrix = cm.to_dense()
    headers = ["GT\\Pred", *(str(c) for c in cls_list)]
    rows = [
        [str(gt_c), *(str(val) for val in row_vals)]
        for gt_c, row_vals in zip(cls_list, matrix, strict=True)
    ]
    return _render_table(headers, rows, right_align=set(range(1, len(headers))))


def format_sample_text(report: SampleReport, *, show_confusion: bool = True) -> str:
    lines = [
        f"Sample: {report.sample_id} ({report.height}x{report.width}, "
        f"{report.evaluated_pixels} evaluated pixels)",
        f"  Pixel Accuracy     : {report.pixel_accuracy:.4f}",
        f"  Mean Pixel Accuracy: {report.mean_pixel_accuracy:.4f}",
        f"  Macro IoU          : {report.macro_iou:.4f}",
        f"  Freq-Weighted IoU  : {report.frequency_weighted_iou:.4f}",
        f"  Macro Dice (F1)    : {report.macro_dice:.4f}",
        f"  Macro Precision    : {report.macro_precision:.4f}",
        f"  Macro Recall       : {report.macro_recall:.4f}",
        f"  Macro Boundary F1  : {report.macro_boundary_f1:.4f}",
    ]
    if report.excluded_from_macro:
        excluded_str = ", ".join(str(c) for c in report.excluded_from_macro)
        lines.append(f"  Excluded from Macro: {excluded_str}")
    lines.append("")
    lines.append("Per-Class Metrics:")
    lines.append(_format_per_class_table(report.per_class))
    if show_confusion:
        lines.append("")
        lines.append("Confusion Matrix (rows = GT, cols = Pred):")
        lines.append(_format_confusion_matrix(report.confusion_matrix))
    return "\n".join(lines) + "\n"


def format_dataset_text(
    report: DatasetReport,
    *,
    rank_by: str = "macro_iou",
    worst_k: int = 10,
    show_confusion: bool = True,
) -> str:
    lines = [
        f"Dataset Evaluation ({report.num_samples} samples, "
        f"{report.evaluated_pixels} evaluated pixels)",
        f"  Pixel Accuracy         : {report.pixel_accuracy:.4f}",
        f"  Mean Pixel Accuracy    : {report.mean_pixel_accuracy:.4f}",
        f"  Global Macro IoU       : {report.macro_iou:.4f}",
        f"  Freq-Weighted IoU      : {report.frequency_weighted_iou:.4f}",
        f"  Global Macro Dice (F1) : {report.macro_dice:.4f}",
        f"  Global Macro Precision : {report.macro_precision:.4f}",
        f"  Global Macro Recall    : {report.macro_recall:.4f}",
        f"  Global Macro BF1       : {report.macro_boundary_f1:.4f}",
        f"  Sample-Avg Macro IoU   : {report.sample_mean_iou:.4f}",
        f"  Sample-Avg Macro Dice  : {report.sample_mean_dice:.4f}",
        f"  Sample-Avg Macro BF1   : {report.sample_mean_boundary_f1:.4f}",
    ]
    if report.excluded_from_macro:
        excluded_str = ", ".join(str(c) for c in report.excluded_from_macro)
        lines.append(f"  Excluded from Macro    : {excluded_str}")

    lines.append("")
    lines.append("Per-Class Metrics (Global):")
    lines.append(_format_per_class_table(report.per_class))

    if show_confusion:
        lines.append("")
        lines.append("Confusion Matrix (rows = GT, cols = Pred):")
        lines.append(_format_confusion_matrix(report.confusion_matrix))

    worst = report.worst_samples(metric=rank_by, top_k=worst_k)
    if worst:
        lines.append("")
        lines.append(f"Worst {len(worst)} Samples (ranked by {rank_by}):")
        headers = ["Rank", "Sample", "Shape", "IoU", "Dice", "BF1", "PixAcc"]
        rows = [
            [
                str(idx),
                s.sample_id,
                f"{s.height}x{s.width}",
                f"{s.macro_iou:.4f}",
                f"{s.macro_dice:.4f}",
                f"{s.macro_boundary_f1:.4f}",
                f"{s.pixel_accuracy:.4f}",
            ]
            for idx, s in enumerate(worst, start=1)
        ]
        lines.append(_render_table(headers, rows, right_align={0, 3, 4, 5, 6}))

    return "\n".join(lines) + "\n"


def format_report_json(
    report: SampleReport | DatasetReport,
    *,
    rank_by: str = "macro_iou",
    worst_k: int = 10,
    include_samples: bool = False,
) -> str:
    if isinstance(report, DatasetReport):
        payload = report.to_dict(
            rank_by=rank_by,
            worst_k=worst_k,
            include_samples=include_samples,
        )
    else:
        payload = report.to_dict()
    return json.dumps(payload, indent=2) + "\n"


def format_report_csv(report: SampleReport | DatasetReport) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    if isinstance(report, DatasetReport):
        writer.writerow(
            [
                "sample_id",
                "height",
                "width",
                "evaluated_pixels",
                "pixel_accuracy",
                "mean_pixel_accuracy",
                "macro_iou",
                "frequency_weighted_iou",
                "macro_dice",
                "macro_precision",
                "macro_recall",
                "macro_boundary_f1",
            ]
        )
        for s in report.samples:
            writer.writerow(
                [
                    s.sample_id,
                    s.height,
                    s.width,
                    s.evaluated_pixels,
                    f"{s.pixel_accuracy:.6f}",
                    f"{s.mean_pixel_accuracy:.6f}",
                    f"{s.macro_iou:.6f}",
                    f"{s.frequency_weighted_iou:.6f}",
                    f"{s.macro_dice:.6f}",
                    f"{s.macro_precision:.6f}",
                    f"{s.macro_recall:.6f}",
                    f"{s.macro_boundary_f1:.6f}",
                ]
            )
    else:
        writer.writerow(
            [
                "class_id",
                "class_name",
                "support",
                "predicted",
                "tp",
                "fp",
                "fn",
                "iou",
                "dice",
                "precision",
                "recall",
                "boundary_precision",
                "boundary_recall",
                "boundary_f1",
            ]
        )
        for m in report.per_class.values():
            writer.writerow(
                [
                    m.class_id,
                    m.class_name,
                    m.support,
                    m.predicted,
                    m.tp,
                    m.fp,
                    m.fn,
                    f"{m.iou:.6f}",
                    f"{m.dice:.6f}",
                    f"{m.precision:.6f}",
                    f"{m.recall:.6f}",
                    f"{m.boundary_precision:.6f}",
                    f"{m.boundary_recall:.6f}",
                    f"{m.boundary_f1:.6f}",
                ]
            )
    return buf.getvalue()


def format_summaries_text(summaries: Sequence[MaskSummary]) -> str:
    blocks: list[str] = []
    for summary in summaries:
        lines = [
            f"Mask: {summary.source}",
            f"  Format      : {summary.detected_format}",
            f"  Dimensions  : {summary.height}x{summary.width} ({summary.total_pixels} pixels)",
            f"  Classes     : {len(summary.classes)}",
        ]
        headers = ["ID", "Pixels", "Coverage", "BBox (x0,y0,x1,y1)", "BoundaryPx"]
        rows = [
            [
                str(c.class_id),
                str(c.pixel_count),
                f"{c.fraction * 100.0:.2f}%",
                f"({c.bbox.x_min},{c.bbox.y_min},{c.bbox.x_max},{c.bbox.y_max})",
                str(c.boundary_pixels),
            ]
            for c in summary.classes
        ]
        lines.append(_render_table(headers, rows, right_align={0, 1, 2, 4}))
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) + "\n"


def format_summaries_json(summaries: Sequence[MaskSummary]) -> str:
    payload = [s.to_dict() for s in summaries]
    return json.dumps(payload[0] if len(payload) == 1 else payload, indent=2) + "\n"
