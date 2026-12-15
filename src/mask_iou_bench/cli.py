"""Command-line interface for mask-iou-bench."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from .codecs import load_mask, save_mask
from .mask import MaskError, MaskFormatError
from .metrics import (
    RANKABLE_METRICS,
    DatasetReport,
    SampleReport,
    discover_pairs,
    evaluate_dataset,
    evaluate_pair,
    inspect_mask,
    load_manifest,
    load_pair_masks,
)
from .reporter import (
    format_dataset_text,
    format_report_csv,
    format_report_json,
    format_sample_text,
    format_summaries_json,
    format_summaries_text,
)

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_THRESHOLD_FAILED = 3


def _parse_class_names(spec: str | None) -> dict[int, str]:
    if not spec:
        return {}
    path = Path(spec)
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise MaskFormatError(f"Failed to read class names file {path}: {exc}") from exc
        if not isinstance(raw, dict):
            raise MaskFormatError("Class names JSON file must map class IDs to names")
        return {int(k): str(v) for k, v in raw.items()}

    mapping: dict[int, str] = {}
    for pair in spec.split(","):
        pair = pair.strip()
        if not pair:
            continue
        if "=" not in pair:
            raise MaskFormatError(
                f"Invalid class-name entry {pair!r}; expected 'ID=NAME' or a JSON file path"
            )
        raw_id, name = pair.split("=", 1)
        try:
            mapping[int(raw_id.strip())] = name.strip()
        except ValueError as exc:
            raise MaskFormatError(f"Invalid integer class ID {raw_id!r}") from exc
    return mapping


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mask-iou-bench",
        description=(
            "Zero-dependency segmentation mask evaluator computing IoU, Dice, "
            "pixel precision/recall, boundary F1, and confusion matrices for "
            "COCO RLE, JSON grid, polygon, and Netpbm PGM/PBM masks."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version="mask-iou-bench 0.1.0",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # --- evaluate ---
    eval_p = subparsers.add_parser(
        "evaluate",
        aliases=["eval"],
        help="Evaluate a single mask pair, matched directories, or a JSON manifest",
    )
    eval_p.add_argument("--gt", type=Path, help="Path to ground-truth mask file")
    eval_p.add_argument("--pred", type=Path, help="Path to predicted mask file")
    eval_p.add_argument("--gt-dir", type=Path, help="Directory of ground-truth masks")
    eval_p.add_argument("--pred-dir", type=Path, help="Directory of predicted masks")
    eval_p.add_argument("--manifest", type=Path, help="JSON manifest listing mask pairs")
    eval_p.add_argument(
        "--allow-missing",
        action="store_true",
        help="Skip unmatched stems when evaluating directories",
    )
    eval_p.add_argument(
        "--gt-format",
        default="auto",
        choices=["auto", "grid", "rle", "rle-compact", "polygon", "pgm", "pbm"],
        help="Override ground-truth mask format detection (default: auto)",
    )
    eval_p.add_argument(
        "--pred-format",
        default="auto",
        choices=["auto", "grid", "rle", "rle-compact", "polygon", "pgm", "pbm"],
        help="Override prediction mask format detection (default: auto)",
    )
    eval_p.add_argument(
        "--ignore-class",
        type=int,
        action="append",
        default=[],
        help="Ground-truth void class ID to skip from evaluation (repeatable)",
    )
    eval_p.add_argument(
        "--exclude-background",
        action="store_true",
        help="Exclude class 0 from macro metric averages while keeping it in confusion counts",
    )
    eval_p.add_argument(
        "--boundary-tolerance",
        type=int,
        default=1,
        help="Euclidean pixel radius for Boundary F1 contour matching (default: 1)",
    )
    eval_p.add_argument(
        "--connectivity",
        type=int,
        choices=[4, 8],
        default=4,
        help="Morphological connectivity for boundary extraction (default: 4)",
    )
    eval_p.add_argument(
        "--class-names",
        help="Class labels as '0=bg,1=tumor' or path to a JSON mapping file",
    )
    eval_p.add_argument(
        "--rank-by",
        choices=list(RANKABLE_METRICS),
        default="macro_iou",
        help="Metric used to rank worst-case samples in batch mode (default: macro_iou)",
    )
    eval_p.add_argument(
        "--worst-k",
        type=int,
        default=10,
        help="Number of worst-performing samples to display in batch mode (default: 10)",
    )
    eval_p.add_argument(
        "--include-samples",
        action="store_true",
        help="Include full per-sample breakdown in batch JSON output",
    )
    eval_p.add_argument(
        "--no-confusion",
        action="store_true",
        help="Omit confusion matrix from text output",
    )
    eval_p.add_argument(
        "--format",
        dest="output_format",
        choices=["text", "json", "csv"],
        default="text",
        help="Report output format (default: text)",
    )
    eval_p.add_argument(
        "--output",
        type=Path,
        help="Write report output to a file instead of stdout",
    )
    eval_p.add_argument(
        "--fail-below-iou",
        type=float,
        help="Exit with code 3 if macro IoU is below this threshold",
    )
    eval_p.add_argument(
        "--fail-below-dice",
        type=float,
        help="Exit with code 3 if macro Dice is below this threshold",
    )

    # --- inspect ---
    inspect_p = subparsers.add_parser(
        "inspect",
        help="Inspect one or more masks (shape, class counts, bounding boxes, boundary pixels)",
    )
    inspect_p.add_argument("paths", nargs="+", type=Path, help="Mask files to inspect")
    inspect_p.add_argument(
        "--input-format",
        default="auto",
        choices=["auto", "grid", "rle", "rle-compact", "polygon", "pgm", "pbm"],
        help="Override input format detection (default: auto)",
    )
    inspect_p.add_argument(
        "--connectivity",
        type=int,
        choices=[4, 8],
        default=4,
        help="Morphological connectivity for boundary pixel count (default: 4)",
    )
    inspect_p.add_argument(
        "--format",
        dest="output_format",
        choices=["text", "json"],
        default="text",
        help="Output format (default: text)",
    )

    # --- convert ---
    conv_p = subparsers.add_parser(
        "convert",
        help="Convert a mask between JSON grid, COCO RLE, polygon JSON, and Netpbm PGM/PBM",
    )
    conv_p.add_argument("input", type=Path, help="Source mask file")
    conv_p.add_argument("output", type=Path, help="Destination mask file")
    conv_p.add_argument(
        "--from-format",
        default="auto",
        choices=["auto", "grid", "rle", "rle-compact", "polygon", "pgm", "pbm"],
        help="Override source format detection (default: auto)",
    )
    conv_p.add_argument(
        "--to-format",
        default="auto",
        choices=["auto", "grid", "rle", "rle-compact", "pgm", "pgm-ascii", "pbm", "pbm-ascii"],
        help="Target format (default: infer from output extension)",
    )

    return parser


def _write_output(text: str, output_path: Path | None) -> None:
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)


def _cmd_evaluate(args: argparse.Namespace) -> int:
    modes = sum(
        [
            bool(args.gt or args.pred),
            bool(args.gt_dir or args.pred_dir),
            bool(args.manifest),
        ]
    )
    if modes != 1:
        raise MaskFormatError(
            "Specify exactly one input mode: (--gt and --pred), (--gt-dir and --pred-dir), "
            "or --manifest"
        )

    exclude_macro = [0] if args.exclude_background else []
    class_names = _parse_class_names(args.class_names)

    report: SampleReport | DatasetReport
    if args.gt or args.pred:
        if not (args.gt and args.pred):
            raise MaskFormatError("Single-pair mode requires both --gt and --pred")
        gt_mask = load_mask(args.gt, fmt=args.gt_format)
        pred_mask = load_mask(args.pred, fmt=args.pred_format)
        report = evaluate_pair(
            gt_mask,
            pred_mask,
            sample_id=args.gt.stem,
            ignore_classes=args.ignore_class,
            exclude_from_macro=exclude_macro,
            boundary_tolerance=args.boundary_tolerance,
            connectivity=args.connectivity,
            class_names=class_names,
        )
    elif args.gt_dir or args.pred_dir:
        if not (args.gt_dir and args.pred_dir):
            raise MaskFormatError("Directory mode requires both --gt-dir and --pred-dir")
        file_pairs = discover_pairs(
            args.gt_dir,
            args.pred_dir,
            allow_missing=args.allow_missing,
        )
        loaded = load_pair_masks(
            file_pairs,
            gt_fmt=args.gt_format,
            pred_fmt=args.pred_format,
        )
        report = evaluate_dataset(
            loaded,
            ignore_classes=args.ignore_class,
            exclude_from_macro=exclude_macro,
            boundary_tolerance=args.boundary_tolerance,
            connectivity=args.connectivity,
            class_names=class_names,
        )
    else:
        file_pairs, manifest_names = load_manifest(args.manifest)
        merged_names = {**manifest_names, **class_names}
        loaded = load_pair_masks(
            file_pairs,
            gt_fmt=args.gt_format,
            pred_fmt=args.pred_format,
        )
        report = evaluate_dataset(
            loaded,
            ignore_classes=args.ignore_class,
            exclude_from_macro=exclude_macro,
            boundary_tolerance=args.boundary_tolerance,
            connectivity=args.connectivity,
            class_names=merged_names,
        )

    if args.output_format == "json":
        rendered = format_report_json(
            report,
            rank_by=args.rank_by,
            worst_k=args.worst_k,
            include_samples=args.include_samples,
        )
    elif args.output_format == "csv":
        rendered = format_report_csv(report)
    else:
        if isinstance(report, DatasetReport):
            rendered = format_dataset_text(
                report,
                rank_by=args.rank_by,
                worst_k=args.worst_k,
                show_confusion=not args.no_confusion,
            )
        else:
            rendered = format_sample_text(report, show_confusion=not args.no_confusion)

    _write_output(rendered, args.output)

    if args.fail_below_iou is not None and report.macro_iou < args.fail_below_iou:
        sys.stderr.write(
            f"Threshold failed: macro_iou={report.macro_iou:.4f} < {args.fail_below_iou:.4f}\n"
        )
        return EXIT_THRESHOLD_FAILED
    if args.fail_below_dice is not None and report.macro_dice < args.fail_below_dice:
        sys.stderr.write(
            f"Threshold failed: macro_dice={report.macro_dice:.4f} < {args.fail_below_dice:.4f}\n"
        )
        return EXIT_THRESHOLD_FAILED
    return EXIT_OK


def _cmd_inspect(args: argparse.Namespace) -> int:
    summaries = []
    for path in args.paths:
        mask = load_mask(path, fmt=args.input_format)
        summaries.append(inspect_mask(mask, source=str(path), connectivity=args.connectivity))
    if args.output_format == "json":
        sys.stdout.write(format_summaries_json(summaries))
    else:
        sys.stdout.write(format_summaries_text(summaries))
    return EXIT_OK


def _cmd_convert(args: argparse.Namespace) -> int:
    mask = load_mask(args.input, fmt=args.from_format)
    used_fmt = save_mask(mask, args.output, fmt=args.to_format)
    sys.stdout.write(
        f"Converted {args.input} ({mask.source_format}, {mask.height}x{mask.width}) "
        f"-> {args.output} ({used_fmt})\n"
    )
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command in ("evaluate", "eval"):
            return _cmd_evaluate(args)
        if args.command == "inspect":
            return _cmd_inspect(args)
        if args.command == "convert":
            return _cmd_convert(args)
        parser.error(f"Unknown command: {args.command}")
    except MaskError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return EXIT_ERROR
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
