"""End-to-end CLI tests for mask-iou-bench subcommands, output formats, and exit codes."""

from __future__ import annotations

import json

from mask_iou_bench import Mask, load_mask, save_mask
from mask_iou_bench.cli import EXIT_ERROR, EXIT_OK, EXIT_THRESHOLD_FAILED, main


def test_cli_evaluate_single_pair_json_text_csv(tmp_path, capsys) -> None:
    gt_path = tmp_path / "gt.pgm"
    pred_path = tmp_path / "pred.json"

    gt = Mask.from_grid([[0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]])
    pred = Mask.from_grid([[0, 1, 0, 0], [0, 1, 1, 0], [0, 0, 0, 0]])
    save_mask(gt, gt_path, fmt="pgm")
    save_mask(pred, pred_path, fmt="rle-compact")

    # JSON output
    rc = main(
        [
            "evaluate",
            "--gt",
            str(gt_path),
            "--pred",
            str(pred_path),
            "--class-names",
            "0=bg,1=lesion",
            "--format",
            "json",
        ]
    )
    assert rc == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["sample_id"] == "gt"
    assert payload["per_class"][1]["class_name"] == "lesion"
    assert payload["per_class"][1]["iou"] == 0.75

    # Text output
    rc = main(["eval", "--gt", str(gt_path), "--pred", str(pred_path)])
    assert rc == EXIT_OK
    out_txt = capsys.readouterr().out
    assert "Macro IoU" in out_txt
    assert "Confusion Matrix" in out_txt

    # CSV output written to file
    csv_out = tmp_path / "report.csv"
    rc = main(
        [
            "evaluate",
            "--gt",
            str(gt_path),
            "--pred",
            str(pred_path),
            "--format",
            "csv",
            "--output",
            str(csv_out),
        ]
    )
    assert rc == EXIT_OK
    lines = csv_out.read_text(encoding="utf-8").strip().splitlines()
    assert lines[0].startswith("class_id,class_name,")
    assert len(lines) == 3  # header + 2 classes


def test_cli_evaluate_batch_directories_and_threshold_gates(tmp_path, capsys) -> None:
    gt_dir = tmp_path / "gt"
    pred_dir = tmp_path / "pred"
    gt_dir.mkdir()
    pred_dir.mkdir()

    save_mask(Mask.from_grid([[0, 1, 1], [0, 1, 1]]), gt_dir / "a.pgm", fmt="pgm")
    save_mask(Mask.from_grid([[0, 1, 1], [0, 1, 1]]), pred_dir / "a.json", fmt="rle")

    save_mask(Mask.from_grid([[0, 1, 1], [0, 1, 1]]), gt_dir / "b.pgm", fmt="pgm")
    save_mask(Mask.from_grid([[0, 0, 0], [0, 1, 0]]), pred_dir / "b.json", fmt="grid")

    rc = main(
        [
            "evaluate",
            "--gt-dir",
            str(gt_dir),
            "--pred-dir",
            str(pred_dir),
            "--exclude-background",
            "--rank-by",
            "macro_iou",
            "--worst-k",
            "2",
            "--format",
            "json",
        ]
    )
    assert rc == EXIT_OK
    data = json.loads(capsys.readouterr().out)
    assert data["num_samples"] == 2
    assert data["worst_samples"][0]["sample_id"] == "b"
    assert data["worst_samples"][0]["macro_iou"] == 0.25

    # Threshold gate failure returns EXIT_THRESHOLD_FAILED (3)
    rc_fail = main(
        [
            "evaluate",
            "--gt-dir",
            str(gt_dir),
            "--pred-dir",
            str(pred_dir),
            "--exclude-background",
            "--fail-below-iou",
            "0.95",
        ]
    )
    assert rc_fail == EXIT_THRESHOLD_FAILED
    captured = capsys.readouterr()
    assert "Threshold failed" in captured.err


def test_cli_evaluate_manifest_and_errors(tmp_path, capsys) -> None:
    gt_file = tmp_path / "poly_gt.json"
    pred_file = tmp_path / "grid_pred.json"
    gt_file.write_text(
        json.dumps(
            {
                "height": 4,
                "width": 4,
                "polygons": [{"class_id": 1, "points": [[1, 1], [3, 1], [3, 3], [1, 3]]}],
            }
        ),
        encoding="utf-8",
    )
    save_mask(
        Mask.from_grid(
            [
                [0, 0, 0, 0],
                [0, 1, 1, 0],
                [0, 1, 1, 0],
                [0, 0, 0, 0],
            ]
        ),
        pred_file,
        fmt="grid",
    )
    manifest = tmp_path / "dataset.json"
    manifest.write_text(
        json.dumps([{"id": "poly_case", "gt": "poly_gt.json", "pred": "grid_pred.json"}]),
        encoding="utf-8",
    )

    rc = main(["evaluate", "--manifest", str(manifest), "--format", "json"])
    assert rc == EXIT_OK
    out = json.loads(capsys.readouterr().out)
    assert out["macro_iou"] == 1.0

    # Conflicting modes -> exit code 1
    rc_err = main(["evaluate", "--gt", str(gt_file), "--manifest", str(manifest)])
    assert rc_err == EXIT_ERROR
    assert "error:" in capsys.readouterr().err

    # Missing file -> exit code 1
    rc_missing = main(["evaluate", "--gt", str(tmp_path / "nope.pgm"), "--pred", str(pred_file)])
    assert rc_missing == EXIT_ERROR
    assert "error:" in capsys.readouterr().err


def test_cli_inspect_and_convert(tmp_path, capsys) -> None:
    poly_path = tmp_path / "shape.json"
    poly_path.write_text(
        json.dumps(
            {
                "height": 6,
                "width": 6,
                "polygons": [{"class_id": 1, "points": [[1, 1], [5, 1], [5, 4], [1, 4]]}],
            }
        ),
        encoding="utf-8",
    )

    rc = main(["inspect", str(poly_path), "--format", "json"])
    assert rc == EXIT_OK
    info = json.loads(capsys.readouterr().out)
    assert info["format"] == "polygon"
    assert info["height"] == 6
    assert info["width"] == 6

    rle_path = tmp_path / "shape_rle.json"
    pgm_path = tmp_path / "shape.pgm"
    assert main(["convert", str(poly_path), str(rle_path), "--to-format", "rle-compact"]) == EXIT_OK
    assert main(["convert", str(rle_path), str(pgm_path), "--to-format", "pgm"]) == EXIT_OK
    capsys.readouterr()

    assert load_mask(poly_path) == load_mask(pgm_path)
