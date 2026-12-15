"""Tests for segmentation metrics, confusion matrices, Boundary F1, and dataset ranking."""

from __future__ import annotations

import json

import pytest

from mask_iou_bench import (
    ConfusionMatrix,
    Mask,
    MaskFormatError,
    MaskShapeError,
    boundary_f1,
    discover_pairs,
    evaluate_dataset,
    evaluate_pair,
    extract_boundary,
    inspect_mask,
    load_manifest,
    save_mask,
)


def test_perfect_match_all_metrics_unity() -> None:
    mask = Mask.from_grid(
        [
            [0, 0, 0, 0, 0],
            [0, 1, 1, 2, 0],
            [0, 1, 1, 2, 0],
            [0, 0, 0, 0, 0],
        ]
    )
    report = evaluate_pair(mask, mask, sample_id="perfect")
    assert report.pixel_accuracy == pytest.approx(1.0)
    assert report.macro_iou == pytest.approx(1.0)
    assert report.macro_dice == pytest.approx(1.0)
    assert report.macro_precision == pytest.approx(1.0)
    assert report.macro_recall == pytest.approx(1.0)
    assert report.macro_boundary_f1 == pytest.approx(1.0)
    assert report.frequency_weighted_iou == pytest.approx(1.0)


def test_exact_multiclass_confusion_matrix_and_metrics() -> None:
    # 2x4 = 8 pixels:
    # GT  : [0, 0, 1, 1, 1, 2, 2, 2]
    # Pred: [0, 1, 1, 1, 2, 2, 2, 0]
    # Class 0: TP=1, FP=1, FN=1 => IoU=1/3, Dice=2/4=0.5, Prec=0.5, Rec=0.5
    # Class 1: TP=2, FP=1, FN=1 => IoU=2/4=0.5, Dice=4/6=2/3, Prec=2/3, Rec=2/3
    # Class 2: TP=2, FP=1, FN=1 => IoU=2/4=0.5, Dice=4/6=2/3, Prec=2/3, Rec=2/3
    gt = Mask.from_grid([[0, 0, 1, 1], [1, 2, 2, 2]])
    pred = Mask.from_grid([[0, 1, 1, 1], [2, 2, 2, 0]])

    report = evaluate_pair(gt, pred, class_names={0: "bg", 1: "organ", 2: "lesion"})
    assert report.pixel_accuracy == pytest.approx(5 / 8)
    assert report.per_class[0].class_name == "bg"
    assert report.per_class[0].iou == pytest.approx(1 / 3)
    assert report.per_class[0].dice == pytest.approx(0.5)
    assert report.per_class[1].iou == pytest.approx(0.5)
    assert report.per_class[1].dice == pytest.approx(2 / 3)
    assert report.per_class[2].precision == pytest.approx(2 / 3)
    assert report.per_class[2].recall == pytest.approx(2 / 3)

    expected_miou = (1 / 3 + 0.5 + 0.5) / 3
    assert report.macro_iou == pytest.approx(expected_miou)

    # Dense confusion matrix checks
    classes, dense = report.confusion_matrix.to_dense()
    assert classes == [0, 1, 2]
    assert dense == [
        [1, 1, 0],
        [0, 2, 1],
        [1, 0, 2],
    ]
    assert report.confusion_matrix.tn(1) == 4


def test_exclude_background_keeps_fp_counts_exact() -> None:
    # Background is class 0; model predicts class 1 on a background pixel (FP=1 for class 1)
    gt = Mask.from_grid([[0, 0, 1, 1]])
    pred = Mask.from_grid([[0, 1, 1, 1]])

    with_bg = evaluate_pair(gt, pred)
    no_bg = evaluate_pair(gt, pred, exclude_from_macro=[0])

    # Class 1 IoU must be 2/3 in BOTH reports (the FP on GT=0 is still counted!)
    assert with_bg.per_class[1].iou == pytest.approx(2 / 3)
    assert no_bg.per_class[1].iou == pytest.approx(2 / 3)
    assert no_bg.macro_iou == pytest.approx(2 / 3)
    assert with_bg.macro_iou == pytest.approx((0.5 + 2 / 3) / 2)


def test_ignore_void_class_skips_pixels() -> None:
    # Class 255 is void in GT; predictions on 255 pixels must be ignored
    gt = Mask.from_grid([[0, 1, 255, 255]])
    pred = Mask.from_grid([[0, 1, 1, 0]])

    report = evaluate_pair(gt, pred, ignore_classes=[255])
    assert report.evaluated_pixels == 2
    assert report.pixel_accuracy == pytest.approx(1.0)
    assert report.macro_iou == pytest.approx(1.0)
    assert 255 not in report.per_class


def test_boundary_f1_tolerance_and_connectivity() -> None:
    # 10x10 canvas with a 4x4 foreground square shifted by 1 pixel to the right
    gt_grid = [[1 if (3 <= r < 7 and 2 <= c < 6) else 0 for c in range(10)] for r in range(10)]
    pred_grid = [[1 if (3 <= r < 7 and 3 <= c < 7) else 0 for c in range(10)] for r in range(10)]
    gt = Mask.from_grid(gt_grid)
    pred = Mask.from_grid(pred_grid)

    # A 4x4 solid square has 12 perimeter pixels (16 total - 4 interior)
    b_coords, _ = extract_boundary(gt, class_id=1, connectivity=4)
    assert len(b_coords) == 12

    # At tolerance=0, only overlapping boundary pixels match (< 1.0)
    _, _, bf1_tol0 = boundary_f1(gt, pred, class_id=1, tolerance=0)
    assert 0.0 < bf1_tol0 < 0.7

    # At tolerance=1, every shifted contour pixel lies within 1 px of the GT contour
    bp1, br1, bf1_tol1 = boundary_f1(gt, pred, class_id=1, tolerance=1)
    assert bp1 == pytest.approx(1.0)
    assert br1 == pytest.approx(1.0)
    assert bf1_tol1 == pytest.approx(1.0)

    # 8-connectivity vs 4-connectivity on an L-shaped interior corner
    l_grid = [
        [0, 0, 0, 0, 0],
        [0, 1, 1, 1, 0],
        [0, 1, 1, 1, 0],
        [0, 1, 1, 0, 0],
        [0, 0, 0, 0, 0],
    ]
    l_mask = Mask.from_grid(l_grid)
    b4, _ = extract_boundary(l_mask, class_id=1, connectivity=4)
    b8, _ = extract_boundary(l_mask, class_id=1, connectivity=8)
    # Pixel (2,2) has diagonal neighbor (3,3)=0 so it is in b8 but not b4
    assert (2, 2) not in b4
    assert (2, 2) in b8


def test_shape_mismatch_raises() -> None:
    gt = Mask.zeros(4, 4)
    pred = Mask.zeros(4, 5)
    with pytest.raises(MaskShapeError):
        evaluate_pair(gt, pred)


def test_dataset_aggregation_and_worst_sample_ranking() -> None:
    gt_good = Mask.from_grid([[0, 1, 1], [0, 1, 1]])
    pred_good = Mask.from_grid([[0, 1, 1], [0, 1, 1]])

    gt_mid = Mask.from_grid([[0, 1, 1], [0, 1, 1]])
    pred_mid = Mask.from_grid([[0, 1, 0], [0, 1, 1]])

    gt_bad = Mask.from_grid([[0, 1, 1], [0, 1, 1]])
    pred_bad = Mask.from_grid([[1, 0, 0], [1, 0, 0]])

    report = evaluate_dataset(
        [
            ("good_case", gt_good, pred_good),
            ("bad_case", gt_bad, pred_bad),
            ("mid_case", gt_mid, pred_mid),
        ],
        exclude_from_macro=[0],
    )
    assert report.num_samples == 3
    assert report.evaluated_pixels == 18

    worst = report.worst_samples(metric="macro_iou", top_k=2)
    assert [s.sample_id for s in worst] == ["bad_case", "mid_case"]
    assert worst[0].macro_iou == pytest.approx(0.0)
    assert worst[1].macro_iou == pytest.approx(0.75)

    # Verify global class-1 IoU:
    # TP = 4 + 3 + 0 = 7, FP = 0 + 0 + 2 = 2, FN = 0 + 1 + 4 = 5 => 7 / 14 = 0.5
    assert report.per_class[1].iou == pytest.approx(0.5)
    assert report.macro_iou == pytest.approx(0.5)


def test_confusion_matrix_merge() -> None:
    cm1 = ConfusionMatrix()
    cm2 = ConfusionMatrix()
    cm1.update(Mask.from_grid([[0, 1]]), Mask.from_grid([[0, 1]]))
    cm2.update(Mask.from_grid([[0, 1]]), Mask.from_grid([[1, 1]]))
    cm1.merge(cm2)
    assert cm1.total_pixels == 4
    assert cm1.tp(1) == 2
    assert cm1.fp(1) == 1
    assert cm1.pixel_accuracy() == pytest.approx(0.75)


def test_cross_format_directory_discovery_and_manifest(tmp_path) -> None:
    gt_dir = tmp_path / "gt"
    pred_dir = tmp_path / "pred"
    gt_dir.mkdir()
    pred_dir.mkdir()

    m = Mask.from_grid([[0, 1], [1, 0]])
    save_mask(m, gt_dir / "scan_01.pgm", fmt="pgm")
    save_mask(m, pred_dir / "scan_01.json", fmt="rle-compact")

    pairs = discover_pairs(gt_dir, pred_dir)
    assert len(pairs) == 1
    assert pairs[0][0] == "scan_01"

    # Missing prediction raises unless allow_missing=True
    save_mask(m, gt_dir / "scan_02.pgm", fmt="pgm")
    with pytest.raises(MaskFormatError):
        discover_pairs(gt_dir, pred_dir)
    partial = discover_pairs(gt_dir, pred_dir, allow_missing=True)
    assert len(partial) == 1

    # Manifest with relative paths and class_names
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "class_names": {"0": "background", "1": "vessel"},
                "pairs": [{"id": "case_a", "gt": "gt/scan_01.pgm", "pred": "pred/scan_01.json"}],
            }
        ),
        encoding="utf-8",
    )
    m_pairs, m_names = load_manifest(manifest_path)
    assert m_names == {0: "background", 1: "vessel"}
    assert len(m_pairs) == 1
    assert m_pairs[0][0] == "case_a"


def test_inspect_mask_summary() -> None:
    mask = Mask.from_grid(
        [
            [0, 0, 0, 0],
            [0, 1, 1, 0],
            [0, 1, 1, 0],
            [0, 0, 0, 0],
        ]
    )
    summary = inspect_mask(mask, source="demo.pgm")
    assert summary.height == 4
    assert summary.width == 4
    by_id = {c.class_id: c for c in summary.classes}
    assert by_id[1].pixel_count == 4
    assert by_id[1].fraction == pytest.approx(0.25)
    assert by_id[1].bbox.to_dict() == {
        "x_min": 1,
        "y_min": 1,
        "x_max": 2,
        "y_max": 2,
        "width": 2,
        "height": 2,
    }
    assert by_id[1].boundary_pixels == 4
