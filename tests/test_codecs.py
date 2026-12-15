"""Tests for mask codecs: JSON grids, COCO RLE, polygons, and Netpbm PGM/PBM."""

from __future__ import annotations

import pytest

from mask_iou_bench import (
    Mask,
    MaskFormatError,
    MaskShapeError,
    decode_coco_rle_string,
    decode_rle_counts,
    encode_coco_rle_string,
    encode_multiclass_rle,
    encode_pbm_bytes,
    encode_pgm_bytes,
    encode_rle_counts,
    load_mask,
    parse_json_payload,
    parse_netpbm_bytes,
    rasterize_polygons,
    save_mask,
)


def test_grid_mask_roundtrip_and_validation() -> None:
    grid = [
        [0, 1, 1, 2],
        [0, 1, 2, 2],
        [0, 0, 0, 2],
    ]
    mask = Mask.from_grid(grid)
    assert mask.shape == (3, 4)
    assert mask.to_grid() == grid
    assert mask.classes() == [0, 1, 2]
    assert mask.pixel_counts() == {0: 5, 1: 3, 2: 4}

    with pytest.raises(MaskShapeError):
        Mask.from_grid([[0, 1], [1]])

    with pytest.raises(MaskFormatError):
        Mask.from_grid([[0, -1]])

    with pytest.raises(MaskFormatError):
        Mask.from_grid([])


def test_coco_rle_fortran_and_c_order() -> None:
    # 3x4 mask; column-major flattened is:
    # col0: 0,0,0 | col1: 1,1,0 | col2: 0,1,1 | col3: 0,0,0
    # runs (starting with 0): [3, 2, 2, 2, 3]
    grid = [
        [0, 1, 0, 0],
        [0, 1, 1, 0],
        [0, 0, 1, 0],
    ]
    expected = Mask.from_grid(grid)
    encoded = encode_rle_counts(expected, class_id=1, compact=False, order="F")
    assert encoded == {"size": [3, 4], "counts": [3, 2, 2, 2, 3]}

    decoded = decode_rle_counts(3, 4, encoded["counts"], order="F")
    assert decoded == expected

    encoded_c = encode_rle_counts(expected, class_id=1, compact=False, order="C")
    decoded_c = decode_rle_counts(3, 4, encoded_c["counts"], order="C")
    assert decoded_c == expected


def test_coco_compact_leb128_rle_roundtrip() -> None:
    # Exercise multi-byte positive & negative delta runs and leading 1s (0-length initial run)
    counts = [0, 45, 12, 130, 5, 2, 400, 17, 3, 95]
    encoded = encode_coco_rle_string(counts)
    assert isinstance(encoded, str)
    assert decode_coco_rle_string(encoded) == counts

    # Full mask round-trip on a 16x20 mask with checkerboard and solid blocks
    grid = [[1 if ((r // 2 + c // 3) % 2 == 0) else 0 for c in range(20)] for r in range(16)]
    mask = Mask.from_grid(grid)
    compact_payload = encode_rle_counts(mask, class_id=1, compact=True)
    assert isinstance(compact_payload["counts"], str)
    restored = parse_json_payload(compact_payload)
    assert restored == mask
    assert restored.source_format == "rle-compact"


def test_multiclass_rle_roundtrip() -> None:
    grid = [
        [0, 1, 1, 0],
        [0, 1, 2, 2],
        [3, 0, 2, 2],
    ]
    mask = Mask.from_grid(grid)
    payload = encode_multiclass_rle(mask, compact=True)
    assert "classes" in payload
    restored = parse_json_payload(payload)
    assert restored == mask


def test_malformed_rle_errors() -> None:
    with pytest.raises(MaskShapeError):
        decode_rle_counts(4, 4, [10, 5])  # sum 15 != 16

    with pytest.raises(MaskFormatError):
        decode_rle_counts(2, 2, [2, -1, 3])

    with pytest.raises(MaskFormatError):
        decode_coco_rle_string("!!!")  # below ASCII 48

    with pytest.raises(MaskFormatError):
        # Set continuation bit 0x20 without trailing byte: chr(48 + 32) = 'P'
        decode_coco_rle_string("P")


def test_polygon_rasterization_rect_hole_and_multiclass() -> None:
    # Exact 4x3 rectangle covering x in [2, 6), y in [1, 4)
    mask = rasterize_polygons(
        8,
        10,
        [{"class_id": 1, "points": [[2, 1], [6, 1], [6, 4], [2, 4]]}],
    )
    assert mask.pixel_counts() == {0: 68, 1: 12}
    assert mask.get(1, 2) == 1
    assert mask.get(3, 5) == 1
    assert mask.get(4, 5) == 0
    assert mask.get(1, 6) == 0

    # Polygon with a square hole using even-odd fill (outer 6x6 = 36, hole 2x2 = 4 => 32 px)
    donut = rasterize_polygons(
        8,
        8,
        [
            {
                "class_id": 2,
                "rings": [
                    [[1, 1], [7, 1], [7, 7], [1, 7]],
                    [[3, 3], [5, 3], [5, 5], [3, 5]],
                ],
            }
        ],
    )
    assert donut.pixel_counts() == {0: 32, 2: 32}
    assert donut.get(4, 4) == 0
    assert donut.get(2, 2) == 2

    # Flat COCO segmentation coordinates and painter's order multi-class override
    multi = parse_json_payload(
        {
            "size": [6, 6],
            "annotations": [
                {"category_id": 1, "segmentation": [[0, 0, 6, 0, 6, 6, 0, 6]]},
                {"category_id": 3, "segmentation": [[2, 2, 4, 2, 4, 4, 2, 4]]},
            ],
        }
    )
    assert multi.pixel_counts() == {1: 32, 3: 4}


def test_polygon_invalid_coordinates() -> None:
    with pytest.raises(MaskFormatError):
        rasterize_polygons(4, 4, [[0, 0, 2, 2, 4]])  # odd flat coordinate list


def test_netpbm_pgm_p2_and_p5_including_16bit_and_comments() -> None:
    p2_raw = b"P2\n# sample comment\n3 2\n# another comment\n4\n0 1 2\n3 4 0\n"
    m_p2 = parse_netpbm_bytes(p2_raw)
    assert m_p2.source_format == "pgm-p2"
    assert m_p2.to_grid() == [[0, 1, 2], [3, 4, 0]]

    # Round-trip P2 and 8-bit P5
    assert parse_netpbm_bytes(encode_pgm_bytes(m_p2, ascii_mode=True)) == m_p2
    assert parse_netpbm_bytes(encode_pgm_bytes(m_p2, ascii_mode=False)) == m_p2

    # 16-bit big-endian P5 round-trip for class IDs > 255
    high_cls = Mask.from_grid([[0, 300], [512, 1024]])
    raw_16 = encode_pgm_bytes(high_cls, ascii_mode=False)
    restored_16 = parse_netpbm_bytes(raw_16)
    assert restored_16 == high_cls
    assert restored_16.source_format == "pgm-p5"


def test_netpbm_pbm_p1_and_p4_non_byte_aligned_width() -> None:
    # Width 5 tests MSB-first packing with trailing padding bits per row
    grid = [
        [1, 0, 1, 0, 1],
        [0, 1, 0, 1, 0],
        [1, 1, 1, 0, 0],
    ]
    mask = Mask.from_grid(grid)
    p1_bytes = encode_pbm_bytes(mask, ascii_mode=True)
    p4_bytes = encode_pbm_bytes(mask, ascii_mode=False)

    assert parse_netpbm_bytes(p1_bytes) == mask
    assert parse_netpbm_bytes(p4_bytes) == mask


def test_netpbm_malformed_errors() -> None:
    with pytest.raises(MaskFormatError):
        parse_netpbm_bytes(b"P6\n2 2\n255\n" + b"\x00" * 12)  # RGB PPM unsupported

    with pytest.raises(MaskFormatError):
        parse_netpbm_bytes(b"P5\n4 4\n255\n\x00\x01")  # truncated

    with pytest.raises(MaskFormatError):
        parse_netpbm_bytes(b"P5\n2 1\n3\n\x00\x05")  # pixel 5 > maxval 3


def test_file_save_and_load_all_formats(tmp_path) -> None:
    mask = Mask.from_grid(
        [
            [0, 1, 1, 0],
            [0, 1, 0, 0],
            [0, 0, 0, 0],
        ]
    )
    for name, fmt in [
        ("m.json", "grid"),
        ("m_rle.json", "rle"),
        ("m_rlec.json", "rle-compact"),
        ("m.pgm", "pgm"),
        ("m_ascii.pgm", "pgm-ascii"),
        ("m.pbm", "pbm"),
        ("m_ascii.pbm", "pbm-ascii"),
    ]:
        path = tmp_path / name
        save_mask(mask, path, fmt=fmt)
        assert load_mask(path) == mask
