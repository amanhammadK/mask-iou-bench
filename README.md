# mask-iou-bench

Zero-dependency pure-Python CLI and library for evaluating 2D image segmentation masks across COCO-style RLE, 2D JSON label grids, polygon annotations, and Netpbm PGM/PBM files.

Computes exact per-class and macro IoU (Jaccard), Dice (F1), pixel accuracy, mean pixel accuracy, frequency-weighted IoU, precision/recall, morphological Boundary F1 (BF1), multi-class confusion matrices, and worst-case sample rankings for error analysis.

## Architecture

```
  Input Masks (any mix of formats)
  +-------------------+  +-------------------+  +------------------+  +------------------+
  | COCO RLE JSON     |  | 2D Label Grid JSON|  | Polygon JSON     |  | Netpbm PGM / PBM |
  | (list or LEB128)  |  | [[0, 1, 2], ...]  |  | (scanline fill)  |  | (P1/P2/P4/P5)    |
  +---------+---------+  +---------+---------+  +--------+---------+  +--------+---------+
            |                      |                     |                     |
            +----------------------+----------+----------+---------------------+
                                              v
                              +-------------------------------+
                              |  codecs.py -> Mask (array I)  |
                              +---------------+---------------+
                                              v
                              +-------------------------------+
                              | metrics.py                    |
                              |  - Sparse ConfusionMatrix     |
                              |  - Per-class IoU / Dice / PR  |
                              |  - Morphological Boundary F1  |
                              |  - Dataset aggregation & rank |
                              +---------------+---------------+
                                              v
                              +-------------------------------+
                              | reporter.py -> text/JSON/CSV  |
                              +-------------------------------+
```

## Installation

Requires Python 3.10+. No third-party runtime dependencies are needed.

```bash
pip install git+https://github.com/amanhammadK/mask-iou-bench.git
```

For local development:

```bash
git clone https://github.com/amanhammadK/mask-iou-bench.git
cd mask-iou-bench
pip install -e ".[dev]"
```

## Supported Mask Formats

- **COCO RLE (`.json`)**: Uncompressed integer `counts` or compact LEB128-encoded string `counts` (`{"size": [H, W], "counts": ...}`), using COCO column-major (`"F"`) order by default (or `"order": "C"`). Multi-class RLE (`{"size": [H, W], "classes": {"1": ..., "2": ...}}`) is also supported.
- **2D Label Grid (`.json`)**: Raw 2D integer matrix (`[[0, 1], [1, 2]]`) or wrapped object (`{"grid": [...]}` / `{"mask": [...]}`).
- **Polygon Annotations (`.json`)**: Rasterized with exact even-odd scanline fill sampled at pixel centers `(x + 0.5, y + 0.5)`. Accepts `[[x, y], ...]` point rings, multi-ring polygons with holes, and flat COCO `[x0, y0, x1, y1, ...]` coordinate arrays.
- **Netpbm PGM / PBM (`.pgm`, `.pbm`)**: `P1` (ASCII bitmap), `P4` (packed binary bitmap), `P2` (ASCII graymap), and `P5` (8-bit and 16-bit big-endian binary graymap), including `#` header comments.

Ground-truth and prediction masks do not need to share the same file format (for example, PGM ground truth evaluated directly against compact COCO RLE or polygon predictions).

## CLI Usage

### Evaluate a Single Mask Pair

```bash
mask-iou-bench evaluate \
  --gt gt/case_042.pgm \
  --pred pred/case_042.json \
  --class-names 0=background,1=organ,2=lesion \
  --boundary-tolerance 1
```

Sample output:

```text
Sample: case_042 (256x256, 65536 evaluated pixels)
  Pixel Accuracy     : 0.9642
  Mean Pixel Accuracy: 0.8915
  Macro IoU          : 0.8147
  Freq-Weighted IoU  : 0.9348
  Macro Dice (F1)    : 0.8911
  Macro Precision    : 0.9034
  Macro Recall       : 0.8915
  Macro Boundary F1  : 0.8420

Per-Class Metrics:
ID  Class       Support   Pred     IoU    Dice    Prec  Recall     BF1
--  ----------  -------  -----  ------  ------  ------  ------  ------
 0  background    54120  54890  0.9621  0.9807  0.9742  0.9873  0.9105
 1  organ          9216   8640  0.8312  0.9078  0.9384  0.8791  0.8614
 2  lesion         2200   2006  0.6508  0.7885  0.7976  0.7796  0.7541

Confusion Matrix (rows = GT, cols = Pred):
GT\Pred      0     1     2
-------  -----  ----  ----
0        53433   492   195
1          903  8102   211
2          554    46  1600
```

### Evaluate a Dataset Directory with Worst-Case Ranking

```bash
mask-iou-bench evaluate \
  --gt-dir data/val_gt \
  --pred-dir runs/unet_v3_pred \
  --exclude-background \
  --rank-by macro_dice \
  --worst-k 5 \
  --fail-below-iou 0.75
```

You can also evaluate a dataset from a JSON manifest (`--manifest dataset.json`) mapping sample IDs to relative `gt` and `pred` paths and optional `class_names`.

### Inspect Masks

```bash
mask-iou-bench inspect gt/case_042.pgm pred/case_042.json --format json
```

### Convert Between Mask Formats

```bash
mask-iou-bench convert annotations/case_042.json masks/case_042.pgm --to-format pgm
mask-iou-bench convert masks/case_042.pgm masks/case_042_rle.json --to-format rle-compact
```

## Subcommand and Flag Reference

| Command | Flag / Argument | Description |
| :--- | :--- | :--- |
| `evaluate` (`eval`) | `--gt PATH --pred PATH` | Evaluate a single ground-truth / prediction pair |
| `evaluate` (`eval`) | `--gt-dir DIR --pred-dir DIR` | Match and evaluate all masks sharing stems across two directories |
| `evaluate` (`eval`) | `--manifest PATH` | Evaluate pairs defined in a JSON manifest file |
| `evaluate` (`eval`) | `--allow-missing` | Skip unmatched ground-truth stems in directory mode |
| `evaluate` (`eval`) | `--gt-format FMT`, `--pred-format FMT` | Override auto-detection (`grid`, `rle`, `rle-compact`, `polygon`, `pgm`, `pbm`) |
| `evaluate` (`eval`) | `--ignore-class ID` | Skip void ground-truth pixels with label `ID` (repeatable) |
| `evaluate` (`eval`) | `--exclude-background` | Exclude class `0` from macro averages while retaining its confusion counts |
| `evaluate` (`eval`) | `--boundary-tolerance N` | Euclidean pixel radius for Boundary F1 contour matching (default: `1`) |
| `evaluate` (`eval`) | `--connectivity {4,8}` | Morphological neighbor connectivity for contour extraction (default: `4`) |
| `evaluate` (`eval`) | `--class-names SPEC` | Map class IDs via `0=bg,1=lesion` or path to a JSON file |
| `evaluate` (`eval`) | `--rank-by METRIC` | Rank worst samples by `macro_iou`, `macro_dice`, `macro_boundary_f1`, or `pixel_accuracy` |
| `evaluate` (`eval`) | `--worst-k N` | Number of worst-case samples to report in batch mode (default: `10`) |
| `evaluate` (`eval`) | `--format {text,json,csv}` | Output report format (default: `text`) |
| `evaluate` (`eval`) | `--output PATH` | Write formatted report to disk instead of stdout |
| `evaluate` (`eval`) | `--fail-below-iou X`, `--fail-below-dice X` | CI quality gates; exit with code `3` if macro score falls below threshold |
| `inspect` | `PATHS... [--format {text,json}]` | Report dimensions, format, class pixel counts, coverage, bounding boxes, and boundary length |
| `convert` | `INPUT OUTPUT [--to-format FMT]` | Convert masks across `grid`, `rle`, `rle-compact`, `pgm`, `pgm-ascii`, `pbm`, `pbm-ascii` |

### Exit Codes

- `0`: Completed successfully (and passed all configured threshold gates).
- `1`: Input, format, shape mismatch, or I/O error.
- `2`: Invalid CLI arguments.
- `3`: Quality gate failure (`--fail-below-iou` or `--fail-below-dice`).

## Python API

```python
from mask_iou_bench import evaluate_pair, load_mask

gt = load_mask("gt/case_042.pgm")
pred = load_mask("pred/case_042.json")

report = evaluate_pair(gt, pred, exclude_from_macro=[0], boundary_tolerance=1)
print(f"mIoU={report.macro_iou:.4f} mDice={report.macro_dice:.4f} BF1={report.macro_boundary_f1:.4f}")
```

## Development and Testing

```bash
ruff format --check src tests
ruff check src tests
pytest -q
```

## License

MIT License. See [LICENSE](LICENSE) for details.
