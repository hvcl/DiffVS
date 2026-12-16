#!/usr/bin/env python3
"""Per-marker pixel metrics (SSIM, Pearson R, PSNR) for HEMIT, paper protocol.

Protocol (as used for the paper's HEMIT table):
  1. ``infer_hemit_sliding_window.py`` predicts 512x512 windows with a
     256-pixel stride on the 292 released 1024x1024 test tiles and saves each
     window as a float array in [0, 1] (``.npy``, channels first).
  2. The nine windows of each tile are blended into a 1024x1024 prediction
     with a 2D Gaussian weight (sigma 1 on a [-1, 1] grid, peak 1).
  3. For each tile and channel, with the label scaled to [0, 1]:
       SSIM  skimage ``structural_similarity``, data_range = label max - min
       R     ``np.corrcoef`` of the flattened channels
       PSNR  skimage ``peak_signal_noise_ratio`` with data_range = 1
     As in the original script, 1e-15 is added to pixel (0, 0) of both
     channels before the metrics.
  4. Metrics are averaged over tiles; Avg is the mean over the three channels.

Channel mapping. HEMIT label tiles are RGB files whose planes are
R (0) = panCK, G (1) = CD3 and B (2) = DAPI; plane 2 is the nuclear stain.
DiffVS predicts the label RGB as stored, so predictions use the same planes.
The summary reports metrics per plane and per marker (DAPI, CD3, panCK).
Note: the original evaluation script, adapted from the HEMIT dataset code,
named the planes 0, 1, 2 as 'dapi', 'cd3', 'panck' when reading the label with
PIL; its 'dapi' column is therefore plane 0 (panCK) and its 'panck' column is
plane 2 (DAPI). Use ``--legacy-names`` to print that naming for comparison.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

PLANE_MARKER = {0: "panCK", 1: "CD3", 2: "DAPI"}
MARKER_ORDER = ["DAPI", "CD3", "panCK"]
LEGACY_NAMES = {0: "dapi", 1: "cd3", 2: "panck"}
TINY = 1e-15


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-root", type=Path, required=True, help="HEMIT root containing test/label.")
    parser.add_argument("--prediction-dir", type=Path, required=True,
                        help="Output directory of infer_hemit_sliding_window.py (with inference_manifest.json).")
    parser.add_argument("--output-dir", type=Path, default=None, help="Defaults to --prediction-dir.")
    parser.add_argument("--legacy-names", action="store_true",
                        help="Also print the plane naming of the original script (plane 0 = 'dapi').")
    return parser.parse_args()


def gaussian_mask(size: int, sigma: float = 1.0) -> np.ndarray:
    x, y = np.meshgrid(np.linspace(-1, 1, size), np.linspace(-1, 1, size))
    mask = np.exp(-(x * x + y * y) / (2.0 * sigma ** 2))
    return mask / mask.max()


def load_window(record: dict, prediction_dir: Path) -> np.ndarray:
    """Return a window prediction as float CHW in [0, 1]."""
    npy = record.get("prediction_npy")
    if npy:
        path = Path(npy)
        if not path.exists():
            path = prediction_dir / "predictions_npy" / path.name
        return np.load(path).astype(np.float64)
    path = Path(record["prediction_path"])
    if not path.exists():
        path = prediction_dir / "predictions" / path.name
    return np.transpose(np.asarray(Image.open(path).convert("RGB")), (2, 0, 1)).astype(np.float64) / 255.0


def stitch(records: list[dict], prediction_dir: Path, height: int, width: int) -> np.ndarray:
    first = load_window(records[0], prediction_dir)
    size = first.shape[-1]
    mask = gaussian_mask(size)
    out = np.zeros((3, height, width))
    weight = np.zeros((height, width))
    for rec in records:
        y, x = int(rec["y"]), int(rec["x"])
        win = load_window(rec, prediction_dir)
        out[:, y:y + size, x:x + size] += win * mask
        weight[y:y + size, x:x + size] += mask
    return out / np.maximum(weight, TINY)


def plane_metrics(gt: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    gt = gt.copy()
    pred = pred.copy()
    gt[0, 0] += TINY
    pred[0, 0] += TINY
    return {
        "ssim": float(structural_similarity(gt, pred, data_range=gt.max() - gt.min())),
        "r": float(np.corrcoef(gt.ravel(), pred.ravel())[0, 1]),
        "psnr": float(peak_signal_noise_ratio(gt, pred, data_range=1.0)),
    }


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir or args.prediction_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.prediction_dir / "inference_manifest.json").read_text())
    records = manifest["records"] if isinstance(manifest, dict) else manifest
    by_tile: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        by_tile[rec["sample_id"]].append(rec)

    rows = []
    for sample_id, tile_records in by_tile.items():
        gt = np.asarray(Image.open(args.dataset_root / "test" / "label" / sample_id).convert("RGB")).astype(np.float64) / 255.0
        pred = stitch(tile_records, args.prediction_dir, gt.shape[0], gt.shape[1])
        row = {"sample_id": sample_id, "num_windows": len(tile_records)}
        for plane in range(3):
            for key, value in plane_metrics(gt[..., plane], pred[plane]).items():
                row[f"{key}_plane{plane}"] = value
        rows.append(row)

    with open(output_dir / "hemit_tile_metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary: dict[str, object] = {"num_tiles": len(rows), "plane_marker": PLANE_MARKER}
    for key in ("ssim", "r", "psnr"):
        planes = {p: float(np.mean([r[f"{key}_plane{p}"] for r in rows])) for p in range(3)}
        summary[f"{key}_by_plane"] = planes
        by_marker = {PLANE_MARKER[p]: v for p, v in planes.items()}
        summary[key] = {m: by_marker[m] for m in MARKER_ORDER}
        summary[key]["Avg"] = float(np.mean(list(planes.values())))
    (output_dir / "hemit_metrics_summary.json").write_text(json.dumps(summary, indent=2))

    def table(names: list[str], lookup) -> None:
        print("          " + "".join(f"{n:>8}" for n in names + ["Avg"]))
        for key, label in (("ssim", "SSIM"), ("r", "R"), ("psnr", "PSNR")):
            vals = [lookup(key, n) for n in names] + [summary[key]["Avg"]]
            print(f"{label:<10}" + "".join(f"{v:>8.3f}" for v in vals))

    print(f"tiles: {len(rows)}  (markers: plane 2 = DAPI, plane 1 = CD3, plane 0 = panCK)")
    table(MARKER_ORDER, lambda key, m: summary[key][m])
    if args.legacy_names:
        print("original-script naming (plane 0 = 'dapi', plane 2 = 'panck'):")
        inv = {v: k for k, v in LEGACY_NAMES.items()}
        table(["dapi", "cd3", "panck"], lambda key, n: summary[f"{key}_by_plane"][inv[n]])


if __name__ == "__main__":
    main()
