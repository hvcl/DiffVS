#!/usr/bin/env python3
"""Pixel metrics (SSIM, Pearson R, PSNR) for HEMIT predictions, per marker.

Channel mapping. HEMIT label tiles store the three mIHC markers as RGB planes:
plane 0 (R) = panCK, plane 1 (G) = CD3, plane 2 (B) = DAPI (nuclear). This
matches the HEMIT marker metadata used by MIPHEI-ViT and the paper figures,
where the raw RGB shows panCK in red, CD3 in green and DAPI in blue. DiffVS is
trained on the label RGB as stored, so predictions have the same plane order.
Metrics are reported in the paper column order: DAPI, CD3, panCK, Avg.

Protocol (paper HEMIT Table 1). Predictions come from
``infer_hemit_sliding_window.py`` (512x512 windows, stride 256, on the 292
released test tiles). For each window and marker, metrics are computed on
uint8 intensities in [0, 255] and then averaged over all windows:
  * SSIM: skimage ``structural_similarity`` with ``data_range`` set to the
    target channel's max - min (as in the HEMIT dataset's evaluation script);
    use ``--ssim-data-range 255`` for a fixed range.
  * Pearson R: ``np.corrcoef`` of the flattened channels. Windows where either
    channel is constant are skipped for R and counted in the summary.
    Windows with an infinite PSNR (identical channels) are skipped likewise.
  * PSNR: skimage ``peak_signal_noise_ratio`` with ``data_range=255``.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

# Marker name -> RGB plane index in HEMIT label tiles (and DiffVS predictions).
HEMIT_CHANNELS = {"DAPI": 2, "CD3": 1, "panCK": 0}
MARKER_ORDER = ["DAPI", "CD3", "panCK"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-root", type=Path, required=True, help="HEMIT root containing test/label.")
    parser.add_argument("--prediction-dir", type=Path, required=True,
                        help="Output directory of infer_hemit_sliding_window.py (with inference_manifest.json).")
    parser.add_argument("--output-dir", type=Path, default=None, help="Defaults to --prediction-dir.")
    parser.add_argument("--window-size", type=int, default=512)
    parser.add_argument("--ssim-data-range", choices=["target", "255"], default="target")
    parser.add_argument("--max-windows", type=int, default=0, help="Debug: evaluate only the first N windows.")
    return parser.parse_args()


def load_records(prediction_dir: Path) -> list[dict]:
    manifest = json.loads((prediction_dir / "inference_manifest.json").read_text())
    return manifest["records"] if isinstance(manifest, dict) else manifest


def resolve(path_str: str, prediction_dir: Path) -> Path:
    path = Path(path_str)
    if path.exists():
        return path
    return prediction_dir / "predictions" / path.name


def channel_metrics(target: np.ndarray, pred: np.ndarray, ssim_range: str) -> dict[str, float]:
    t = target.astype(np.float64)
    p = pred.astype(np.float64)
    data_range = float(t.max() - t.min()) if ssim_range == "target" else 255.0
    ssim = structural_similarity(t, p, data_range=data_range) if data_range > 0 else float("nan")
    if t.std() > 0 and p.std() > 0:
        r = float(np.corrcoef(t.ravel(), p.ravel())[0, 1])
    else:
        r = float("nan")
    psnr = peak_signal_noise_ratio(t, p, data_range=255.0) if np.any(t != p) else float("inf")
    return {"ssim": float(ssim), "r": r, "psnr": float(psnr)}


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir or args.prediction_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    records = load_records(args.prediction_dir)
    if args.max_windows:
        records = records[: args.max_windows]
    if not records:
        raise ValueError("No prediction records found.")

    label_cache: dict[str, np.ndarray] = {}
    rows = []
    w = args.window_size
    for rec in records:
        sample_id = rec["sample_id"]
        if sample_id not in label_cache:
            label_cache.clear()
            label_cache[sample_id] = np.asarray(
                Image.open(args.dataset_root / "test" / "label" / sample_id).convert("RGB"))
        y, x = int(rec["y"]), int(rec["x"])
        target = label_cache[sample_id][y:y + w, x:x + w]
        pred = np.asarray(Image.open(resolve(rec["prediction_path"], args.prediction_dir)).convert("RGB"))
        if pred.shape != target.shape:
            raise ValueError(f"Shape mismatch for {sample_id} y={y} x={x}: {pred.shape} vs {target.shape}")
        row = {"sample_id": sample_id, "y": y, "x": x}
        for marker in MARKER_ORDER:
            c = HEMIT_CHANNELS[marker]
            for key, value in channel_metrics(target[..., c], pred[..., c], args.ssim_data_range).items():
                row[f"{key}_{marker}"] = value
        rows.append(row)

    with open(output_dir / "hemit_window_metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary: dict[str, object] = {
        "num_windows": len(rows),
        "num_tiles": len({r["sample_id"] for r in rows}),
        "channel_planes": HEMIT_CHANNELS,
        "ssim_data_range": args.ssim_data_range,
    }
    for key in ("ssim", "r", "psnr"):
        per_marker = {}
        for marker in MARKER_ORDER:
            values = np.array([r[f"{key}_{marker}"] for r in rows], dtype=np.float64)
            finite = np.isfinite(values)
            per_marker[marker] = float(values[finite].mean()) if finite.any() else float("nan")
            if (~finite).any():
                summary[f"{key}_{marker}_skipped_windows"] = int((~finite).sum())
        per_marker["Avg"] = float(np.mean([per_marker[m] for m in MARKER_ORDER]))
        summary[key] = per_marker
    (output_dir / "hemit_metrics_summary.json").write_text(json.dumps(summary, indent=2))

    header = "          " + "".join(f"{m:>8}" for m in MARKER_ORDER + ["Avg"])
    print(header)
    for key, label in (("ssim", "SSIM"), ("r", "R"), ("psnr", "PSNR")):
        print(f"{label:<10}" + "".join(f"{summary[key][m]:>8.3f}" for m in MARKER_ORDER + ["Avg"]))


if __name__ == "__main__":
    main()
