#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
01_detect_yolo_and_annotate.py
- splits/<split>.txt に列挙された画像を YOLO(best.pt) で推論
- outputs/yolo/<split>/labels に YOLOラベルtxtを書き出し（cls x y w h, 正規化, confなし）
- outputs/yolo/<split>/annotated に描画画像を保存（確認用）
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
from PIL import Image

from ultralytics import YOLO

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def save_yolo_label_txt(result, out_txt: Path) -> None:
    """Write: cls x y w h (all normalized). If no detections -> create empty file."""
    out_txt.parent.mkdir(parents=True, exist_ok=True)

    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        out_txt.write_text("", encoding="utf-8")
        return

    cls = boxes.cls.detach().cpu().numpy().astype(int)         # (N,)
    xywhn = boxes.xywhn.detach().cpu().numpy().astype(float)   # (N,4) normalized

    lines = []
    for c, (x, y, w, h) in zip(cls, xywhn):
        lines.append(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
    out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_annotated_image(result, out_img: Path) -> None:
    out_img.parent.mkdir(parents=True, exist_ok=True)
    arr = result.plot()  # numpy array (BGR)
    if arr is None:
        return
    arr = np.asarray(arr)
    if arr.ndim == 3 and arr.shape[2] == 3:
        arr = arr[:, :, ::-1]  # BGR -> RGB
    Image.fromarray(arr).save(out_img)


def read_split_list(split_file: Path) -> list[Path]:
    if not split_file.exists():
        raise FileNotFoundError(f"split file not found: {split_file}")

    paths: list[Path] = []
    for line in split_file.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        p = Path(line)
        if p.suffix.lower() in IMG_EXTS:
            paths.append(p)

    if not paths:
        raise RuntimeError(f"No images found in split file: {split_file}")
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=str, default="train", choices=["train", "eval"])
    ap.add_argument("--weights", type=str, default="yolo/yolo_peg_dataset/finetune_yolo11n/weights/best.pt")
    ap.add_argument("--conf", type=float, default=0.10)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", type=str, default="0")  # "0" or "cpu"
    ap.add_argument("--out_dir", type=str, default="yolo_to_vila/outputs/yolo")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[2]  # peg_vlm
    ytv_root = root / "yolo_to_vila"

    split_file = ytv_root / "splits" / f"{args.split}.txt"
    weights = (root / args.weights).resolve()
    out_dir = (root / args.out_dir).resolve()

    labels_dir = out_dir / args.split / "labels"
    ann_dir = out_dir / args.split / "annotated"
    labels_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    if not weights.exists():
        raise FileNotFoundError(f"weights not found: {weights}")

    img_paths = read_split_list(split_file)

    model = YOLO(str(weights))

    for i, img_path in enumerate(img_paths, 1):
        results = model.predict(
            source=str(img_path),
            conf=args.conf,
            imgsz=args.imgsz,
            device=args.device,
            verbose=False,
        )
        r = results[0]
        stem = img_path.stem

        out_txt = labels_dir / f"{stem}.txt"
        out_img = ann_dir / f"{stem}.png"

        save_yolo_label_txt(r, out_txt)
        save_annotated_image(r, out_img)

        if i % 20 == 0:
            print(f"[YOLO:{args.split}] {i}/{len(img_paths)} done")

    print("OK")
    print("split    :", args.split)
    print("labels   :", labels_dir)
    print("annotated:", ann_dir)


if __name__ == "__main__":
    main()
