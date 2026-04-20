#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
02_make_gt_jsonl.py (labels/*.txt 対応版)

- Read split list (train/eval)
- Read YOLO label txt made by 01:
    outputs/yolo/<split>/labels/<stem>.txt
  each line: cls cx cy w h  (normalized, 0-1)
- Reconstruct absolute boxes using image W,H
- Generate one sample per direction (left/right/up/down): total 4 per image
- Output LLaVA-style JSONL with strict JSON answers in Japanese:
    {"exist":"はい/いいえ","dx":float,"dy":float,"movable":"はい/いいえ"}
- Save:
    outputs/datasets/train.jsonl  (expected 250*4=1000)
    outputs/datasets/eval.jsonl   (expected  50*4=200)
  plus debug CSV summary.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CLS_PEG = 0
CLS_ORANGE = 1
CLS_GREEN = 2

DIRECTIONS = ["left", "right", "up", "down"]


@dataclass
class Box:
    cls_id: int
    conf: float
    xyxy: Tuple[float, float, float, float]       # abs px
    xywh: Tuple[float, float, float, float]       # abs px (cx,cy,w,h)
    xywh_norm: Tuple[float, float, float, float]  # norm
    center: Tuple[float, float]                   # abs px (cx,cy)


def _repo_paths() -> Tuple[Path, Path]:
    ytv_root = Path(__file__).resolve().parents[1]   # .../yolo_to_vila
    peg_root = ytv_root.parent                       # .../peg_vlm
    return ytv_root, peg_root


def _to_wsl_path_if_windows(p: str) -> str:
    s = p.strip().strip('"').strip("'")
    if not s:
        return s
    if len(s) >= 2 and s[1] == ":":
        drive = s[0].lower()
        rest = s[2:].lstrip("\\/").replace("\\", "/")
        return f"/mnt/{drive}/{rest}"
    return s


def read_split_list(split_file: Path) -> List[Path]:
    if not split_file.exists():
        raise FileNotFoundError(f"split file not found: {split_file}")

    paths: List[Path] = []
    for line in split_file.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        line = _to_wsl_path_if_windows(line)
        p = Path(line)
        if p.suffix.lower() in IMG_EXTS:
            paths.append(p)

    if not paths:
        raise RuntimeError(f"No images found in split file: {split_file}")
    return paths


def xywhn_to_boxes(lines: List[str], img_w: int, img_h: int) -> List[Box]:
    dets: List[Box] = []
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        parts = ln.split()
        if len(parts) < 5:
            continue

        cls_id = int(float(parts[0]))
        cxn = float(parts[1]); cyn = float(parts[2]); wn = float(parts[3]); hn = float(parts[4])

        cx = cxn * img_w
        cy = cyn * img_h
        w = wn * img_w
        h = hn * img_h

        x1 = cx - w / 2.0
        y1 = cy - h / 2.0
        x2 = cx + w / 2.0
        y2 = cy + h / 2.0

        dets.append(
            Box(
                cls_id=cls_id,
                conf=1.0,  # txtにはconfが無いのでダミー
                xyxy=(x1, y1, x2, y2),
                xywh=(cx, cy, w, h),
                xywh_norm=(cxn, cyn, wn, hn),
                center=(cx, cy),
            )
        )
    return dets


def load_yolo_label_txt(txt_path: Path, img_path: Path) -> List[Box]:
    if not txt_path.exists():
        raise FileNotFoundError(f"label txt not found: {txt_path}")

    with Image.open(img_path) as im:
        w, h = im.size

    lines = txt_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    return xywhn_to_boxes(lines, w, h)


def point_in_xyxy(pt: Tuple[float, float], xyxy: Tuple[float, float, float, float]) -> bool:
    x, y = pt
    x1, y1, x2, y2 = xyxy
    return (x1 <= x <= x2) and (y1 <= y <= y2)


def euclid(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def pick_orange(dets: List[Box]) -> Optional[Box]:
    oranges = [d for d in dets if d.cls_id == CLS_ORANGE]
    if not oranges:
        return None
    # confが無いので、面積優先→中心座標でタイブレーク（決定的）
    oranges.sort(key=lambda x: (-(x.xywh[2] * x.xywh[3]), x.center[0], x.center[1]))
    return oranges[0]


def format_yolo_lines(dets: List[Box]) -> str:
    """Prompt format: 3 columns per line: cls cx_px cy_px (pixel center). Keep ALL detections."""
    lines = []
    for d in dets:
        cx_px, cy_px = d.center  # abs px
        lines.append(f"{d.cls_id} {cx_px:.3f} {cy_px:.3f}")
    return "\n".join(lines)


def direction_filter(peg_center: Tuple[float, float], orange_center: Tuple[float, float], direction: str) -> bool:
    px, py = peg_center
    ox, oy = orange_center
    if direction == "left":
        return px < ox
    if direction == "right":
        return px > ox
    if direction == "up":
        return py < oy
    if direction == "down":
        return py > oy
    raise ValueError(direction)


def choose_target_peg(
    pegs: List[Box],
    orange: Box,
    greens: List[Box],
    direction: str,
) -> Tuple[str, float, float, str]:
    """
    Returns: exist ("はい"/"いいえ"), dx, dy, movable ("はい"/"いいえ")
    """
    oc = orange.center

    # Exclude peg overlapped with orange: peg center inside orange bbox
    pegs_valid = [p for p in pegs if not point_in_xyxy(p.center, orange.xyxy)]

    # Direction subset
    cand = [p for p in pegs_valid if direction_filter(p.center, oc, direction)]

    if not cand:
        return "いいえ", 0.0, 0.0, "いいえ"

    # nearest with deterministic tie-break: (dist, peg_cx, peg_cy)
    cand.sort(key=lambda p: (euclid(p.center, oc), p.center[0], p.center[1]))
    target = cand[0]

    dx = target.center[0] - oc[0]
    dy = target.center[1] - oc[1]

    # movable: if target peg center lies inside any green bbox => not movable
    occupied = any(point_in_xyxy(target.center, g.xyxy) for g in greens)
    movable = "いいえ" if occupied else "はい"

    return "はい", float(dx), float(dy), movable


def make_prompt(direction: str, yolo_lines: str) -> str:
    dir_jp = {"left": "左", "right": "右", "up": "上", "down": "下"}[direction]

    return (
        "<image>\n"
        "あなたはペグボード画像を理解するアシスタントです。\n"
        "以下は YOLO の検出結果です（1行= [class_id cx_px cy_px]、ピクセル座標、3列）。\n"
        "cx_px, cy_px は BBox 中心座標（px）です。\n"
        "class_id は 0=peg, 1=block_orange, 2=block_green です。\n"
        "\n"
        f"{yolo_lines}\n"
        "\n"
        f"質問：オレンジのブロックから見て「{dir_jp}（direction={direction}）」方向について答えてください。\n"
        "1) その方向に peg が存在しますか？（はい/いいえ）\n"
        "2) 存在する場合、最も近い peg の位置をオレンジからの相対差(dx,dy) [pixel]で答えてください。\n"
        "3) その peg にオレンジのブロックを移動できますか？（はい/いいえ）\n"
        "\n"
        "次の strict JSON 形式でのみ回答してください：\n"
        '{"exist":"はい/いいえ","dx":float,"dy":float,"movable":"はい/いいえ"}\n'
        "exist==\"いいえ\" のときは dx=0, dy=0, movable=\"いいえ\" としてください。"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=str, default="train", choices=["train", "eval"])
    ap.add_argument(
        "--split-file", type=str, default="",
        help="Optional explicit split file path. Default: yolo_to_vila/splits/<split>.txt"
    )
    ap.add_argument(
        "--labels-dir", type=str, default="",
        help="Optional YOLO label txt dir. Default: yolo_to_vila/outputs/yolo/<split>/labels"
    )
    ap.add_argument(
        "--out-jsonl", type=str, default="",
        help="Optional output jsonl path. Default: yolo_to_vila/outputs/datasets/<split>.jsonl"
    )
    args = ap.parse_args()

    ytv_root, _ = _repo_paths()

    split_file = Path(_to_wsl_path_if_windows(args.split_file)) if args.split_file else (ytv_root / "splits" / f"{args.split}.txt")
    labels_dir = Path(_to_wsl_path_if_windows(args.labels_dir)) if args.labels_dir else (ytv_root / "outputs" / "yolo" / args.split / "labels")

    out_dir = ytv_root / "outputs" / "datasets"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = Path(_to_wsl_path_if_windows(args.out_jsonl)) if args.out_jsonl else (out_dir / f"{args.split}.jsonl")

    img_paths = read_split_list(split_file)

    rows_csv = out_dir / f"{args.split}_gt_summary.csv"
    skipped_imgs = 0
    total_samples = 0

    with out_jsonl.open("w", encoding="utf-8") as f_jsonl, rows_csv.open("w", newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(
            f_csv,
            fieldnames=[
                "image", "direction",
                "exist_gt", "dx_gt", "dy_gt", "movable_gt",
                "n_det", "n_pegs", "n_orange", "n_green",
                "skipped_reason",
            ],
        )
        writer.writeheader()

        for img_path in img_paths:
            stem = img_path.stem
            label_txt = labels_dir / f"{stem}.txt"

            try:
                dets = load_yolo_label_txt(label_txt, img_path)
            except Exception as e:
                skipped_imgs += 1
                for d in DIRECTIONS:
                    writer.writerow({
                        "image": str(img_path),
                        "direction": d,
                        "exist_gt": "", "dx_gt": "", "dy_gt": "", "movable_gt": "",
                        "n_det": "", "n_pegs": "", "n_orange": "", "n_green": "",
                        "skipped_reason": f"missing_or_bad_label_txt:{e}",
                    })
                continue

            n_det = len(dets)
            pegs = [d for d in dets if d.cls_id == CLS_PEG]
            greens = [d for d in dets if d.cls_id == CLS_GREEN]
            oranges = [d for d in dets if d.cls_id == CLS_ORANGE]
            orange = pick_orange(dets)

            if orange is None:
                skipped_imgs += 1
                for d in DIRECTIONS:
                    writer.writerow({
                        "image": str(img_path),
                        "direction": d,
                        "exist_gt": "", "dx_gt": "", "dy_gt": "", "movable_gt": "",
                        "n_det": n_det, "n_pegs": len(pegs), "n_orange": len(oranges), "n_green": len(greens),
                        "skipped_reason": "no_orange_detected",
                    })
                continue

            yolo_lines = format_yolo_lines(dets)

            for direction in DIRECTIONS:
                exist, dx, dy, movable = choose_target_peg(
                    pegs=pegs, orange=orange, greens=greens, direction=direction
                )

                prompt = make_prompt(direction, yolo_lines)
                answer = json.dumps({"exist": exist, "dx": dx, "dy": dy, "movable": movable}, ensure_ascii=False)

                sample = {
                    "id": f"{stem}_{direction}",
                    "image": str(img_path),
                    "direction": direction,
                    "conversations": [
                        {"from": "human", "value": prompt},
                        {"from": "gpt", "value": answer},
                    ],
                    "gt": {"exist": exist, "dx": dx, "dy": dy, "movable": movable},
                }

                f_jsonl.write(json.dumps(sample, ensure_ascii=False) + "\n")
                total_samples += 1

                writer.writerow({
                    "image": str(img_path),
                    "direction": direction,
                    "exist_gt": exist,
                    "dx_gt": dx,
                    "dy_gt": dy,
                    "movable_gt": movable,
                    "n_det": n_det,
                    "n_pegs": len(pegs),
                    "n_orange": len(oranges),
                    "n_green": len(greens),
                    "skipped_reason": "",
                })

    print("OK")
    print("split       :", args.split)
    print("split_keep  :", split_file)
    print("labels_dir  :", labels_dir)
    print("out_jsonl   :", out_jsonl)
    print("summary_csv :", rows_csv)
    print("samples     :", total_samples)
    print("skipped_imgs:", skipped_imgs)


if __name__ == "__main__":
    main()
