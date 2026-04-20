#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
04_eval_end2end.py  (UID完全削除版)

Evaluate end-to-end predictions JSONL produced by 03_run_end2end_eval.py
(also works for 03_run_vila_on_jsonl.py outputs)

Inputs:
- --pred-jsonl : preds jsonl (must contain id, image, direction, condition, pred_json or ok_json)
                end2end version may contain yolo_sec/prompt_sec/vila_sec/total_sec
- --gt-jsonl   : GT jsonl produced by 02_make_eval_gt_jsonl.py (extended)
                must contain per-sample gt (exist/dx/dy/movable),
                and must contain GT target UID to locate GT target peg bbox:
                  - top-level "gt_target_uid" OR gt_rec["gt"]["target_uid"]
- --image-folder : folder containing images (for W,H + to locate basename images)
- --labels-dir   : YOLO label txt directory (normalized cls cx cy w h), used to reconstruct peg bboxes
- --out-dir      : output directory

Metrics (per condition):
- Parse success rate
- Q1 Acc: exist yes/no
- Q2 (NO UID metrics):
    - In-BBox Acc: predicted point (orange + pred_dx/dy) inside GT target-peg bbox
                   (requires gt_target_uid + labels + image size)
    - Pixel error distribution (px): ||(dx,dy)_pred - (dx,dy)_gt||
        mean / median(p50) / p90 / p95 / max   (only when GT exist=="はい")
    - dx MAE, dy MAE (only when GT exist=="はい")
- Q3 Acc: movable yes/no
- Conditional:
    - P(Q2|Q1): Q2 correctness uses In-BBox if computable;
               else (GT exist=="いいえ" and pred exist=="いいえ") => correct;
               else undefined (excluded from denom)
    - P(Q3|Q1,Q2): same Q2 definition above
- Violations:
    - pred exist=="いいえ" but dx/dy nonzero
    - pred exist=="いいえ" but movable=="はい"
    - direction sign mismatch (for GT exist=="はい" & pred dx/dy exists)
- Latency:
    - prefer total_sec, else latency_sec, else time_sec
    - mean/p50/p90/p95
    - also report mean yolo_sec/vila_sec if present

Outputs:
- <out-dir>/report_eval.csv
- <out-dir>/report_eval.md
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from PIL import Image


# -------------------------
# JSONL utilities
# -------------------------
def iter_jsonl(p: Path) -> Iterable[Dict[str, Any]]:
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def write_text(p: Path, s: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(s, encoding="utf-8")


def write_csv(p: Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


# -------------------------
# Normalization
# -------------------------
def norm_yesno_ja(x: Any) -> Optional[str]:
    if x is None:
        return None
    if isinstance(x, str):
        s = x.strip()
        if s in ("はい", "いいえ"):
            return s
        sl = s.lower()
        if sl in ("yes", "true"):
            return "はい"
        if sl in ("no", "false"):
            return "いいえ"
    return None


def safe_float(x: Any) -> Optional[float]:
    try:
        if x is None:
            return None
        return float(x)
    except Exception:
        return None


def safe_int(x: Any) -> Optional[int]:
    try:
        if x is None:
            return None
        if isinstance(x, bool):
            return int(x)
        if isinstance(x, int):
            return int(x)
        if isinstance(x, float):
            return int(x)
        if isinstance(x, str):
            s = x.strip()
            if s == "":
                return None
            return int(float(s))
        return int(x)
    except Exception:
        return None


def direction_consistent(dx: float, dy: float, direction: str) -> bool:
    if direction == "left":
        return dx < 0
    if direction == "right":
        return dx > 0
    if direction == "up":
        return dy < 0
    if direction == "down":
        return dy > 0
    return True


# -------------------------
# Stats helpers
# -------------------------
def percentile(vals: List[float], q: float) -> float:
    """q in [0,1]"""
    if not vals:
        return float("nan")
    vs = sorted(vals)
    if len(vs) == 1:
        return vs[0]
    pos = q * (len(vs) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return vs[lo]
    w = pos - lo
    return vs[lo] * (1 - w) + vs[hi] * w


def mean_list(vals: List[float]) -> float:
    return (sum(vals) / len(vals)) if vals else float("nan")


def acc(num: int, den: int) -> float:
    return (num / den) if den > 0 else float("nan")


def format_pct(x: float) -> str:
    if math.isnan(x):
        return "-"
    return f"{100.0*x:.2f}%"


def format_f(x: float, nd: int = 3) -> str:
    if math.isnan(x):
        return "-"
    return f"{x:.{nd}f}"


# -------------------------
# Labels parsing (to get GT target-peg bbox)
# -------------------------
CLS_PEG = 0
CLS_ORANGE = 1
CLS_GREEN = 2


@dataclass
class Box:
    cls_id: int
    xyxy: Tuple[float, float, float, float]  # abs px
    center: Tuple[float, float]              # abs px
    area: float


def load_image_size(image_folder: Path, image_field: str) -> Tuple[int, int, Path]:
    p = Path(image_field)
    if p.is_absolute() and p.exists():
        img_path = p
    else:
        img_path = image_folder / p.name
    with Image.open(img_path) as im:
        w, h = im.size
    return w, h, img_path


def load_label_txt(labels_dir: Path, image_field: str) -> List[str]:
    stem = Path(image_field).stem
    txt_path = labels_dir / f"{stem}.txt"
    if not txt_path.exists():
        raise FileNotFoundError(f"label txt not found: {txt_path}")
    return txt_path.read_text(encoding="utf-8", errors="ignore").splitlines()


def xywhn_to_boxes(lines: List[str], img_w: int, img_h: int) -> List[Box]:
    out: List[Box] = []
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        parts = ln.split()
        if len(parts) < 5:
            continue
        try:
            cid = int(float(parts[0]))
            cxn = float(parts[1]); cyn = float(parts[2]); wn = float(parts[3]); hn = float(parts[4])
        except Exception:
            continue

        cx = cxn * img_w
        cy = cyn * img_h
        w = wn * img_w
        h = hn * img_h

        x1 = cx - w / 2.0
        y1 = cy - h / 2.0
        x2 = cx + w / 2.0
        y2 = cy + h / 2.0

        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        out.append(Box(cls_id=cid, xyxy=(x1, y1, x2, y2), center=(cx, cy), area=area))
    return out


def point_in_xyxy(pt: Tuple[float, float], xyxy: Tuple[float, float, float, float]) -> bool:
    x, y = pt
    x1, y1, x2, y2 = xyxy
    return (x1 <= x <= x2) and (y1 <= y <= y2)


def pick_orange(dets: List[Box]) -> Optional[Box]:
    oranges = [d for d in dets if d.cls_id == CLS_ORANGE]
    if not oranges:
        return None
    oranges.sort(key=lambda b: (-b.area, b.center[0], b.center[1]))
    return oranges[0]


def build_peg_uid_list(dets: List[Box], orange: Box) -> List[Box]:
    pegs = [d for d in dets if d.cls_id == CLS_PEG]
    # Exclude peg whose center lies inside orange bbox (same as your 02)
    pegs_valid = [p for p in pegs if not point_in_xyxy(p.center, orange.xyxy)]
    # UID: sort by (cx, cy)
    pegs_valid.sort(key=lambda b: (b.center[0], b.center[1]))
    return pegs_valid


# -------------------------
# Aggregation
# -------------------------
@dataclass
class Counts:
    n_pred: int = 0
    n_gt: int = 0
    skipped_no_gt: int = 0

    n_parse: int = 0

    q1_total: int = 0
    q1_correct: int = 0

    q3_total: int = 0
    q3_correct: int = 0

    # Q2 In-BBox
    q2_in_bbox_total: int = 0
    q2_in_bbox_correct: int = 0

    # Q2 pixel error distribution (dx/dy vs GT) only when GT exist==はい
    q2_err_vals: List[float] = None  # type: ignore
    q2_dx_mae_vals: List[float] = None  # type: ignore
    q2_dy_mae_vals: List[float] = None  # type: ignore

    # conditional (Q2 uses In-BBox if computable; else trivial no/no; else undefined)
    cond_q2_den: int = 0
    cond_q2_num: int = 0
    cond_q3_den: int = 0
    cond_q3_num: int = 0

    # violations
    vio_q1_no_but_dxdy: int = 0
    vio_q1_no_but_movable_yes: int = 0
    vio_dir_mismatch_q2: int = 0
    vio_dir_mismatch_den: int = 0

    # latency lists
    lat_vals: List[float] = None  # type: ignore
    yolo_vals: List[float] = None  # type: ignore
    vila_vals: List[float] = None  # type: ignore

    def __post_init__(self):
        self.q2_err_vals = []
        self.q2_dx_mae_vals = []
        self.q2_dy_mae_vals = []
        self.lat_vals = []
        self.yolo_vals = []
        self.vila_vals = []


def get_gt_from_record(gt_rec: Dict[str, Any]) -> Tuple[Optional[str], Optional[float], Optional[float], Optional[str], Optional[int]]:
    """
    Returns normalized:
      gt_exist, gt_dx, gt_dy, gt_movable, gt_target_uid

    NOTE:
      We still need gt_target_uid internally to locate the GT target peg bbox
      for the In-BBox metric, but we DO NOT compute/report any UID accuracy.
    """
    gt = gt_rec.get("gt")
    if not isinstance(gt, dict):
        gt = {}

    gt_exist = norm_yesno_ja(gt.get("exist"))
    gt_dx = safe_float(gt.get("dx"))
    gt_dy = safe_float(gt.get("dy"))
    gt_mov = norm_yesno_ja(gt.get("movable"))

    gt_uid = None
    if "gt_target_uid" in gt_rec:
        gt_uid = safe_int(gt_rec.get("gt_target_uid"))
    if gt_uid is None:
        gt_uid = safe_int(gt.get("target_uid"))

    return gt_exist, gt_dx, gt_dy, gt_mov, gt_uid


def get_pred_from_record(pred_rec: Dict[str, Any]) -> Tuple[Optional[str], Optional[float], Optional[float], Optional[str], bool]:
    """
    Returns:
      pred_exist, pred_dx, pred_dy, pred_movable, parse_ok
    """
    pred_json = pred_rec.get("pred_json")
    ok_flag = bool(pred_rec.get("ok_json") is True)

    if not isinstance(pred_json, dict):
        return None, None, None, None, False

    pred_exist = norm_yesno_ja(pred_json.get("exist"))
    pred_dx = safe_float(pred_json.get("dx"))
    pred_dy = safe_float(pred_json.get("dy"))
    pred_mov = norm_yesno_ja(pred_json.get("movable"))

    # parse_ok: require exist + movable at least. dx/dy required only when exist==はい
    parse_ok = ok_flag and (pred_exist in ("はい", "いいえ")) and (pred_mov in ("はい", "いいえ"))
    if pred_exist == "はい":
        parse_ok = parse_ok and (pred_dx is not None) and (pred_dy is not None)

    return pred_exist, pred_dx, pred_dy, pred_mov, parse_ok


def get_latency(pred_rec: Dict[str, Any]) -> Optional[float]:
    # end-to-end should be total_sec (03_run_end2end_eval.py)
    for k in ("total_sec", "latency_sec", "time_sec"):
        v = pred_rec.get(k)
        if isinstance(v, (int, float)):
            return float(v)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-jsonl", type=str, required=True)
    ap.add_argument("--gt-jsonl", type=str, required=True)
    ap.add_argument("--image-folder", type=str, required=True)
    ap.add_argument("--labels-dir", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--main-condition", type=str, default="full_bbox",
                    help="Condition name used in report sections (e.g., full_bbox or full_bbox_end2end)")
    args = ap.parse_args()

    pred_path = Path(args.pred_jsonl)
    gt_path = Path(args.gt_jsonl)
    image_folder = Path(args.image_folder)
    labels_dir = Path(args.labels_dir)
    out_dir = Path(args.out_dir)

    assert pred_path.exists(), f"pred-jsonl not found: {pred_path}"
    assert gt_path.exists(), f"gt-jsonl not found: {gt_path}"
    assert image_folder.exists(), f"image-folder not found: {image_folder}"
    assert labels_dir.exists(), f"labels-dir not found: {labels_dir}"

    # index GT by id
    gt_by_id: Dict[str, Dict[str, Any]] = {}
    for g in iter_jsonl(gt_path):
        gid = g.get("id")
        if isinstance(gid, str) and gid:
            gt_by_id[gid] = g

    # aggregate per condition
    agg: Dict[str, Counts] = {}

    def C(cond: str) -> Counts:
        if cond not in agg:
            agg[cond] = Counts()
        return agg[cond]

    # iterate preds
    for p in iter_jsonl(pred_path):
        cond = str(p.get("condition", "")).strip() or "unknown"
        c = C(cond)
        c.n_pred += 1

        # latency
        lat = get_latency(p)
        if lat is not None:
            c.lat_vals.append(lat)
        yv = p.get("yolo_sec")
        if isinstance(yv, (int, float)):
            c.yolo_vals.append(float(yv))
        vv = p.get("vila_sec")
        if isinstance(vv, (int, float)):
            c.vila_vals.append(float(vv))

        sid = p.get("id")
        if not isinstance(sid, str) or sid not in gt_by_id:
            c.skipped_no_gt += 1
            continue

        gt_rec = gt_by_id[sid]
        c.n_gt += 1

        gt_exist, gt_dx, gt_dy, gt_mov, gt_uid = get_gt_from_record(gt_rec)
        pred_exist, pred_dx, pred_dy, pred_mov, parse_ok = get_pred_from_record(p)

        if parse_ok:
            c.n_parse += 1

        direction = str(p.get("direction") or gt_rec.get("direction") or "").strip()
        image_field = str(p.get("image") or gt_rec.get("image") or "").strip()

        # Q1 acc
        if gt_exist is not None and pred_exist is not None:
            c.q1_total += 1
            if gt_exist == pred_exist:
                c.q1_correct += 1

        # Q3 acc
        if gt_mov is not None and pred_mov is not None:
            c.q3_total += 1
            if gt_mov == pred_mov:
                c.q3_correct += 1

        # violations for exist==いいえ rule
        if pred_exist == "いいえ":
            if (pred_dx is not None and pred_dy is not None) and (abs(pred_dx) > 1e-9 or abs(pred_dy) > 1e-9):
                c.vio_q1_no_but_dxdy += 1
            if pred_mov == "はい":
                c.vio_q1_no_but_movable_yes += 1

        # Q2 pixel error distribution (dx/dy vs GT) only when GT exist==はい and both dx/dy present
        if gt_exist == "はい" and (gt_dx is not None) and (gt_dy is not None) and (pred_dx is not None) and (pred_dy is not None):
            err = math.hypot(pred_dx - gt_dx, pred_dy - gt_dy)
            c.q2_err_vals.append(float(err))
            c.q2_dx_mae_vals.append(abs(pred_dx - gt_dx))
            c.q2_dy_mae_vals.append(abs(pred_dy - gt_dy))

            # direction sign sanity check
            c.vio_dir_mismatch_den += 1
            if not direction_consistent(pred_dx, pred_dy, direction):
                c.vio_dir_mismatch_q2 += 1

        # Q2 In-BBox (requires GT target uid, labels, and pred dx/dy)
        q2_in_bbox_ok: Optional[bool] = None
        if gt_exist == "はい" and (gt_uid is not None) and (pred_dx is not None) and (pred_dy is not None) and image_field:
            try:
                W, H, _img_path = load_image_size(image_folder, image_field)
                lines = load_label_txt(labels_dir, image_field)
                dets = xywhn_to_boxes(lines, W, H)
                orange = pick_orange(dets)
                if orange is not None:
                    pegs_uid = build_peg_uid_list(dets, orange)
                    if 0 <= gt_uid < len(pegs_uid):
                        target = pegs_uid[gt_uid]
                        ox, oy = orange.center
                        px = ox + pred_dx
                        py = oy + pred_dy
                        inside = point_in_xyxy((px, py), target.xyxy)
                        q2_in_bbox_ok = bool(inside)
                        c.q2_in_bbox_total += 1
                        if inside:
                            c.q2_in_bbox_correct += 1
            except Exception:
                q2_in_bbox_ok = None

        # conditional metrics
        q1_is_correct = (gt_exist is not None and pred_exist is not None and gt_exist == pred_exist)

        # Q2 definition for conditional:
        # - if GT no and pred no => correct (trivial)
        # - elif in-bbox computable => use it
        # - else => undefined (excluded)
        q2_defined = False
        q2_is_correct = False
        if gt_exist == "いいえ" and pred_exist == "いいえ":
            q2_defined = True
            q2_is_correct = True
        elif q2_in_bbox_ok is not None:
            q2_defined = True
            q2_is_correct = q2_in_bbox_ok

        q3_is_correct = (gt_mov is not None and pred_mov is not None and gt_mov == pred_mov)

        if q1_is_correct and q2_defined:
            c.cond_q2_den += 1
            if q2_is_correct:
                c.cond_q2_num += 1
                c.cond_q3_den += 1
                if q3_is_correct:
                    c.cond_q3_num += 1

    # -------------------------
    # Reports
    # -------------------------
    rows: List[Dict[str, Any]] = []
    for cond, c in sorted(agg.items(), key=lambda x: x[0]):
        row = {
            "condition": cond,
            "N_pred": c.n_pred,
            "N_gt": c.n_gt,
            "skipped_no_gt": c.skipped_no_gt,
            "parse_rate": acc(c.n_parse, c.n_gt if c.n_gt > 0 else c.n_pred),

            "Q1_acc": acc(c.q1_correct, c.q1_total),

            "Q2_in_bbox_acc": acc(c.q2_in_bbox_correct, c.q2_in_bbox_total),

            "Q2_err_mean_px": mean_list(c.q2_err_vals),
            "Q2_err_p50_px": percentile(c.q2_err_vals, 0.50),
            "Q2_err_p90_px": percentile(c.q2_err_vals, 0.90),
            "Q2_err_p95_px": percentile(c.q2_err_vals, 0.95),
            "Q2_err_max_px": (max(c.q2_err_vals) if c.q2_err_vals else float("nan")),

            "Q2_dx_mae": mean_list(c.q2_dx_mae_vals),
            "Q2_dy_mae": mean_list(c.q2_dy_mae_vals),

            "Q3_acc": acc(c.q3_correct, c.q3_total),

            "P(Q2|Q1)": acc(c.cond_q2_num, c.cond_q2_den),
            "P(Q3|Q1,Q2)": acc(c.cond_q3_num, c.cond_q3_den),

            "vio_exist_no_but_dxdy": acc(c.vio_q1_no_but_dxdy, c.n_gt if c.n_gt > 0 else c.n_pred),
            "vio_exist_no_but_movable_yes": acc(c.vio_q1_no_but_movable_yes, c.n_gt if c.n_gt > 0 else c.n_pred),
            "vio_q2_dir_mismatch": acc(c.vio_dir_mismatch_q2, c.vio_dir_mismatch_den),

            "lat_mean_sec": mean_list(c.lat_vals),
            "lat_p50_sec": percentile(c.lat_vals, 0.50),
            "lat_p90_sec": percentile(c.lat_vals, 0.90),
            "lat_p95_sec": percentile(c.lat_vals, 0.95),

            "yolo_mean_sec": mean_list(c.yolo_vals),
            "vila_mean_sec": mean_list(c.vila_vals),
        }
        rows.append(row)

    csv_fields = [
        "condition", "N_pred", "N_gt", "skipped_no_gt",
        "parse_rate", "Q1_acc",
        "Q2_in_bbox_acc",
        "Q2_err_mean_px", "Q2_err_p50_px", "Q2_err_p90_px", "Q2_err_p95_px", "Q2_err_max_px",
        "Q2_dx_mae", "Q2_dy_mae",
        "Q3_acc", "P(Q2|Q1)", "P(Q3|Q1,Q2)",
        "vio_exist_no_but_dxdy", "vio_exist_no_but_movable_yes", "vio_q2_dir_mismatch",
        "lat_mean_sec", "lat_p50_sec", "lat_p90_sec", "lat_p95_sec",
        "yolo_mean_sec", "vila_mean_sec",
    ]

    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "report_eval.csv", rows, csv_fields)

    # Markdown report
    md: List[str] = []
    md.append("# Evaluation report (end2end; UID removed; Q2=In-BBox)\n\n")
    md.append(f"- pred: `{pred_path}`\n")
    md.append(f"- gt  : `{gt_path}`\n")
    md.append(f"- image_folder: `{image_folder}`\n")
    md.append(f"- labels_dir  : `{labels_dir}`\n")
    md.append(f"- main_condition: `{args.main_condition}`\n\n")

    md.append("## 1. Condition-wise summary\n\n")
    md.append(
        "| condition | N_pred | N_gt | parse | Q1 Acc | Q2 In-BBox Acc | "
        "Q2 err mean | p50 | p90 | p95 | max | dxMAE | dyMAE | "
        "Q3 Acc | P(Q2|Q1) | P(Q3|Q1,Q2) | vio(dir mismatch) | "
        "lat mean | p50 | p90 | p95 | yolo mean | vila mean |\n"
    )
    md.append(
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    )

    for r in rows:
        md.append(
            f"| {r['condition']} | {r['N_pred']} | {r['N_gt']} | {format_pct(r['parse_rate'])} | "
            f"{format_pct(r['Q1_acc'])} | {format_pct(r['Q2_in_bbox_acc'])} | "
            f"{format_f(r['Q2_err_mean_px'],2)} | {format_f(r['Q2_err_p50_px'],2)} | {format_f(r['Q2_err_p90_px'],2)} | "
            f"{format_f(r['Q2_err_p95_px'],2)} | {format_f(r['Q2_err_max_px'],2)} | "
            f"{format_f(r['Q2_dx_mae'],2)} | {format_f(r['Q2_dy_mae'],2)} | "
            f"{format_pct(r['Q3_acc'])} | {format_pct(r['P(Q2|Q1)'])} | {format_pct(r['P(Q3|Q1,Q2)'])} | "
            f"{format_pct(r['vio_q2_dir_mismatch'])} | "
            f"{format_f(r['lat_mean_sec'],2)} | {format_f(r['lat_p50_sec'],2)} | {format_f(r['lat_p90_sec'],2)} | {format_f(r['lat_p95_sec'],2)} | "
            f"{format_f(r['yolo_mean_sec'],2)} | {format_f(r['vila_mean_sec'],2)} |\n"
        )

    write_text(out_dir / "report_eval.md", "".join(md))

    print("==== DONE ====")
    print(f"[out] {out_dir / 'report_eval.csv'}")
    print(f"[out] {out_dir / 'report_eval.md'}")


if __name__ == "__main__":
    main()
