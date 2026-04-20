#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
04_eval_movable_only.py

Evaluate MOVABLE-ONLY predictions JSONL produced by:
- 03_run_end2end_eval_movable_only.py

Inputs:
- --pred-jsonl : preds jsonl (must contain id, image, direction, condition, pred_json or ok_json)
                end2end version may contain yolo_sec/prompt_sec/vila_sec/total_sec
- --gt-jsonl   : GT jsonl produced by your 02 (must contain gt.movable at least)
- --out-dir    : output directory

Metrics (per condition):
- Parse success rate (movable only)
- Movable Acc (overall)
- Movable Acc by direction (left/right/up/down)
- Latency (prefer total_sec else latency_sec else time_sec):
    mean / p50 / p90 / p95
  plus mean yolo_sec/vila_sec if present

Outputs:
- <out-dir>/report_eval.csv
- <out-dir>/report_eval.md

Notes:
- NO image-folder / labels-dir required (movable-only does not use Q2 metrics).
- Robust to missing GT ids / missing fields.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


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
# Aggregation
# -------------------------
DIRECTIONS = ["left", "right", "up", "down"]


@dataclass
class Counts:
    n_pred: int = 0
    n_gt: int = 0
    skipped_no_gt: int = 0

    n_parse: int = 0

    movable_total: int = 0
    movable_correct: int = 0

    movable_total_by_dir: Dict[str, int] = None  # type: ignore
    movable_correct_by_dir: Dict[str, int] = None  # type: ignore

    lat_vals: List[float] = None  # type: ignore
    yolo_vals: List[float] = None  # type: ignore
    vila_vals: List[float] = None  # type: ignore

    def __post_init__(self):
        self.movable_total_by_dir = {d: 0 for d in DIRECTIONS}
        self.movable_correct_by_dir = {d: 0 for d in DIRECTIONS}
        self.lat_vals = []
        self.yolo_vals = []
        self.vila_vals = []


def get_gt_movable(gt_rec: Dict[str, Any]) -> Optional[str]:
    gt = gt_rec.get("gt")
    if not isinstance(gt, dict):
        gt = {}
    return norm_yesno_ja(gt.get("movable"))


def get_pred_movable(pred_rec: Dict[str, Any]) -> Tuple[Optional[str], bool]:
    pred_json = pred_rec.get("pred_json")
    ok_flag = bool(pred_rec.get("ok_json") is True)

    if not isinstance(pred_json, dict):
        return None, False

    pred_mov = norm_yesno_ja(pred_json.get("movable"))
    parse_ok = ok_flag and (pred_mov in ("はい", "いいえ"))
    return pred_mov, parse_ok


def get_latency(pred_rec: Dict[str, Any]) -> Optional[float]:
    for k in ("total_sec", "latency_sec", "time_sec"):
        v = pred_rec.get(k)
        if isinstance(v, (int, float)):
            return float(v)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-jsonl", type=str, required=True)
    ap.add_argument("--gt-jsonl", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    args = ap.parse_args()

    pred_path = Path(args.pred_jsonl)
    gt_path = Path(args.gt_jsonl)
    out_dir = Path(args.out_dir)

    assert pred_path.exists(), f"pred-jsonl not found: {pred_path}"
    assert gt_path.exists(), f"gt-jsonl not found: {gt_path}"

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

        gt_mov = get_gt_movable(gt_rec)
        pred_mov, parse_ok = get_pred_movable(p)

        if parse_ok:
            c.n_parse += 1

        direction = str(p.get("direction") or gt_rec.get("direction") or "").strip()
        if direction not in DIRECTIONS:
            direction = "unknown"

        # Movable accuracy
        if gt_mov is not None and pred_mov is not None:
            c.movable_total += 1
            if direction in DIRECTIONS:
                c.movable_total_by_dir[direction] += 1

            if gt_mov == pred_mov:
                c.movable_correct += 1
                if direction in DIRECTIONS:
                    c.movable_correct_by_dir[direction] += 1

    # -------------------------
    # Reports
    # -------------------------
    rows: List[Dict[str, Any]] = []
    for cond, c in sorted(agg.items(), key=lambda x: x[0]):
        row: Dict[str, Any] = {
            "condition": cond,
            "N_pred": c.n_pred,
            "N_gt": c.n_gt,
            "skipped_no_gt": c.skipped_no_gt,
            "parse_rate": acc(c.n_parse, c.n_gt if c.n_gt > 0 else c.n_pred),
            "movable_acc": acc(c.movable_correct, c.movable_total),
            "movable_acc_left": acc(c.movable_correct_by_dir["left"], c.movable_total_by_dir["left"]),
            "movable_acc_right": acc(c.movable_correct_by_dir["right"], c.movable_total_by_dir["right"]),
            "movable_acc_up": acc(c.movable_correct_by_dir["up"], c.movable_total_by_dir["up"]),
            "movable_acc_down": acc(c.movable_correct_by_dir["down"], c.movable_total_by_dir["down"]),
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
        "parse_rate",
        "movable_acc",
        "movable_acc_left", "movable_acc_right", "movable_acc_up", "movable_acc_down",
        "lat_mean_sec", "lat_p50_sec", "lat_p90_sec", "lat_p95_sec",
        "yolo_mean_sec", "vila_mean_sec",
    ]

    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "report_eval.csv", rows, csv_fields)

    # Markdown report
    md: List[str] = []
    md.append("# Evaluation report (movable-only)\n\n")
    md.append(f"- pred: `{pred_path}`\n")
    md.append(f"- gt  : `{gt_path}`\n\n")

    md.append("## 1. Condition-wise summary\n\n")
    md.append(
        "| condition | N_pred | N_gt | parse | movable Acc | left | right | up | down | "
        "lat mean | p50 | p90 | p95 | yolo mean | vila mean |\n"
    )
    md.append(
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    )

    for r in rows:
        md.append(
            f"| {r['condition']} | {r['N_pred']} | {r['N_gt']} | {format_pct(r['parse_rate'])} | "
            f"{format_pct(r['movable_acc'])} | "
            f"{format_pct(r['movable_acc_left'])} | {format_pct(r['movable_acc_right'])} | "
            f"{format_pct(r['movable_acc_up'])} | {format_pct(r['movable_acc_down'])} | "
            f"{format_f(r['lat_mean_sec'],2)} | {format_f(r['lat_p50_sec'],2)} | {format_f(r['lat_p90_sec'],2)} | {format_f(r['lat_p95_sec'],2)} | "
            f"{format_f(r['yolo_mean_sec'],2)} | {format_f(r['vila_mean_sec'],2)} |\n"
        )

    write_text(out_dir / "report_eval.md", "".join(md))

    print("==== DONE ====")
    print(f"[out] {out_dir / 'report_eval.csv'}")
    print(f"[out] {out_dir / 'report_eval.md'}")


if __name__ == "__main__":
    main()
