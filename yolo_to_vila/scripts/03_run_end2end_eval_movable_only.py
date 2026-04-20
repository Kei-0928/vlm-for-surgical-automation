#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
03_run_end2end_eval_movable_only.py (end-to-end eval, MOVABLE ONLY)

- Read split-file: absolute image paths (one per line)
- Run YOLO on each image (only when prompt_mode=bbox3)
- Build prompt for each direction (left/right/up/down)
    - bbox3: includes YOLO lines; 1行= [class_id cx_px cy_px] (pixel center, 3 columns)
    - nobbox: no YOLO lines
- Run (LoRA) VILA to answer ONLY movable in strict JSON:
    {"movable":"はい/いいえ"}
- Save preds jsonl with END-TO-END time:
    total_sec = from YOLO start -> prompt build -> VILA generate end
  Also stores yolo_sec / prompt_sec / vila_sec when available.

Key points kept from your original:
- DO NOT use Transformers AutoTokenizer/AutoModel for VILA (avoids llava_llama error)
- Use local VILA loader: llava.model.builder.load_pretrained_model
- Robust image_processor outputs (BatchFeature/dict/tensor)
- Robust multimodal generate for VILA fork: media={"image":[CHW_tensor]} + media_config
- Stop when first JSON closes (StopOnFirstJson)

Notes:
- parse_ok requires movable in ("はい","いいえ")
- If prompt_mode="nobbox", YOLO is skipped and yolo_sec is None.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import inspect
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from PIL import Image

from transformers.generation.stopping_criteria import StoppingCriteria, StoppingCriteriaList


# -----------------------------
# Constants / helpers
# -----------------------------
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DIRECTIONS = ["left", "right", "up", "down"]

CLS_PEG = 0
CLS_ORANGE = 1
CLS_GREEN = 2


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


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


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


# -----------------------------
# Prompt (movable-only)
# -----------------------------
def make_prompt(direction: str, yolo_lines: str, prompt_mode: str) -> str:
    dir_jp = {"left": "左", "right": "右", "up": "上", "down": "下"}[direction]

    if prompt_mode == "bbox3":
        yolo_header = (
            "あなたはペグボード画像を理解するアシスタントです。\n"
            "以下は YOLO の検出結果です（1行= [class_id cx_px cy_px]、ピクセル座標、3列）。\n"
            "cx_px, cy_px は BBox 中心座標（px）です。\n"
            "class_id は 0=peg, 1=block_orange, 2=block_green です。\n"
            "\n"
            f"{yolo_lines}\n"
            "\n"
        )
    elif prompt_mode == "nobbox":
        yolo_header = ""
    else:
        raise ValueError(f"Unknown prompt_mode: {prompt_mode}")

    return (
        "<image>\n"
        f"{yolo_header}"
        f"質問：オレンジのブロックから見て{dir_jp}方向について答えて。\n"
        "\n"
        "その方向の最も近い peg にオレンジのブロックを移動できる？（はい/いいえ）\n"
        "回答のみ答えて"
        #"\n"
        #"次の strict JSON 形式でのみ回答してください：\n"
        #'{"movable":"はい/いいえ"}\n'
    )


_JSON_RE = re.compile(r"\{[\s\S]*?\}")


def try_parse_json(text: str) -> Tuple[bool, Optional[Dict[str, Any]]]:
    if not isinstance(text, str):
        return False, None
    cands = _JSON_RE.findall(text)
    for blob in cands:
        blob = blob.strip()
        try:
            obj = json.loads(blob)
            if isinstance(obj, dict):
                return True, obj
        except Exception:
            continue
    return False, None


# -----------------------------
# Image processor robustness (BatchFeature/dict/tensor)
# -----------------------------
def _extract_first_tensor_from_processor_output(proc_out: Any) -> torch.Tensor:
    if hasattr(proc_out, "pixel_values"):
        pv = getattr(proc_out, "pixel_values")
        if isinstance(pv, torch.Tensor):
            return pv

    if isinstance(proc_out, dict):
        if "pixel_values" in proc_out and isinstance(proc_out["pixel_values"], torch.Tensor):
            return proc_out["pixel_values"]
        for v in proc_out.values():
            if isinstance(v, torch.Tensor):
                return v

    if isinstance(proc_out, torch.Tensor):
        return proc_out

    raise RuntimeError(f"Could not obtain image tensor from image_processor output type={type(proc_out)}")


def get_pixel_values(image_processor: Any, image: Image.Image, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    tried: List[str] = []
    last_e: Optional[Exception] = None

    for arg in ("single", "list"):
        try:
            if arg == "single":
                out = image_processor(images=image, return_tensors="pt")
            else:
                out = image_processor(images=[image], return_tensors="pt")
            pv = _extract_first_tensor_from_processor_output(out)
            if not isinstance(pv, torch.Tensor):
                raise RuntimeError(f"pixel_values is not Tensor: {type(pv)}")
            return pv.to(device=device, dtype=dtype)
        except Exception as e:
            tried.append(f"{arg}: {type(e).__name__}({e})")
            last_e = e

    msg = "get_pixel_values failed. Tried:\n  - " + "\n  - ".join(tried)
    if last_e is not None:
        msg += f"\nLast error: {repr(last_e)}"
    raise RuntimeError(msg)


def pixel_values_to_images_list(pixel_values: torch.Tensor) -> List[torch.Tensor]:
    # VILA image encoder expects list of CHW tensors (NOT a single BCHW tensor)
    if pixel_values.dim() == 4:  # B,C,H,W
        return [pixel_values[i] for i in range(pixel_values.shape[0])]
    if pixel_values.dim() == 3:  # C,H,W
        return [pixel_values]
    raise RuntimeError(f"pixel_values unexpected shape: {tuple(pixel_values.shape)}")


# -----------------------------
# VILA local fork load (avoid llava_llama transformers error)
# -----------------------------
def add_vila_to_syspath(vila_root: Path) -> None:
    vila_root = vila_root.resolve()
    if str(vila_root) not in sys.path:
        sys.path.insert(0, str(vila_root))


def set_conv_mode_if_available(conv_mode: str) -> None:
    try:
        from llava.conversation import conv_templates  # type: ignore
        import llava.conversation as conversation  # type: ignore
        if conv_mode in conv_templates:
            conversation.default_conversation = conv_templates[conv_mode]
            print(f"[conv] mode set: {conv_mode}")
        else:
            print(f"[conv] WARNING: conv-mode '{conv_mode}' not found. keys={list(conv_templates.keys())[:8]} ...")
    except Exception as e:
        print(f"[conv] WARNING: could not set conv-mode: {repr(e)}")


def _accepted_kwargs(fn) -> set:
    try:
        return set(inspect.signature(fn).parameters.keys())
    except Exception:
        return set()


def _dtype_from_str(dtype: str) -> torch.dtype:
    if dtype == "bf16":
        return torch.bfloat16
    if dtype == "fp16":
        return torch.float16
    return torch.float32


def load_vila_model_and_processor(base_model: str, device: str, dtype: str) -> Tuple[Any, Any, Any]:
    torch_dtype = _dtype_from_str(dtype)

    try:
        from llava.model.builder import load_pretrained_model  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "Failed to import llava.model.builder.load_pretrained_model.\n"
            "Make sure local VILA repo is on sys.path via --vila-root.\n"
            f"Error: {e}"
        )

    sig = _accepted_kwargs(load_pretrained_model)

    tried: List[Dict[str, Any]] = []
    last_e: Optional[Exception] = None

    base_kw: Dict[str, Any] = {}
    if "model_path" in sig:
        base_kw["model_path"] = base_model
    if "model_name" in sig:
        base_kw["model_name"] = base_model
    if "model_base" in sig:
        base_kw["model_base"] = None
    if "load_8bit" in sig:
        base_kw["load_8bit"] = False
    if "load_4bit" in sig:
        base_kw["load_4bit"] = False
    if "torch_dtype" in sig:
        base_kw["torch_dtype"] = torch_dtype
    if "dtype" in sig:
        base_kw["dtype"] = torch_dtype

    candidates: List[Dict[str, Any]] = []
    if "device_map" in sig:
        candidates.append({**base_kw, "device_map": "cpu"})
        candidates.append({**base_kw, "device_map": "auto"})
    if "device" in sig:
        candidates.append({**base_kw, "device": "cpu"})
        candidates.append({**base_kw, "device": device})
    candidates.append({**base_kw})

    # ensure model_path exists in kw if required
    candidates = [kw for kw in candidates if ("model_path" in kw)]

    for kw in candidates:
        kw2 = {k: v for k, v in kw.items() if k in sig}
        tried.append(kw2)
        try:
            out = load_pretrained_model(**kw2)
            if isinstance(out, (list, tuple)) and len(out) >= 3:
                tokenizer, model, image_processor = out[0], out[1], out[2]
                return model, tokenizer, image_processor
            raise RuntimeError(f"Unexpected return from load_pretrained_model: type={type(out)}")
        except Exception as e:
            last_e = e

    msg = "Failed to load via load_pretrained_model.\nTried:\n"
    for t in tried:
        msg += f"  - {t}\n"
    if last_e is not None:
        msg += f"Last error: {type(last_e).__name__}: {last_e}"
    raise RuntimeError(msg)


def apply_lora(model: Any, lora_path: Optional[str]) -> Any:
    if not lora_path:
        return model
    from peft import PeftModel  # type: ignore
    return PeftModel.from_pretrained(model, lora_path, is_trainable=False)


def model_dtype_device(model: Any) -> Tuple[torch.dtype, torch.device]:
    p = next((p for p in model.parameters() if p is not None), None)
    if p is None:
        return torch.float32, torch.device("cpu")
    return p.dtype, p.device


# -----------------------------
# Tokenize (VILA tokenizer_utils)
# -----------------------------
def tokenize_messages(messages: List[Dict[str, str]], tokenizer: Any) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    import llava.remote_code.tokenizer_utils as tu  # type: ignore

    tok_out = tu.tokenize_conversation(
        messages,
        tokenizer,
        add_generation_prompt=True,
        no_system_prompt=False,
        return_ids_only=False,
    )

    input_ids: Optional[torch.Tensor] = None
    attention_mask: Optional[torch.Tensor] = None

    if isinstance(tok_out, torch.Tensor):
        input_ids = tok_out
    elif isinstance(tok_out, dict):
        ids = tok_out.get("input_ids")
        am = tok_out.get("attention_mask")
        if isinstance(ids, torch.Tensor):
            input_ids = ids
        elif ids is not None:
            input_ids = torch.tensor(ids)
        if isinstance(am, torch.Tensor):
            attention_mask = am
        elif am is not None:
            attention_mask = torch.tensor(am)
    else:
        input_ids = torch.tensor(tok_out)

    if input_ids is None:
        raise RuntimeError(f"tokenize_conversation returned unsupported type: {type(tok_out)}")

    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    if isinstance(attention_mask, torch.Tensor) and attention_mask.dim() == 1:
        attention_mask = attention_mask.unsqueeze(0)

    return input_ids, attention_mask


# -----------------------------
# Stop when first JSON closes
# -----------------------------
class StopOnFirstJson(StoppingCriteria):
    def __init__(self, tokenizer):
        super().__init__()
        self.tok = tokenizer
        self.started = False
        self.depth = 0

    def __call__(self, input_ids, scores, **kwargs):
        text = self.tok.decode(input_ids[0][-16:], skip_special_tokens=False)
        for ch in text:
            if ch == "{":
                self.started = True
                self.depth += 1
            elif ch == "}" and self.started:
                self.depth -= 1
                if self.depth <= 0:
                    return True
        return False


# -----------------------------
# VILA multimodal generate (fork-proof)
# -----------------------------
def generate_vila_mm(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    pixel_values: torch.Tensor,
    orig_wh: Tuple[int, int],
    gen_kwargs: Dict[str, Any],
) -> torch.Tensor:
    tried: List[str] = []
    last_e: Optional[Exception] = None

    img_list_chw = pixel_values_to_images_list(pixel_values)  # list[CHW]
    W, H = int(orig_wh[0]), int(orig_wh[1])

    cfg_base = {
        "image_size": (H, W),
        "orig_size": (H, W),
        "image_sizes": [(H, W)],
        "sizes": [(H, W)],
    }

    def _call(**kwargs):
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask
        return model.generate(input_ids=input_ids, **kwargs, **gen_kwargs)

    # Preferred: media dict + media_config
    for name in ("image", "images"):
        media = {name: img_list_chw}
        for cfg_keys in ([], ["image_sizes"], ["orig_size"], ["image_size"], ["image_size", "orig_size", "image_sizes"]):
            media_config = {name: {k: cfg_base[k] for k in cfg_keys}} if cfg_keys else {name: {}}
            try:
                return _call(media=media, media_config=media_config)
            except Exception as e:
                tried.append(f"media={name}, cfg={cfg_keys} -> {type(e).__name__}: {e}")
                last_e = e

    # Other fallbacks
    for kwargs in (
        dict(media=["image"], images=img_list_chw),
        dict(images=img_list_chw),
        dict(image=img_list_chw),
        dict(pixel_values=pixel_values),
        dict(vision_x=pixel_values),
    ):
        try:
            return _call(**kwargs)
        except Exception as e:
            tried.append(f"{list(kwargs.keys())} -> {type(e).__name__}: {e}")
            last_e = e

    msg = "generate_vila_mm failed.\nTried:\n  - " + "\n  - ".join(tried[-12:])
    if last_e is not None:
        msg += f"\nLast error: {repr(last_e)}"
    raise RuntimeError(msg)


# -----------------------------
# YOLO inference (ultralytics)  <-- 3 columns (px)
# -----------------------------
@dataclass
class YoloDet3:
    cls: int
    cx: float  # px
    cy: float  # px


def yolo_predict_lines(yolo_model: Any, img_path: Path) -> Tuple[str, List["YoloDet3"]]:
    results = yolo_model.predict(source=str(img_path), verbose=False)
    if not results:
        return "", []

    r0 = results[0]
    if getattr(r0, "boxes", None) is None:
        return "", []

    boxes = r0.boxes
    xyxy = boxes.xyxy
    cls = boxes.cls

    xyxy_list = xyxy.detach().cpu().tolist() if hasattr(xyxy, "detach") else xyxy.tolist()
    cls_list = cls.detach().cpu().tolist() if hasattr(cls, "detach") else cls.tolist()

    dets: List[YoloDet3] = []
    for b, c in zip(xyxy_list, cls_list):
        try:
            cid = int(c)
            if cid not in (CLS_PEG, CLS_ORANGE, CLS_GREEN):
                continue
            x1, y1, x2, y2 = map(float, b)
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            dets.append(YoloDet3(cid, cx, cy))
        except Exception:
            continue

    # Deterministic ordering
    dets.sort(key=lambda d: (d.cls, d.cx, d.cy))
    lines = [f"{d.cls} {d.cx:.3f} {d.cy:.3f}" for d in dets]
    return "\n".join(lines), dets


# -----------------------------
# End-to-end one sample (one direction)
# -----------------------------
@torch.no_grad()
def run_one_direction(
    *,
    model: Any,
    tokenizer: Any,
    image_processor: Any,
    device: torch.device,
    torch_dtype: torch.dtype,
    img_path: Path,
    image_field: str,
    prompt_mode: str,
    direction: str,
    yolo_lines: str,
    max_new_tokens: int,
) -> Dict[str, Any]:
    prompt = make_prompt(direction, yolo_lines, prompt_mode)
    messages = [{"from": "human", "value": prompt}]

    pil = Image.open(str(img_path)).convert("RGB")
    orig_wh = pil.size

    md, mv = model_dtype_device(model)
    use_dtype = md if md in (torch.bfloat16, torch.float16, torch.float32) else torch_dtype
    use_device = mv if mv.type in ("cuda", "cpu") else device

    pixel_values = get_pixel_values(image_processor, pil, device=use_device, dtype=use_dtype)
    input_ids, attention_mask = tokenize_messages(messages, tokenizer)

    input_ids = input_ids.to(device=use_device)
    if isinstance(attention_mask, torch.Tensor):
        attention_mask = attention_mask.to(device=use_device)

    # FIX A: strip trailing EOS/PAD (0-token generation mitigation)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if (eos_id is not None) or (pad_id is not None):
        while input_ids.shape[1] > 0:
            last = int(input_ids[0, -1].item())
            if (eos_id is not None and last == eos_id) or (pad_id is not None and last == pad_id):
                input_ids = input_ids[:, :-1]
                if isinstance(attention_mask, torch.Tensor) and attention_mask.shape[1] > 0:
                    attention_mask = attention_mask[:, :-1]
            else:
                break

    gen_kwargs = dict(
        max_new_tokens=int(max_new_tokens),
        min_new_tokens=4,
        do_sample=False,
        use_cache=True,
        eos_token_id=getattr(tokenizer, "eos_token_id", None),
        pad_token_id=(getattr(tokenizer, "pad_token_id", None) or getattr(tokenizer, "eos_token_id", None)),
        stopping_criteria=StoppingCriteriaList([StopOnFirstJson(tokenizer)]),
    )

    # FIX B: force max_length >= in_len + max_new_tokens
    in_len = int(input_ids.shape[1])
    gen_kwargs["max_length"] = in_len + int(max_new_tokens)

    t_v0 = time.time()
    out_ids = generate_vila_mm(
        model=model,
        input_ids=input_ids,
        attention_mask=attention_mask,
        pixel_values=pixel_values,
        orig_wh=orig_wh,
        gen_kwargs=gen_kwargs,
    )
    t_v1 = time.time()

    out_len = int(out_ids.shape[1])
    if out_len > in_len:
        gen_part = out_ids[0, in_len:]
    else:
        gen_part = out_ids[0]

    pred_text = tokenizer.decode(gen_part, skip_special_tokens=True).strip()
    ok, obj = try_parse_json(pred_text)

    # movable-only parse: require {"movable": "はい/いいえ"}
    movable = None
    parse_ok = False
    if ok and isinstance(obj, dict):
        movable = norm_yesno_ja(obj.get("movable"))
        parse_ok = movable in ("はい", "いいえ")

    pred_json = {"movable": movable} if parse_ok else None

    return {
        "image": image_field,
        "direction": direction,
        "prompt": prompt,
        "pred_text": pred_text,
        "pred_json": pred_json,
        "ok_json": bool(parse_ok),
        "vila_sec": float(t_v1 - t_v0),
    }


# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-file", type=str, required=True)

    ap.add_argument("--base-model", type=str, default="Efficient-Large-Model/VILA1.5-3b")
    ap.add_argument("--lora-path", type=str, default="")

    ap.add_argument("--yolo-weights", type=str, default="",
                    help="Required only when --prompt-mode=bbox3. Ignored for nobbox.")

    ap.add_argument("--out-jsonl", type=str, required=True)
    ap.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--limit-images", type=int, default=0, help="0=no limit")

    ap.add_argument("--vila-root", type=str, default=str(Path.home() / "projects" / "VILA"))
    ap.add_argument("--conv-mode", type=str, default="vicuna_v1")
    ap.add_argument(
        "--condition",
        type=str,
        default="end2end_movable_only",
        help='Written into output field "condition" for grouping in evaluation.'
    )

    ap.add_argument(
        "--prompt-mode",
        type=str,
        default="bbox3",
        choices=["bbox3", "nobbox"],
        help="bbox3: prompt includes YOLO center coords (3 cols). nobbox: no YOLO lines."
    )

    ap.add_argument("--image-field", type=str, default="basename", choices=["basename", "abs"],
                    help="How to write 'image' field in output jsonl. basename=IMG_xxxx.JPG, abs=/mnt/.../IMG_xxxx.JPG")

    args = ap.parse_args()

    split_file = Path(_to_wsl_path_if_windows(args.split_file))
    out_path = Path(_to_wsl_path_if_windows(args.out_jsonl))

    # --- load split images ---
    img_paths = read_split_list(split_file)
    if args.limit_images and args.limit_images > 0:
        img_paths = img_paths[: args.limit_images]

    # --- YOLO optional ---
    yolo_model = None
    if args.prompt_mode == "bbox3":
        if not args.yolo_weights:
            raise ValueError("--yolo-weights is required when --prompt-mode=bbox3")
        try:
            from ultralytics import YOLO  # type: ignore
        except Exception as e:
            raise RuntimeError("ultralytics is required for YOLO inference. Please `pip install ultralytics`.") from e

        yolo_weights = _to_wsl_path_if_windows(args.yolo_weights)
        print(f"[load] YOLO weights: {yolo_weights}")
        yolo_model = YOLO(yolo_weights)
    else:
        print("[load] prompt-mode=nobbox -> YOLO is skipped.")

    # --- load VILA (local fork) ---
    vila_root = Path(_to_wsl_path_if_windows(args.vila_root))
    if not vila_root.exists():
        raise FileNotFoundError(f"VILA repo not found: {vila_root} (set --vila-root)")

    add_vila_to_syspath(vila_root)
    set_conv_mode_if_available(args.conv_mode)

    device = torch.device(args.device)
    torch_dtype = _dtype_from_str(args.dtype)

    print(f"[load] VILA base : {args.base_model}")
    print(f"[load] LoRA     : {args.lora_path or '(none)'}")
    print(f"[load] device   : {device}, dtype={torch_dtype}")
    print(f"[load] vila-root : {vila_root}")

    model, tokenizer, image_processor = load_vila_model_and_processor(
        base_model=args.base_model,
        device=args.device,
        dtype=args.dtype,
    )
    model = apply_lora(model, args.lora_path)

    try:
        model.to(device=device, dtype=torch_dtype)
    except Exception:
        model.to(device=device)
    model.eval()

    # Optional safe resize call
    try:
        model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    except TypeError:
        try:
            model.resize_token_embeddings(len(tokenizer))
        except Exception:
            pass
    except Exception:
        pass

    md, mv = model_dtype_device(model)
    print(f"[load] done. model_device={mv}, model_dtype={md}")

    # --- run end-to-end ---
    outs: List[Dict[str, Any]] = []
    n_img = len(img_paths)
    total_samples = n_img * 4

    sample_i = 0
    ok_json_cnt = 0

    for img_i, img_path in enumerate(img_paths, 1):
        if not img_path.exists():
            for d in DIRECTIONS:
                outs.append({
                    "id": f"{img_path.stem}_{d}",
                    "image": str(img_path.name if args.image_field == "basename" else str(img_path)),
                    "direction": d,
                    "condition": args.condition,
                    "prompt_mode": args.prompt_mode,
                    "pred_text": "",
                    "pred_json": None,
                    "ok_json": False,
                    "yolo_sec": None,
                    "prompt_sec": None,
                    "vila_sec": None,
                    "total_sec": None,
                    "error": f"FileNotFoundError(image not found: {img_path})",
                })
            continue

        image_field = img_path.name if args.image_field == "basename" else str(img_path)

        # end2end time start
        t0 = time.time()

        # YOLO infer (only bbox3)
        yolo_lines = ""
        t_y0 = None
        t_y1 = None
        if args.prompt_mode == "bbox3" and yolo_model is not None:
            t_y0 = time.time()
            yolo_lines, _dets = yolo_predict_lines(yolo_model, img_path)
            t_y1 = time.time()

        # prompt build
        t_p0 = time.time()
        prompts = {d: make_prompt(d, yolo_lines, args.prompt_mode) for d in DIRECTIONS}
        t_p1 = time.time()

        # VILA per direction
        for d in DIRECTIONS:
            sample_i += 1
            rid = f"{img_path.stem}_{d}"
            try:
                rec = run_one_direction(
                    model=model,
                    tokenizer=tokenizer,
                    image_processor=image_processor,
                    device=device,
                    torch_dtype=torch_dtype,
                    img_path=img_path,
                    image_field=image_field,
                    prompt_mode=args.prompt_mode,
                    direction=d,
                    yolo_lines=yolo_lines,
                    max_new_tokens=args.max_new_tokens,
                )
                t1 = time.time()

                ok_json_cnt += 1 if rec["ok_json"] else 0

                outs.append({
                    "id": rid,
                    "image": image_field,
                    "direction": d,
                    "condition": args.condition,
                    "prompt_mode": args.prompt_mode,
                    "prompt": prompts[d],
                    "pred_text": rec["pred_text"],
                    "pred_json": rec["pred_json"],  # {"movable": ...} or None
                    "ok_json": rec["ok_json"],
                    "yolo_sec": (float(t_y1 - t_y0) if (t_y0 is not None and t_y1 is not None) else None),
                    "prompt_sec": float(t_p1 - t_p0),
                    "vila_sec": float(rec["vila_sec"]),
                    "total_sec": float(t1 - t0),
                })
            except Exception as e:
                t1 = time.time()
                outs.append({
                    "id": rid,
                    "image": image_field,
                    "direction": d,
                    "condition": args.condition,
                    "prompt_mode": args.prompt_mode,
                    "prompt": prompts.get(d, ""),
                    "pred_text": "",
                    "pred_json": None,
                    "ok_json": False,
                    "yolo_sec": (float(t_y1 - t_y0) if (t_y0 is not None and t_y1 is not None) else None),
                    "prompt_sec": float(t_p1 - t_p0),
                    "vila_sec": None,
                    "total_sec": float(t1 - t0),
                    "error": repr(e),
                })

            if sample_i % 5 == 0 or sample_i == total_samples:
                print(f"[{sample_i}/{total_samples}] done (ok_json={ok_json_cnt}/{sample_i})")

    write_jsonl(out_path, outs)
    print("==== DONE ====")
    print(f"[out] {out_path}")
    print(f"[N] {len(outs)} lines")


if __name__ == "__main__":
    main()
