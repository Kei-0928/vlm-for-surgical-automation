#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
05_train_vila_lora.py

LoRA fine-tuning for VILA1.5-3b.

Default training JSONL is now UID-classification dataset:
  yolo_to_vila/outputs/datasets_uid/train.jsonl

- (recommended) rewrites JSONL "image" to basename
- creates per-run sitecustomize.py inside out_dir and forces PYTHONPATH to load it first
- optionally can auto-register dataset into VILA registry (kept, but default off)

Patch notes:
- Handles tokenize_conversation return type differences (dict or Tensor) in sitecustomize.
- Adds projector safe reshape patch to avoid non-square token grid crash.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Tuple


def repo_paths() -> Tuple[Path, Path]:
    ytv_root = Path(__file__).resolve().parents[1]  # .../yolo_to_vila
    return ytv_root, ytv_root.parent                # .../peg_vlm


def guess_wsl_vila_root() -> Path:
    return Path.home() / "projects" / "VILA"


def rewrite_jsonl_image_to_basename(in_jsonl: Path, out_jsonl: Path) -> None:
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with in_jsonl.open("r", encoding="utf-8") as f_in, out_jsonl.open("w", encoding="utf-8") as f_out:
        for line in f_in:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            img = rec.get("image", "")
            if isinstance(img, str) and img:
                rec["image"] = Path(img).name
            f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    print(f"[rewrite] {in_jsonl} -> {out_jsonl} ({n} lines)")


def _discover_dataset_class(vila_root: Path) -> tuple[str, set[str]]:
    import importlib
    import inspect
    import pkgutil

    sys.path.insert(0, str(vila_root))

    try:
        import llava.data.dataset_impl as dataset_impl_pkg  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "Failed to import llava.data.dataset_impl from VILA repo.\n"
            f"Reason: {e}"
        )

    data_keys = {"data_path", "jsonl_path", "ann_path", "annotation_path", "data_file", "file_path"}
    img_keys = {"image_folder", "image_root", "image_dir", "images_root", "img_root", "root"}

    best = None
    best_score = -1

    for m in pkgutil.walk_packages(dataset_impl_pkg.__path__, dataset_impl_pkg.__name__ + "."):
        modname = m.name
        try:
            mod = importlib.import_module(modname)
        except Exception:
            continue

        for _, obj in vars(mod).items():
            if not inspect.isclass(obj):
                continue
            if obj.__module__ != modname:
                continue
            name = obj.__name__
            if "Dataset" not in name:
                continue

            try:
                sig = inspect.signature(obj.__init__)
                params = {p.name for p in sig.parameters.values()}
            except Exception:
                continue

            score = 0
            if params & data_keys:
                score += 3
            if params & img_keys:
                score += 3
            if "supervised" in modname.lower() or "sft" in modname.lower():
                score += 1
            if "supervised" in name.lower() or "sft" in name.lower():
                score += 1

            if score > best_score:
                best_score = score
                best = (f"{modname}.{name}", params)

    if best is None:
        raise RuntimeError("Could not discover a suitable Dataset class under llava.data.dataset_impl.")

    target, params = best
    print(f"[auto] picked dataset class: {target} (score={best_score})")
    return target, params


def _ensure_dataset_registered(
    vila_root: Path,
    dataset_key: str,
    train_jsonl: Path,
    image_folder: Path,
) -> None:
    yaml_path = vila_root / "llava" / "data" / "registry" / "datasets" / "default.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(f"dataset registry yaml not found: {yaml_path}")

    text = yaml_path.read_text(encoding="utf-8")
    if f"{dataset_key}:" in text:
        print(f"[registry] '{dataset_key}' already exists in {yaml_path}")
        return

    backup = yaml_path.with_suffix(f".yaml.bak_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    backup.write_text(text, encoding="utf-8")
    print(f"[registry] backup: {backup}")

    target, params = _discover_dataset_class(vila_root)

    cfg_lines = [f"{dataset_key}:", f"  _target_: {target}"]

    data_candidates = ["data_path", "jsonl_path", "ann_path", "annotation_path", "data_file", "file_path"]
    img_candidates = ["image_folder", "image_root", "image_dir", "images_root", "img_root", "root"]

    wrote_any = False
    for k in data_candidates:
        if k in params:
            cfg_lines.append(f"  {k}: {str(train_jsonl)}")
            wrote_any = True
            break

    for k in img_candidates:
        if k in params:
            cfg_lines.append(f"  {k}: {str(image_folder)}")
            break

    if not wrote_any:
        raise RuntimeError(
            "Auto-registered dataset failed: dataset class did not accept any known data-path arg.\n"
            f"Picked: {target}"
        )

    patch = "\n\n# --- added by yolo_to_vila/scripts/05_train_vila_lora.py ---\n" + "\n".join(cfg_lines) + "\n"
    yaml_path.write_text(text + patch, encoding="utf-8")
    print(f"[registry] appended '{dataset_key}' into {yaml_path}")


def _write_sitecustomize(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    sc = out_dir / "sitecustomize.py"

    code = r'''
import os
import math

print("[sitecustomize] loaded from:", __file__)

# --- print only once (per process) ---
_MERGE_CHESSBOARD_PRINTED_ONCE = False

# ----------------------------
# 0) optional: disable cuDNN
# ----------------------------
if os.environ.get("VILA_DISABLE_CUDNN", "0") == "1":
    try:
        import torch
        torch.backends.cudnn.enabled = False
        print("[sitecustomize] cuDNN disabled (VILA_DISABLE_CUDNN=1)")
    except Exception as e:
        print("[sitecustomize] cuDNN disable failed:", repr(e))

# --------------------------------------------
# 1) patch tokenize_conversation: warn/sanitize
#   - use len(tokenizer) (includes added tokens)
#   - avoid int(None) when unk_token_id is None
# --------------------------------------------
try:
    import torch
    import llava.remote_code.tokenizer_utils as tu

    _orig_tok = tu.tokenize_conversation

    def _extract_input_ids(out):
        # out can be Tensor or dict{"input_ids": ...}
        if isinstance(out, torch.Tensor):
            return out
        if isinstance(out, dict) and "input_ids" in out:
            return out["input_ids"]
        return None

    def _to_tensor(x):
        if x is None:
            return None
        if isinstance(x, torch.Tensor):
            return x
        try:
            return torch.tensor(x)
        except Exception:
            return None

    def _get_vocab_size_safe(tokenizer):
        # IMPORTANT: len(tokenizer) includes added_tokens, vocab_size often doesn't
        try:
            return int(len(tokenizer))
        except Exception:
            v = getattr(tokenizer, "vocab_size", None)
            if v is not None:
                return int(v)
            v = getattr(tokenizer, "n_vocab", None)
            if v is not None:
                return int(v)
        return None

    def _get_replacement_token_id(tokenizer):
        # Some tokenizers (e.g., Qwen2TokenizerFast) may have unk_token_id = None
        cand = getattr(tokenizer, "unk_token_id", None)
        if cand is None:
            cand = getattr(tokenizer, "pad_token_id", None)
        if cand is None:
            cand = getattr(tokenizer, "eos_token_id", None)
        if cand is None:
            return None
        try:
            return int(cand)
        except Exception:
            return None

    def tokenize_conversation_patched(conversation, tokenizer, no_system_prompt=False, add_generation_prompt=False, **kwargs):
        out = _orig_tok(
            conversation,
            tokenizer,
            no_system_prompt=no_system_prompt,
            add_generation_prompt=add_generation_prompt,
            **kwargs
        )

        ids = _extract_input_ids(out)
        t = _to_tensor(ids)

        if t is None or t.numel() == 0:
            return out

        vocab = _get_vocab_size_safe(tokenizer)
        if vocab is None:
            return out

        # bad mask on CPU for safe min/max; later move mask to ids2.device if needed
        t_cpu = t.detach().to("cpu") if t.is_cuda else t.detach()
        mn = int(t_cpu.min().item())
        mx = int(t_cpu.max().item())
        bad = (t_cpu < 0) | (t_cpu >= vocab)
        bad_count = int(bad.sum().item())

        if bad_count > 0:
            print(f"[sitecustomize] WARNING: invalid token ids detected. min={mn}, max={mx}, vocab={vocab}, bad_count={bad_count}")

            if os.environ.get("VILA_SANITIZE_IDS", "0") == "1":
                rep_id = _get_replacement_token_id(tokenizer)
                if rep_id is None:
                    print("[sitecustomize] WARNING: cannot sanitize invalid ids (unk/pad/eos token id is None). skip sanitize.")
                    return out

                if isinstance(ids, torch.Tensor):
                    ids2 = ids.clone()
                    # bad is on CPU; move mask to same device as ids2
                    bad_mask = bad.to(ids2.device)
                    ids2[bad_mask] = rep_id
                    if isinstance(out, dict):
                        out["input_ids"] = ids2
                    else:
                        out = ids2
                else:
                    tt = t_cpu.clone()
                    tt[bad] = rep_id
                    if isinstance(out, dict):
                        out["input_ids"] = tt.tolist()

                print(f"[sitecustomize] sanitized invalid ids -> token_id={rep_id}")

        return out

    tu.tokenize_conversation = tokenize_conversation_patched
    print("[sitecustomize] patched: llava.remote_code.tokenizer_utils.tokenize_conversation")

except Exception as e:
    print("[sitecustomize] patch tokenize_conversation failed:", repr(e))

# --------------------------------------------------------
# 2) patch LLM forward to auto-resize token embeddings
#    (mean_resizing=False to avoid BF16 eig cuda issue)
# --------------------------------------------------------
try:
    import torch
    import importlib
    import inspect

    def _find_llava_llama_model_class():
        mod = importlib.import_module("llava.model.language_model.llava_llama")
        if hasattr(mod, "LlavaLlamaModel"):
            return getattr(mod, "LlavaLlamaModel")
        best = None
        best_score = -1
        for name, obj in vars(mod).items():
            if not inspect.isclass(obj):
                continue
            if not hasattr(obj, "forward"):
                continue
            score = 0
            if "Llava" in name and "Model" in name:
                score += 3
            if hasattr(obj, "_embed"):
                score += 2
            if score > best_score:
                best_score = score
                best = obj
        return best

    LlavaCls = _find_llava_llama_model_class()
    if LlavaCls is None:
        raise RuntimeError("could not locate LlavaLlamaModel class")

    _orig_forward = LlavaCls.forward

    def _maybe_resize_embeddings(self, input_ids):
        if os.environ.get("VILA_AUTO_RESIZE_EMB", "0") != "1":
            return
        if input_ids is None:
            return
        if not isinstance(input_ids, torch.Tensor):
            return
        if input_ids.numel() == 0:
            return

        try:
            emb = self.llm.model.embed_tokens
            old_vocab = int(emb.weight.shape[0])
        except Exception:
            return

        mx = int(input_ids.max().item())
        if mx < old_vocab:
            return

        new_vocab = mx + 1
        try:
            self.llm.resize_token_embeddings(new_vocab, mean_resizing=False)
            print(f"[sitecustomize] NOTE: manual resized token embeddings: {old_vocab} -> {new_vocab}")
        except Exception as e:
            print(f"[sitecustomize] NOTE: manual auto-resize failed: {type(e).__name__}({e})")

    def forward_patched(self, *args, **kwargs):
        input_ids = kwargs.get("input_ids", None)
        _maybe_resize_embeddings(self, input_ids)
        return _orig_forward(self, *args, **kwargs)

    LlavaCls.forward = forward_patched
    print(f"[sitecustomize] patched forward: llava.model.language_model.llava_llama.{LlavaCls.__name__}")

except Exception as e:
    print("[sitecustomize] forward patch failed:", repr(e))

# -----------------------------------------------------------------
# 3) patch multimodal projector downsample blocks (square -> safe)
# -----------------------------------------------------------------
try:
    import torch
    import llava.model.multimodal_projector.base_projector as bp

    def _factor_hw(n: int):
        h0 = int(math.sqrt(n))
        for h in range(h0, 0, -1):
            if n % h == 0:
                return h, n // h
        return None

    def _reshape_to_grid(vit_embeds: torch.Tensor):
        B, N, C = vit_embeds.shape
        hw = _factor_hw(N)
        if hw is not None:
            h, w = hw
            return vit_embeds.reshape(B, h, w, C), h, w, 0
        s = int(math.ceil(math.sqrt(N)))
        N2 = s * s
        pad = N2 - N
        if pad > 0:
            z = torch.zeros((B, pad, C), dtype=vit_embeds.dtype, device=vit_embeds.device)
            vit_embeds = torch.cat([vit_embeds, z], dim=1).contiguous()
        return vit_embeds.reshape(B, s, s, C), s, s, pad

    def _DownSampleBlock_forward(self, x):
        vit_embeds = x
        grid, h, w, pad = _reshape_to_grid(vit_embeds)
        if pad > 0:
            print(f"[sitecustomize] NOTE: projector padded vit tokens: N={vit_embeds.shape[1]} -> {h}x{w} (pad={pad})")
        elif h != w:
            print(f"[sitecustomize] NOTE: projector non-square vit grid: N={vit_embeds.shape[1]} -> {h}x{w}")
        grid = self.flat_square(grid)
        out = grid.reshape(grid.shape[0], -1, grid.shape[-1])
        return out

    def _DownSample2x2_forward(self, x):
        vit_embeds = x
        grid, h, w, pad = _reshape_to_grid(vit_embeds)
        if pad > 0:
            print(f"[sitecustomize] NOTE: projector padded vit tokens: N={vit_embeds.shape[1]} -> {h}x{w} (pad={pad})")
        elif h != w:
            print(f"[sitecustomize] NOTE: projector non-square vit grid: N={vit_embeds.shape[1]} -> {h}x{w}")
        grid = bp.flat_square_2x2(grid)
        out = grid.reshape(grid.shape[0], -1, grid.shape[-1])
        return out

    def _DownSample3x3_forward(self, x):
        vit_embeds = x
        grid, h, w, pad = _reshape_to_grid(vit_embeds)
        if pad > 0:
            print(f"[sitecustomize] NOTE: projector padded vit tokens: N={vit_embeds.shape[1]} -> {h}x{w} (pad={pad})")
        elif h != w:
            print(f"[sitecustomize] NOTE: projector non-square vit grid: N={vit_embeds.shape[1]} -> {h}x{w}")
        grid = bp.flat_square_3x3(grid)
        out = grid.reshape(grid.shape[0], -1, grid.shape[-1])
        return out

    if hasattr(bp, "DownSampleBlock"):
        bp.DownSampleBlock.forward = _DownSampleBlock_forward
        print("[sitecustomize] patched: DownSampleBlock.forward (square->safe)")

    if hasattr(bp, "DownSample2x2BlockFix"):
        bp.DownSample2x2BlockFix.forward = _DownSample2x2_forward
        print("[sitecustomize] patched: DownSample2x2BlockFix.forward (square->safe)")

    if hasattr(bp, "DownSample3x3BlockFix"):
        bp.DownSample3x3BlockFix.forward = _DownSample3x3_forward
        print("[sitecustomize] patched: DownSample3x3BlockFix.forward (square->safe)")

except Exception as e:
    print("[sitecustomize] projector patch failed:", repr(e))

# ------------------------------------------------------------
# 4) patch llava_arch.merge_chessboard to handle non-square N
# ------------------------------------------------------------
try:
    import math
    import torch
    from einops import rearrange
    import llava.model.llava_arch as la

    _orig_merge_chessboard = la.LlavaMetaModel.merge_chessboard

    def _factor_hw(n: int):
        h0 = int(math.sqrt(n))
        for h in range(h0, 0, -1):
            if n % h == 0:
                return h, n // h
        return None

    def merge_chessboard_safe(self, x, *args, **kwargs):
        global _MERGE_CHESSBOARD_PRINTED_ONCE
        # 1) N が平方数でないなら pad（あなたの処理）
        try:
            import torch, math
            if isinstance(x, torch.Tensor) and x.dim() == 3:
                B, N, C = x.shape
                s = int(math.isqrt(N))
                if s * s != N:
                    s2 = int(math.ceil(math.sqrt(N)))
                    N2 = s2 * s2
                    pad = N2 - N
                    if pad > 0:
                        z = torch.zeros((B, pad, C), dtype=x.dtype, device=x.device)
                        x = torch.cat([x, z], dim=1).contiguous()

                        if not _MERGE_CHESSBOARD_PRINTED_ONCE:
                            print(f"[sitecustomize] NOTE: merge_chessboard padded: N={N} -> {N2} ({s2}x{s2}, pad={pad})")
                            _MERGE_CHESSBOARD_PRINTED_ONCE = True
        except Exception as e:
            # ★例外ログも最初の1回だけにしたいなら同じフラグで抑制
            if not _MERGE_CHESSBOARD_PRINTED_ONCE:
                print("[sitecustomize] NOTE: merge_chessboard_safe preproc failed:", repr(e))
                _MERGE_CHESSBOARD_PRINTED_ONCE = True
        # 2) ここが本丸：元関数の「self 受け取り有無」を signature で判定して正しく呼ぶ
        import inspect
        sig = inspect.signature(_orig_merge_chessboard)
        params = list(sig.parameters.keys())

        # 元が (self, x, ...) を期待しているなら expects_self=True
        expects_self = (len(params) > 0 and params[0] in ("self", "cls"))

        # 3) 保険：positional と kwargs が衝突してたら kwargs 側を落とす
        #   （"multiple values for argument 'num_split_h'" を物理的に防ぐ）
        # signature から self/cls を除いた仮の引数並びを作る
        names_wo_self = params[1:] if expects_self else params
        for i, name in enumerate(names_wo_self):
            if i < len((x,) + args) - 1:  # x を含む位置引数分だけ衝突し得る
                if name in kwargs:
                    kwargs.pop(name, None)

        if expects_self:
            return _orig_merge_chessboard(self, x, *args, **kwargs)
        else:
            return _orig_merge_chessboard(x, *args, **kwargs)


    la.LlavaMetaModel.merge_chessboard = merge_chessboard_safe
    print("[sitecustomize] patched: LlavaMetaModel.merge_chessboard (non-square->safe)")

except Exception as e:
    print("[sitecustomize] merge_chessboard patch failed:", repr(e))

'''
    sc.write_text(code.lstrip(), encoding="utf-8")
    print(f"[sitecustomize] created: {sc}")
    return sc


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--base-model", type=str, default="Efficient-Large-Model/NVILA-8B")

    # DEFAULTS UPDATED FOR UID DATASET
    ap.add_argument("--train-jsonl", type=str, default="",
                    help="Default: yolo_to_vila/outputs/datasets_uid/train.jsonl")
    ap.add_argument("--image-folder", type=str, default="",
                    help="Default: yolo_to_vila/inputs/images (recommended)")

    ap.add_argument("--out-root", type=str, default="",
                    help="Default: yolo_to_vila/outputs/vila_ckpt/")
    ap.add_argument("--run-name", type=str, default="")

    ap.add_argument("--data-mixture", type=str, default="ytv_sft",
                    help="Dataset key for VILA's training (data_mixture).")
    ap.add_argument("--no-auto-register", action="store_true",
                    help="Do not patch VILA dataset registry automatically (recommended if you manage YAML manually).")

    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--workers", type=int, default=4)

    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=int, default=16)
    ap.add_argument("--lora-dropout", type=float, default=0.05)

    ap.add_argument("--lora-llm", type=str, default="True", choices=["True", "False"])
    ap.add_argument("--lora-vt", type=str, default="False", choices=["True", "False"])

    ap.add_argument("--save-steps", type=int, default=200)
    ap.add_argument("--logging-steps", type=int, default=10)
    ap.add_argument("--save-total-limit", type=int, default=2)

    ap.add_argument("--bf16", type=str, default="True", choices=["True", "False"])
    ap.add_argument("--tf32", type=str, default="True", choices=["True", "False"])
    ap.add_argument("--fp16", type=str, default="False", choices=["True", "False"])

    ap.add_argument("--ps3", type=str, default=None, choices=["True", "False"])
    ap.add_argument("--s2", type=str, default=None, choices=["True", "False"])
    ap.add_argument("--dynamic-s2", dest="dynamic_s2", type=str, default=None, choices=["True", "False"])
    ap.add_argument("--min-tiles", dest="min_tiles", type=int, default=None)
    ap.add_argument("--max-tiles", dest="max_tiles", type=int, default=None)
    ap.add_argument("--vision-resolution", dest="vision_resolution", type=int, default=None)
    ap.add_argument("--s2-scales", dest="s2_scales", type=str, default="448,896,1344",
                    help="dynamic_s2 scales. NVILA-8B expects 448,896,1344.")
    ap.add_argument(
        "--train-extra",
        type=str,
        default="",
        help='Extra args passed to "python -m llava.train.train". Example: --train-extra="--eval_data_mixture ytv_sft_val --evaluation_strategy steps --eval_steps 200 ..."',
    )


    ap.add_argument("--no-rewrite-image", action="store_true",
                    help="Do not rewrite jsonl image field (use as-is).")

    args = ap.parse_args()

    ytv_root, _ = repo_paths()

    vila_root = guess_wsl_vila_root()
    if not vila_root.exists():
        raise FileNotFoundError(f"WSL VILA repo not found: {vila_root} (expected ~/projects/VILA)")

    # UID dataset default
    train_jsonl = Path(args.train_jsonl) if args.train_jsonl else (ytv_root / "outputs" / "datasets_uid" / "train.jsonl")
    if not train_jsonl.exists():
        raise FileNotFoundError(f"train.jsonl not found: {train_jsonl}")

    image_folder = Path(args.image_folder) if args.image_folder else (ytv_root / "inputs" / "images")
    if not image_folder.exists():
        raise FileNotFoundError(f"image_folder not found: {image_folder}")

    out_root = Path(args.out_root) if args.out_root else (ytv_root / "outputs" / "vila_ckpt")
    out_root.mkdir(parents=True, exist_ok=True)

    run_name = args.run_name or f"vila8B_lora_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir = out_root / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # make basename jsonl (overwrite-safe)
    train_used = train_jsonl
    if not args.no_rewrite_image:
        train_used = train_jsonl.parent / "train.basename.jsonl"
        rewrite_jsonl_image_to_basename(train_jsonl, train_used)

    # optional auto-register
    if not args.no_auto_register:
        _ensure_dataset_registered(
            vila_root=vila_root,
            dataset_key=args.data_mixture,
            train_jsonl=train_used,
            image_folder=image_folder,
        )

    # Always create per-run sitecustomize and force it to be loaded first.
    _write_sitecustomize(out_dir)

    cmd = [
        sys.executable, "-u", "-m", "llava.train.train",
        "--model_name_or_path", args.base_model,

        # if you use registry, data_mixture is used; otherwise, --data_path/--image_folder still works in many VILA forks.
        "--data_mixture", args.data_mixture,

        "--image_aspect_ratio", "dynamic_s2",
        "--dynamic_s2", "True",
        "--output_dir", str(out_dir),

        "--lora_enable", "True",
        "--lora_r", str(args.lora_r),
        "--lora_alpha", str(args.lora_alpha),
        "--lora_dropout", str(args.lora_dropout),
        "--lora_llm", args.lora_llm,
        "--lora_vt", args.lora_vt,

        "--num_train_epochs", str(args.epochs),
        "--per_device_train_batch_size", str(args.batch),
        "--gradient_accumulation_steps", str(args.grad_accum),
        "--learning_rate", str(args.lr),
        "--model_max_length", str(args.max_len),
        "--dataloader_num_workers", str(args.workers),

        "--gradient_checkpointing", "True",
        "--lazy_preprocess", "True",

        "--logging_steps", str(args.logging_steps),
        "--save_steps", str(args.save_steps),
        "--save_total_limit", str(args.save_total_limit),
        "--report_to", "none",
        "--run_name", run_name,

        "--bf16", args.bf16,
        "--tf32", args.tf32,
        "--fp16", args.fp16,
    ]

    import shlex
    if args.train_extra.strip():
        cmd += shlex.split(args.train_extra.strip())


    print("=== LoRA train command ===")
    print(" ".join(cmd))
    print("==========================")
    print(f"[cwd] {vila_root}")
    print(f"[train_jsonl] {train_jsonl}")
    print(f"[train_used ] {train_used}")
    print(f"[image_folder] {image_folder}")
    print(f"[data_mixture] {args.data_mixture} (auto_register={'off' if args.no_auto_register else 'on'})")
    print(f"[out_dir] {out_dir}")

    env = os.environ.copy()

    # Force our per-run sitecustomize.py to be imported first.
    env["PYTHONPATH"] = str(out_dir) + os.pathsep + env.get("PYTHONPATH", "")
    print(f"[sitecustomize] PYTHONPATH += {out_dir}")

    # Recommended defaults for stability while debugging:
    env.setdefault("VILA_DISABLE_CUDNN", "1")
    env.setdefault("VILA_SANITIZE_IDS", "0")

    if args.s2_scales:
        cmd += ["--s2_scales", args.s2_scales]

    # ---- NVILA / vision tiling related (only if user specifies) ----
    if args.ps3 is not None:
        cmd += ["--ps3", args.ps3]
    if args.dynamic_s2 is not None:
        cmd += ["--dynamic_s2", args.dynamic_s2]
    if args.s2 is not None:
        cmd += ["--s2", args.s2]
    if args.min_tiles is not None:
        cmd += ["--min_tiles", str(args.min_tiles)]
    if args.max_tiles is not None:
        cmd += ["--max_tiles", str(args.max_tiles)]
    if args.vision_resolution is not None:
        cmd += ["--vision_resolution", str(args.vision_resolution)]


    subprocess.run(cmd, cwd=str(vila_root), env=env, check=True)

    (out_dir / "BASE_MODEL.txt").write_text(args.base_model + "\n", encoding="utf-8")
    (out_dir / "IMAGE_FOLDER.txt").write_text(str(image_folder) + "\n", encoding="utf-8")
    (out_dir / "TRAIN_JSONL_USED.txt").write_text(str(train_used) + "\n", encoding="utf-8")
    (out_dir / "DATA_MIXTURE.txt").write_text(args.data_mixture + "\n", encoding="utf-8")

    print("DONE")
    print("LoRA output dir:", out_dir)
    print("Base model     :", args.base_model)
    print("Use this for infer: --lora-path", out_dir)


if __name__ == "__main__":
    main()
