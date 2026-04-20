from pathlib import Path
import random

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def main():
    root = Path(__file__).resolve().parents[1]  # yolo_to_vila
    img_dir = root / "inputs" / "images"
    out_dir = root / "splits"
    out_dir.mkdir(parents=True, exist_ok=True)

    seed = 42
    n_train = 250
    n_eval = 50

    imgs = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS])
    assert len(imgs) == 300, f"expected 300 images, got {len(imgs)}"

    random.seed(seed)
    random.shuffle(imgs)

    train = imgs[:n_train]
    eval_ = imgs[n_train:n_train + n_eval]

    (out_dir / "train.txt").write_text("\n".join(str(p) for p in train) + "\n", encoding="utf-8")
    (out_dir / "eval.txt").write_text("\n".join(str(p) for p in eval_) + "\n", encoding="utf-8")
    (out_dir / "meta.txt").write_text(f"seed={seed}\ntrain={n_train}\neval={n_eval}\n", encoding="utf-8")

    print("OK")
    print("train:", len(train))
    print("eval :", len(eval_))
    print("saved:", out_dir)

if __name__ == "__main__":
    main()
