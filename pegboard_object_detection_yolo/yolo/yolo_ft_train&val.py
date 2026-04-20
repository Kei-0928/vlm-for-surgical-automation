from pathlib import Path
from ultralytics import YOLO

DATA = "yolo_peg_dataset/yolo_peg_data.yaml"  # 相対パス
PROJECT = Path("yolo_peg_dataset")
DEVICE = 0  # GPUを選択

COMMON_TRAIN_KW = dict(
    data=DATA,
    epochs=100,
    imgsz=640,
    batch=16,
    workers=4,
    device=DEVICE,
    val=False,               # 学習中は評価しない
    project=str(PROJECT),
)

def train_then_eval(model_spec: str, exp_name: str):
    # 1) train
    model = YOLO(model_spec)
    model.train(name=exp_name, **COMMON_TRAIN_KW)

    # 2) eval best
    best = PROJECT / exp_name / "weights" / "best.pt"
    if not best.exists():
        raise FileNotFoundError(f"best.pt not found: {best}")

    best_model = YOLO(str(best))
    best_model.val(
        data=DATA,
        split="val",
        device=DEVICE,
        project=str(PROJECT),
        name=f"{exp_name}_val_best"
    )
    return best

def main():
    # A: from scratch
    #train_then_eval("yolo11n.yaml", "scratch_yolo11n")

    # B: fine-tuning
    train_then_eval("yolo11n.pt", "finetune_yolo11n")

if __name__ == "__main__":
    main()
